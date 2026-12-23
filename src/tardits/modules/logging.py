import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
import torch

try:
    import mlflow
except ImportError:
    mlflow = None


@dataclass
class MLFlowConfig:
    experiment: str = "sail_experiment"
    run_name: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    log_interval: int = 10
    deep_log_interval: int = 100
    # Context-length deep-eval: held-out windows, target tokens scored for
    # varying amounts of preceding context. Own interval (0 disables), separate
    # from the phase-interference deep eval; skipped for bidirectional models.
    context_eval_windows: int = 8
    context_eval_target: int = 128
    context_eval_lengths: tuple[int, ...] = (0, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 1536, 1920)
    context_eval_interval: int = 0
    system_metrics: bool = False


class ConsoleLogger:
    def on_train_start(self, trainer):
        print(f"trainable parameters: {trainer.model.get_num_params()}")
        print("pre-heating CPU cores 🔥\nflooding RAM with floats 🌊\n")
        self.start_time = time.time()

    def on_eval(self, trainer, losses):
        print(
            f"🧠💦 step {trainer.step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )

    def on_step(self, trainer, loss):
        return

    def on_train_end(self, trainer, losses):
        elapsed = time.time() - self.start_time
        print(f"🏁🏁🏁\n⌛ training finished after {elapsed / 60:.2f} minutes!\n")
        print(f"""**************************************
results:
    train loss: {losses["train"]:.4f}
    val loss:   {losses["val"]:.4f}
settings:
    epochs: {trainer.config.max_iters}
    batch-size: {trainer.config.batch_size}
    learning-rate: {trainer.config.learning_rate}
**************************************""")


class MLFlowLogger:
    def __init__(self, config: MLFlowConfig):
        self.config = config
        self.frames_data = []  # Für SAIL (2D & 3D)

    def _log_phase_interference(self, trainer):
        if not mlflow:
            return
        model = trainer.model
        # Only SAIL-based blocks expose the phase hooks. RealGPT uses SwiGLU
        # (`block.ffwd`) and has no `.sail`, so deep logging is a no-op there.
        blocks = [b for b in getattr(model, "blocks", []) if hasattr(b, "sail")]
        if not blocks:
            return
        model.eval()

        if hasattr(trainer, "get_batch"):
            x, _ = trainer.get_batch("val")
        else:
            return

        x = x.to(trainer.device if hasattr(trainer, "device") else "cpu")

        sail_data = {}
        handles = []

        for layer_idx, block in enumerate(blocks):

            def make_hook(idx):

                def hook_fn(module, input, output):
                    sail_data[idx] = {
                        "z_in": input[0].detach(),
                        "z_out": output.detach(),
                    }

                return hook_fn

            handle = block.sail.register_forward_hook(make_hook(layer_idx))
            handles.append(handle)

        with torch.no_grad():
            _ = model(x)

        for handle in handles:
            handle.remove()

        num_layers = len(blocks)
        layer_metrics = {}

        for l_idx in range(num_layers):
            z_in = sail_data[l_idx]["z_in"]
            z_out = sail_data[l_idx]["z_out"]

            p_in = torch.angle(z_in).cpu().numpy().flatten()
            p_out = torch.angle(z_out).cpu().numpy().flatten()
            m_out = torch.abs(z_out).cpu().numpy().flatten()

            layer_metrics[l_idx] = (p_in, p_out, m_out)

        self.frames_data.append((trainer.step, layer_metrics))

        model.train()

    def _log_gamma_histograms(self, trainer):
        """Log the fast-weight decay ``gamma`` distribution (RAT models only)."""
        if not mlflow:
            return

        # Sammle alle gamma-Parameter aus den Blocks
        gammas = []
        for block in getattr(trainer.model, "blocks", []):
            if hasattr(block, "sa") and hasattr(block.sa, "gamma"):
                gammas.append(block.sa.gamma.detach().cpu())

        if not gammas:
            return

        from matplotlib import pyplot as plt

        # Alle Gammas zu einem flachen Vektor zusammenfassen
        all_gammas = torch.cat([g.flatten() for g in gammas]).numpy()

        real_vals = np.real(all_gammas)
        imag_vals = np.imag(all_gammas)
        abs_vals = np.abs(all_gammas)

        def safe_bins(values):
            # At init gamma sits exactly on the unit sphere, so |gamma| has zero
            # range; matplotlib rejects 50 bins for a zero-width range.
            return 50 if float(values.max() - values.min()) > 1e-4 else 1

        # Per-layer summary metrics make the decay structure queryable, e.g. for
        # the layer-wise |gamma| heatmap in docs/scripts/plot_mlflow.py.
        for idx, g in enumerate(gammas):
            abs_g = g.abs()
            mlflow.log_metric(
                f"gamma/layer_{idx}/mean_abs", abs_g.mean().item(), step=trainer.step
            )
            mlflow.log_metric(
                f"gamma/layer_{idx}/frac_gt_1",
                (abs_g > 1.0).float().mean().item(),
                step=trainer.step,
            )
            mlflow.log_metric(
                f"gamma/layer_{idx}/mean_phase",
                torch.angle(g).mean().item(),
                step=trainer.step,
            )

        # Plot erstellen: the |gamma| histogram is the main decay/gain view; the
        # complex-plane density shows where the learned decay sits in C.
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(
            f"{type(trainer.model).__name__} Gamma Distribution - Step {trainer.step}",
            fontsize=12,
            fontweight="bold",
        )

        # 1. Realteil Histogramm
        axes[0, 0].hist(real_vals, bins=safe_bins(real_vals), color="crimson", alpha=0.75)
        axes[0, 0].set_title("Real Part (Re)")
        axes[0, 0].axvline(
            1.0, color="black", linestyle="--", alpha=0.6, label="Boundary 1.0"
        )
        axes[0, 0].legend()

        # 2. Imaginärteil Histogramm
        axes[0, 1].hist(imag_vals, bins=safe_bins(imag_vals), color="teal", alpha=0.75)
        axes[0, 1].set_title("Imaginary Part (Im)")
        axes[0, 1].axvline(0.0, color="black", linestyle="--", alpha=0.6)

        # 3. Absolutbetrag |gamma| Histogramm (Der wirkliche Decay/Gain)
        axes[1, 0].hist(abs_vals, bins=safe_bins(abs_vals), color="purple", alpha=0.75)
        axes[1, 0].set_title("Magnitude |γ| (Decay/Gain Factor)")
        axes[1, 0].axvline(
            1.0,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="Explosion Threshold (1.0)",
        )
        axes[1, 0].legend()

        # 4. Complex-plane density: reveals the learned ring/spiral in C.
        hb = axes[1, 1].hexbin(
            real_vals, imag_vals, gridsize=60, cmap="twilight", mincnt=1
        )
        axes[1, 1].set_title("Complex Plane Density")
        axes[1, 1].set_xlabel("Re(γ)")
        axes[1, 1].set_ylabel("Im(γ)")
        fig.colorbar(hb, ax=axes[1, 1], label="count")

        plt.tight_layout()

        # Als Figur-Artifact direkt in MLFlow loggen
        mlflow.log_figure(fig, f"gamma_histograms/gamma_step_{trainer.step:05d}.png")
        plt.close(fig)

    def on_train_start(self, trainer):
        if not mlflow:
            return
        mlflow.set_experiment(self.config.experiment)
        if self.config.system_metrics:
            mlflow.enable_system_metrics_logging()
        mlflow.start_run(run_name=self.config.run_name or None)
        if self.config.tags:
            mlflow.set_tags(self.config.tags)

        if hasattr(trainer, "config"):
            mlflow.log_params(vars(trainer.config))
        if hasattr(trainer.model, "config"):
            mlflow.log_params(vars(trainer.model.config))
        mlflow.log_param("arch", type(trainer.model).__name__)

        if hasattr(trainer.model, "get_num_params"):
            num_params = trainer.model.get_num_params()
            mlflow.log_param("num_params", num_params)
            mlflow.log_param("num_params_M", f"{num_params / 1e6:.2f}M")

    @torch.no_grad()
    def _log_context_eval(self, trainer):
        """Log causal next-token CE vs available context length.

        Uses fixed held-out windows from ``trainer.val_data``.  For each context
        length k, the target is the last ``target`` tokens and CE is scored only
        on ``target[1:]``; the target tokens are identical for every k.  k is
        clipped to the model block size, so this also works for block64/128.
        Skipped for bidirectional models: the forward is non-causal and the
        target tokens would be visible at the next input positions.
        """
        if not mlflow:
            return
        model = trainer.model
        config = getattr(model, "config", None)
        if getattr(config, "bidirectional", False):
            return
        val = getattr(trainer, "val_data", None)
        if val is None or len(val) == 0:
            return
        block = int(getattr(config, "block_size", 0))
        if block < 4:
            return
        target = max(2, min(int(self.config.context_eval_target), block // 2))
        max_context = block - target
        lengths = sorted({int(k) for k in self.config.context_eval_lengths
                          if 0 <= int(k) <= max_context})
        if not lengths:
            lengths = [0]
        win_len = target + max(lengths)
        n_avail = len(val) // win_len
        n = min(max(1, int(self.config.context_eval_windows)), n_avail)
        if n <= 0:
            return
        if n == 1:
            positions = [0]
        else:
            positions = [int(i * (len(val) - win_len) / (n - 1)) for i in range(n)]
        device = getattr(trainer, "device", "cpu")
        was_training = model.training
        model.eval()
        ctx_losses = {k: [] for k in lengths}
        try:
            for pos in positions:
                window = torch.as_tensor(val[pos:pos + win_len], dtype=torch.long).to(device)
                target_tokens = window[-target:]
                for k in lengths:
                    context = window[-(k + target):-target] if k > 0 else window[0:0]
                    inp = torch.cat([context, target_tokens[:-1]]).unsqueeze(0)
                    logits = model(inp)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    loss = torch.nn.functional.cross_entropy(
                        logits[0, k:k + target - 1], target_tokens[1:]
                    )
                    ctx_losses[k].append(float(loss))
            means = {k: sum(v) / len(v) for k, v in ctx_losses.items()}
            for k, value in means.items():
                mlflow.log_metric(f"context_eval/k_{k}/ce", value, step=trainer.step)
            if 0 in means and len(lengths) > 1:
                mlflow.log_metric(
                    "context_eval/gain_0_to_max",
                    means[0] - means[lengths[-1]],
                    step=trainer.step,
                )
        finally:
            model.train(was_training)

    def on_step(self, trainer, loss):
        if not mlflow:
            return

        if trainer.step % self.config.log_interval == 0:
            mlflow.log_metric("step loss", loss.item(), step=trainer.step)

        if (
            self.config.deep_log_interval > 0
            and trainer.step % self.config.deep_log_interval == 0
        ):
            try:
                self._log_phase_interference(trainer)
            except Exception as e:
                print(f"⚠️ Deep Eval Interference Plot skipped: {e}")

        if (
            self.config.context_eval_interval > 0
            and trainer.step % self.config.context_eval_interval == 0
        ):
            try:
                self._log_context_eval(trainer)
            except Exception as e:
                print(f"⚠️ Context deep-eval skipped: {e}")

    def on_eval(self, trainer, losses):
        if not mlflow:
            return
        mlflow.log_metrics(
            {"train loss": losses["train"], "val loss": losses["val"]},
            step=trainer.step,
        )

        try:
            self._log_gamma_histograms(trainer)
        except Exception as e:
            print(f"⚠️ Gamma Histogram Logging skipped: {e}")

    def on_train_end(self, trainer, losses):
        if not mlflow:
            return

        from matplotlib import animation
        from matplotlib import pyplot as plt

        mlflow.log_metrics(
            {"train loss": losses["train"], "val loss": losses["val"]},
            step=trainer.step,
        )

        num_layers = len(trainer.model.blocks)
        cols = 2 if num_layers > 1 else 1
        rows = math.ceil(num_layers / cols)
        slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            (self.config.run_name or type(trainer.model).__name__).lower(),
        ).strip("-") or "run"

        #  2D MULTI-LAYER SAIL GIF
        if self.frames_data:
            print("🎬 Rendering 2D Multi-Layer SAIL Phase Interference GIF...")
            fig_2d, axes_2d = plt.subplots(
                rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False
            )

            def update_2d(frame_idx):
                step, layer_metrics = self.frames_data[frame_idx]
                fig_2d.suptitle(
                    f"SAIL Interference Evolution - Step {step}",
                    fontsize=14,
                    fontweight="bold",
                )

                for l_idx in range(num_layers):
                    r, c = l_idx // cols, l_idx % cols
                    ax = axes_2d[r][c]
                    ax.clear()

                    p_in, p_out, m_out = layer_metrics[l_idx]
                    ax.hist2d(p_in, p_out, bins=100, weights=m_out, cmap="twilight")
                    ax.set_title(f"Layer {l_idx}", fontsize=11)
                    ax.set_xlabel("Input Phase $\\theta_{in}$")
                    ax.set_ylabel("Output Phase $\\theta_{out}$")

            ani_2d = animation.FuncAnimation(
                fig_2d, update_2d, frames=len(self.frames_data), interval=300
            )
            gif_path_2d = f"examples/saved/{slug}_sail_all_layers_evolution.gif"
            ani_2d.save(gif_path_2d, writer="pillow", fps=3)
            plt.close(fig_2d)
            mlflow.log_artifact(gif_path_2d, artifact_path="animations")

            # 2. 3D MULTI-LAYER SAIL TOPOGRAPHY GIF
            print("🎬 Rendering 3D Multi-Layer SAIL Phase-Amplitude Topography GIF...")
            fig_3d = plt.figure(figsize=(6 * cols, 5 * rows))

            def update_3d(frame_idx):
                fig_3d.clf()
                step, layer_metrics = self.frames_data[frame_idx]
                fig_3d.suptitle(
                    f"SAIL 3D Phase-Amplitude Evolution (Step {step})",
                    fontsize=14,
                    fontweight="bold",
                )

                for l_idx in range(num_layers):
                    p_in, p_out, m_out = layer_metrics[l_idx]
                    counts, xedges, yedges = np.histogram2d(
                        p_in, p_out, bins=80, weights=m_out
                    )
                    X, Y = np.meshgrid(
                        (xedges[:-1] + xedges[1:]) / 2,
                        (yedges[:-1] + yedges[1:]) / 2,
                    )

                    ax = fig_3d.add_subplot(rows, cols, l_idx + 1, projection="3d")
                    ax.plot_surface(
                        X,
                        Y,
                        counts.T,
                        cmap="twilight",
                        edgecolor="none",
                        alpha=0.9,
                        antialiased=True,
                    )
                    ax.set_title(f"Layer {l_idx}", fontsize=11)
                    ax.set_xlabel("$\\theta_{in}$")
                    ax.set_ylabel("$\\theta_{out}$")
                    ax.set_zlabel("Resonance")

                    azim_angle = (225 + frame_idx * 0.5) % 360
                    ax.view_init(elev=35, azim=azim_angle)

            ani_3d = animation.FuncAnimation(
                fig_3d, update_3d, frames=len(self.frames_data), interval=300
            )
            gif_path_3d = f"examples/saved/{slug}_sail_3d_topography_evolution.gif"
            ani_3d.save(gif_path_3d, writer="pillow", fps=3)
            plt.close(fig_3d)
            mlflow.log_artifact(gif_path_3d, artifact_path="animations")
