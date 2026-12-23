# AGENTS.md - TARDITS working map

> **If unsure, ask.** One short question beats a wrong assumption or a long
> detour. Do not guess, and do not disappear into research to avoid asking.

**This file is a map, not the manual.** The harness loads it as instructions and
truncates past 65,536 bytes from the tail, so detail lives in the linked topic
files. If a task touches a row in the trigger table below, read that file first.

## Orientation - pvlb.dev

This repo lives on the pvlb.dev forge: <https://git.pvlb.dev/ml-lab/tardits>.
`master` is the default branch; the latest release is `0.3.0` (2026-11-09, tag
`v0.3.0`). `master` is **0.4-dev**: SGraDeMom and the context-length eval are
merged; text diffusion lives in `ml-lab/tardiff`; `0.4.0` is tagged when the
text diffusion and the RAT paper are ready (no rc). The long-form detail lives
in the private knowledge repo `agentic/tardits`, cloned as `AGENTS.d/`.

Before starting, read the bootcamp:
<https://git.pvlb.dev/ops/srvbtw/wiki/DSH-Bootcamp>. It covers the box (srvbtw,
Arch, 4 threads, 8 GiB, CPU-only), the `dsh <dsh@pvlb.dev>` identity (global and
GPG-signed), `git` over SSH versus the `gitea_*` tools, and the house rules.

- Every issue is labeled at creation with `type/*`, `area/*` and `priority/*`;
  add `needs-operator` only for work only the operator can do.
- The project has an **input box**: `input/` -> `AGENTS.d/input/` (private clone,
  gitignored). A change outside the project gets a `note` issue in `ops/srvbtw`;
  a task needing a fresh context gets `NaNs` plus a handoff in the body; a
  bootcamp gap gets `bootcamp`.
- This repo is **public**. Never commit secrets, private paths, checkpoints or
  unpublished data.
- Commit as `dsh`, conventional and signed, then **push**. Never force-push
  `master`; never rewrite a release commit or another project's history.
- Be gentle: the box is shared with the DSH and CI. No CUDA.

## AGENTS.d - the private knowledge repo

`AGENTS.d/` is a **separate private clone**, in `.gitignore`, never committed
here:

```bash
git clone git@git.pvlb.dev:agentic/tardits.git AGENTS.d
```

It carries the long-form detail this map points at: `workflow.md` (branches,
CI/CD and the release, issues and labels, the input box, experiments, media,
translations), `optimizer.md` (SGraDeMom and the 0.4 sequencing),
`context-eval.md` (the causal context-length eval), `GIT.md` (identity, signing,
credentials) and the operator drop box. A public clone has no `AGENTS.d/`; that
is expected, not a bug. If a document named here is absent, this file stands.

Rules below are project-specific and win over the bootcamp.

## What this project is

**TARDITS** - *Text And Rotating Dimensions In Token Space* - is a research and
portfolio library of complex- and hypercomplex-valued language models in
PyTorch. Hypercomplex multiplication is itself non-linear, so the transformer
needs no activation function (the **SAIL** feed-forward layer); the
Cayley-Dickson construction scales one architecture from the complex plane
through quaternion, octonion and sedenion. **RAT** is the linear-attention
family, formerly `LinA`, which is the dev and research branch.

| `arch` | Class | Attention | Notes |
|---|---|---|---|
| `real` | `RealGPT` | causal softmax, RoPE, SwiGLU | KV cache, chunked prefill |
| `hyper` | `HyperFormer` | Hermitian `QK` dagger, real part, softmax | GyRoPE |
| `rat` | `RAT` | linear fast-weight memory | learned complex decay, O(1) decode |

Char-level tokenizer, Python >= 3.13, `src/` layout, CPU-first. `ttrain` and
`tgen` drive every family from `model.arch`; shipped configs are validated by
`tests/test_registry.py`.

## Quick start

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv sync --extra mlflow --locked
.venv/bin/ttrain -c examples/configs/rat.yaml
.venv/bin/tgen   -c examples/configs/rat.yaml -p "To be or not to be" -l 200
.venv/bin/pytest -q            # 72 tests; unittest discover also works
```

MLflow is optional: without the extra the logger no-ops. Checkpoints, MP4s and
GIFs stay in `examples/saved/` (gitignored); committed graphics live in
`docs/assets/`.

## Trigger table - read before you touch it

| If the task touches ... | Read |
|---|---|
| git identity, commits, signing, a new clone | [`AGENTS.d/GIT.md`](AGENTS.d/GIT.md), private clone |
| issues, input box, `note` and `NaNs`, experiments, media, release | [`AGENTS.d/workflow.md`](AGENTS.d/workflow.md), private clone |
| model code, algebras, RAT attention, configs, checkpoints, CLIs | [`docs/model-internals.md`](docs/model-internals.md) |
| file and directory layout, commands, test and bench entry points | [`docs/repo-map.md`](docs/repo-map.md) |
| benchmarks, or any speed claim | [`docs/findings/inference-speed.md`](docs/findings/inference-speed.md) |
| long context, NIAH, retrieval claims | [`docs/findings/niah-pilot.md`](docs/findings/niah-pilot.md), [`docs/findings/niah-fineweb.md`](docs/findings/niah-fineweb.md) |
| GPU/T4 throughput and memory measurements | [`docs/findings/gpu-probe.md`](docs/findings/gpu-probe.md) |
| running or reporting an experiment | [`docs/experiments/`](docs/experiments/), [`docs/index.md`](docs/index.md) |
| 0.4 text diffusion, the diffusion core, blockwise O(1) generation | [`AGENTS.d/text-diffusion.md`](AGENTS.d/text-diffusion.md), private clone |
| training optimizer, SGraDeMom, weight decay, optimizer state | [`AGENTS.d/optimizer.md`](AGENTS.d/optimizer.md), private clone |
| context-length eval, MLFlowLogger deep eval | [`AGENTS.d/context-eval.md`](AGENTS.d/context-eval.md), private clone |
| auditing a RAT checkpoint (decay horizon, max absolute gamma, state deltas) | [`docs/findings/rat-state-probe.md`](docs/findings/rat-state-probe.md) |
| README, translations, docs, videos | [`docs/README.md`](docs/README.md), [`docs/assets/`](docs/assets/) |
| the release, versioning, tag, PyPI, Forgejo registry | [`AGENTS.d/workflow.md`](AGENTS.d/workflow.md), [`.forgejo/workflows/`](.forgejo/workflows/) |
| a house rule or bootcamp change | the bootcamp link above; label `bootcamp` or `note` |

## Hard invariants (the ones that bite)

1. **RAT `forward` equals `step`.** Route every memory update through
   `Rattention._decay_add`; never extend the de Moivre scan to level >= 4.
   `tests/test_rat_equivalence.py` guards it; the trained-gamma L1 mismatch is a
   known pre-existing bug, do not paper over it by relaxing the test.
2. **Never quote decode speed without the KV-cached RealGPT baseline.** Fair
   numbers: RealGPT 392 to 215 tok/s over 16 to 2048; RAT L1 roughly flat 363 to
   317 (1.48x at 2048), and RAT is faster end-to-end beyond about 512 tokens
   (2.1x at 2048). Use `benchmarks/bench_inference.py --repeats 12` as the
   minimum.
3. **No `nn.Dropout` on complex tensors.** Use `HyperDropout`; the former raises
   for `ComplexFloat`.
4. **`block_size` is the training window, not a generation cap.** RAT decode is
   recurrent; RealGPT chunks through `prefill`. Beyond the window both models
   extrapolate, so only speed claims are fair.
5. **Level cost grows about 4x per level.** Prefer small `n_embd` and
   `block_size` at level >= 3; `HyperLinear` is BLAS-backed and `cd_mul` is the
   hot path.
6. **`model.arch` selects the family** (`real|hyper|rat`). A new config key is
   either a dataclass field or popped before `ModelConfig(**cfg)`.
7. **`tardits` is a namespace package** resolving to `src/tardits`; no model code
   at the repo root.
8. **SGraDeMom is the training optimizer.** `Trainer` uses SGD with momentum
   (0.9), no weight decay, no second moment; `TrainerConfig` has
   `learning_rate`, `momentum`, `gamma_max`, and no `weight_decay`. Don't add
   AdamW or a decay term back without an explicit decision; the research
   variants stay in LinA. `SGraDeMom` in `src/tardits/modules/optim.py` is the
   example.
9. **The context-length eval is causal.** `MLFlowLogger._log_context_eval` is
   next-token CE; skip it for `model.bidirectional: true` (the 0.4 diffusion
   denoiser). Target 128 clipped to `block_size // 2`; own
   `context_eval_interval` (0 = off), separate from `deep_log_interval`.

## Repo layout

```text
AGENTS.md            this map (tracked)
README.md            research narrative, architecture, benchmarks (+ .de/.cs/.zh/.ru)
docs/                model internals, repo map, findings/, experiments/, assets/
src/tardits/         package: train.py and gen.py CLIs, models/, modules/
tests/               pytest suite; test_registry validates every shipped config
benchmarks/          attention, inference, NIAH, trigger, memorization, degradation
examples/            configs/*.yaml and data/shakespeare.txt; saved/ is gitignored
AGENTS.d/            PRIVATE CLONE of agentic/tardits (gitignored; absent in a public clone)
```

`AGENTS.d/` is deliberately not committed: the repo is public, the knowledge
repo is private. Its links resolve only in the resident checkout; a fresh public
clone has no `AGENTS.d/` and this map stands without it.

## Session protocol

1. Read this map, then `git status`, `git fetch`, and the current branch.
2. Small reversible steps, verified with a real command (`pytest -q` for code,
   `bench_inference.py --repeats 12` for a speed claim).
3. Conventional signed commit (`feat:`, `fix:`, `docs:`, `test:`), then push.
4. Record the change: update `docs/index.md` or the matching finding or
   experiment report when a result changes, otherwise the Forgejo issue. A
   change is not finished until it is recorded.
5. Do not touch the release commit, `master` history, or another project's
   checkout.

## Where the truth lives

This map's contract, then `AGENTS.d/` on its own topic, then the `docs/` topic
files, then the bootcamp wiki, then the issues and experiment reports. Higher
wins; fix the lower in the same pass.

- Experiment reports: [`docs/experiments/`](docs/experiments/)
- Results summary and backlog: [`docs/index.md`](docs/index.md), Forgejo issues
- Release state: latest tag `v0.3.0` (2026-11-09); `master` is 0.4-dev, `0.4.0` not tagged; [`AGENTS.d/workflow.md`](AGENTS.d/workflow.md)
- Session status: the open issues, not this file.

## House rule: keep this file small

The harness truncates past 65,536 bytes from the tail. New detail goes into an
`AGENTS.d/` topic file (private) or a `docs/` file (public), with a trigger row,
never inline here.
