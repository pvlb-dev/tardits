"""Optimizer for TARDITS: SGraDeMom (SGD + momentum).

SGraDeMom is deliberately just SGD with momentum.  It has no weight decay and no
second-moment buffers: one momentum buffer per parameter at most, no per-step
parameter multiplication, no decoupled decay term.  It is the default optimizer
in this release; AdamW is not part of the training path.
"""

import torch


class SGraDeMom(torch.optim.Optimizer):
    """SGD with momentum and no weight decay (the TARDITS default)."""

    def __init__(self, params, lr=1e-3, momentum=0.9):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0:
            raise ValueError(f"Invalid momentum: {momentum}")
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if momentum != 0:
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = g.clone()
                        state["momentum_buffer"] = buf
                    else:
                        buf.mul_(momentum).add_(g)
                    g = buf
                p.add_(g, alpha=-lr)
        return loss
