"""Loss execution, gradient accumulation and vectorized Muon updates for small CUDA transformers."""

from collections import defaultdict
import importlib.util

import torch
from torch import nn
from torch.nn import functional as F

EXECUTION_MODES = ("eager", "cuda-graphs", "compile", "compile-graphs")


def losses(model, boards, aux, pol_idx, pol_p, value):
    pol, v = model(boards, aux)
    logp = F.log_softmax(pol.float(), dim=-1)
    pl = -(logp.gather(-1, pol_idx) * pol_p).sum(-1).mean()
    vl = F.binary_cross_entropy_with_logits(v.float(), value)
    acc = (pol.argmax(dim=-1) == pol_idx[:, 0]).float().mean()
    return pl, vl, acc


class LossModule(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return torch.stack(losses(self.model, *inputs))


def default_execution(device):
    """Fastest measured path (results/speed.jsonl) that passes tests/test_execution.py.

    At micro-batch 1024, compile and compile-graphs tie; compile needs no static graph pool.
    Without Triton, CUDA graphs beat eager.
    """
    if torch.device(device).type != "cuda":
        return "eager"
    return "compile" if importlib.util.find_spec("triton") else "cuda-graphs"


class LossRunner:
    """Run full-size micro-batches through the selected execution path; others run eagerly.

    Graph modes return parameter gradients in static buffers that every replay overwrites.
    Parameter .grad tensors must therefore stay allocated and be zeroed in place, as Trainer
    does. With zero_grad(set_to_none=True), autograd adopts the static buffer as .grad, and
    accumulating a second micro-batch silently replaces the first one's gradient.
    """

    def __init__(self, model, example, execution="auto"):
        self.size = len(example[0])
        self.mode = default_execution(example[0].device) if execution == "auto" else execution
        if self.mode not in EXECUTION_MODES:
            raise ValueError(f"Unknown execution mode: {execution}")
        if self.mode.endswith("graphs") and not example[0].is_cuda:
            raise ValueError("CUDA graphs require a CUDA device")
        self.eager = LossModule(model)
        module = self.eager
        if self.mode.startswith("compile"):
            module = torch.compile(module, dynamic=False)
        if self.mode.endswith("graphs"):
            module = torch.cuda.make_graphed_callables(module, tuple(x.clone() for x in example))
        self.module = module

    def __call__(self, *inputs):
        return (self.module if len(inputs[0]) == self.size else self.eager)(*inputs)


class Trainer:
    """One optimizer update per call, without host synchronization.

    Gradients stay allocated and are zeroed in place (required by graph modes). Instead of
    synchronizing every update to reject nonfinite gradients, a device-side flag records
    them; call check_finite() before logging or saving. A nonfinite update therefore stops
    training at the next check, before any checkpoint is written from the affected weights.
    """

    def __init__(self, model, optimizers, micro_batch, value_weight=0.5, execution="auto"):
        if micro_batch <= 0:
            raise ValueError("micro_batch must be positive")
        self.model, self.optimizers = model, optimizers
        self.micro_batch, self.value_weight, self.execution = micro_batch, value_weight, execution
        self.params = [p for p in model.parameters() if p.requires_grad]
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.grads = [p.grad for p in self.params]
        self.finite = torch.ones((), dtype=torch.bool, device=self.params[0].device)
        self.runner = None

    @property
    def mode(self):
        return self.runner.mode if self.runner else None

    def prepare(self, inputs):
        example = tuple(x[:self.micro_batch].contiguous() for x in inputs)
        self.runner = LossRunner(self.model, example, self.execution)

    def __call__(self, inputs):
        """Accumulate one logical batch and step the optimizers; returns mean metrics on device."""
        if self.runner is None:
            self.prepare(inputs)
        if any(p.grad is not g for p, g in zip(self.params, self.grads)):
            raise RuntimeError("Parameter gradients were replaced; do not call zero_grad(set_to_none=True)")
        torch._foreach_zero_(self.grads)
        size = len(inputs[0])
        total = torch.zeros(3, device=self.finite.device)
        for begin in range(0, size, self.micro_batch):
            end = min(begin + self.micro_batch, size)
            metrics = self.runner(*(x[begin:end] for x in inputs))
            weight = (end - begin) / size
            ((metrics[0] + self.value_weight * metrics[1]) * weight).backward()
            total += metrics.detach() * weight
            del metrics
        self.finite &= torch.stack(torch._foreach_norm(self.grads, float("inf"))).isfinite().all()
        for optimizer in self.optimizers:
            optimizer.step()
        return total

    def check_finite(self):
        if not bool(self.finite):
            raise FloatingPointError("Nonfinite gradients since the last check; stopping before any save")


class BatchedMuon(torch.optim.Optimizer):
    """PyTorch Muon's original scaling, grouping equal-shaped matrices for batched GEMMs.

    FP32 parameters/momentum and BF16 Newton-Schulz work match torch.optim.Muon.
    Grouping the eight transformer layers reduces launch overhead substantially.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            by_shape = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    if p.ndim != 2 or p.grad.is_sparse:
                        raise ValueError("Muon requires dense two-dimensional gradients")
                    by_shape[(p.shape, p.device, p.dtype)].append(p)
            for params in by_shape.values():
                grads = [p.grad for p in params]
                buffers = []
                for p in params:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buffers.append(state["momentum_buffer"])
                momentum = group["momentum"]
                torch._foreach_lerp_(buffers, grads, 1 - momentum)
                update = torch.stack(torch._foreach_lerp(grads, buffers, momentum)).bfloat16()
                rows, columns = update.shape[-2:]
                transposed = rows > columns
                if transposed:
                    update = update.transpose(-1, -2)
                update = update / update.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
                for _ in range(group["ns_steps"]):
                    gram = update @ update.transpose(-1, -2)
                    polynomial = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                    update = torch.baddbmm(update, polynomial, update, beta=3.4445)
                if transposed:
                    update = update.transpose(-1, -2)
                scale = max(1, rows / columns) ** 0.5
                torch._foreach_add_(params, list(update.float().unbind()), alpha=-group["lr"] * scale)
        return loss


def make_optimizers(model, muon_lr, adam_lr, batched=True):
    matrices, other = [], []
    for name, parameter in model.named_parameters():
        (matrices if name.startswith("blocks.") and parameter.ndim == 2 else other).append(parameter)
    muon = BatchedMuon(matrices, lr=muon_lr) if batched else torch.optim.Muon(
        matrices, lr=muon_lr, weight_decay=0.0, adjust_lr_fn="original")
    return muon, torch.optim.AdamW(other, lr=adam_lr, weight_decay=0.0,
                                   fused=next(model.parameters()).is_cuda)
