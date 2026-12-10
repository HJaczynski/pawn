"""Pawn: a tiny encoder-only chess transformer (PyTorch).

64 square tokens -> pre-norm blocks (QK-norm attention + Geometric Attention
Bias, SwiGLU MLP) -> from/to bilinear policy head (4096 logits) + value head.
"""

import json
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from pawn.board import N_CASTLE, N_EP, N_PIECE


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4  # channels per square after average pooling
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8
    gab_relative: bool = False  # templates over 15x15 (rank, file) offsets instead of 64x64 square pairs
    unique_layers: int = 0  # >0: cycle this many shared blocks through all layers

    def __post_init__(self):
        if self.dim <= 0 or self.layers <= 0 or self.heads <= 0 or self.dim % self.heads:
            raise ValueError("dim/layers/heads must be positive and dim must be divisible by heads")
        if self.gab and (self.gab_pool <= 0 or self.dim % self.gab_pool):
            raise ValueError("dim must be divisible by gab_pool")
        if not 0 <= self.unique_layers <= self.layers:
            raise ValueError("unique_layers must be between 0 and layers")


def resolve_device(device="auto"):
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install with 'uv sync --extra cuda' and check nvidia-smi.")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


class RMSNorm(nn.RMSNorm):
    """Keep the master weight FP32 while allowing the fused low-precision kernel."""

    def __init__(self, dim):
        super().__init__(dim, eps=1e-5)

    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class GAB(nn.Module):
    """Board-conditioned attention bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def forward(self, x, templates):
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64)


class RelativeTemplates(nn.Module):
    """Attention-bias templates indexed by (to - from) rank and file offset: 225 cells, not 4096.

    Replaces the 64x64 square-pair bank; it encodes direction and distance (diagonals, knight
    jumps) but not board edges, which the board-conditioned mixing weights must supply.
    """

    def __init__(self, n_templates):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(15 * 15, n_templates) * 0.02)
        self.bias = nn.Parameter(torch.zeros(15 * 15))
        square = torch.arange(64)
        rank, file = square // 8, square % 8
        offset = (rank[None, :] - rank[:, None] + 7) * 15 + (file[None, :] - file[:, None] + 7)
        self.register_buffer("index", offset.reshape(-1), persistent=False)

    def forward(self, z):
        return F.linear(z, self.weight, self.bias).index_select(-1, self.index)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(d // h)
        self.kn = RMSNorm(d // h)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = RMSNorm(d)
        hid = round(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x, templates):
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        v = qkv[2]
        q, k = self.qn(qkv[0]).to(v.dtype), self.kn(qkv[1]).to(v.dtype)
        bias = self.gab(y, templates) if self.gab is not None else None
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype) if bias is not None else None)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Pawn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        if cfg.gab and cfg.gab_relative:
            self.templates = RelativeTemplates(cfg.gab_templates)
        elif cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.unique_layers or cfg.layers))
        self.norm = RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 1)
        # Match MLX's embedding initialization when training from scratch.
        for embedding in (self.piece, self.castle, self.ep):
            nn.init.normal_(embedding.weight, std=d**-0.5)
        self.compute_dtype = torch.float32

    def forward(self, boards, aux):
        """boards: (B,64) int, aux: (B,2) int -> policy logits (B,4096), value logit (B,)"""
        with torch.autocast(device_type=boards.device.type, enabled=False):
            x = self.piece(boards) + self.square
            x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        with torch.autocast(device_type=boards.device.type, dtype=self.compute_dtype,
                            enabled=self.compute_dtype != torch.float32, cache_enabled=False):
            x = x.to(self.compute_dtype)
            for i in range(self.cfg.layers):
                x = self.blocks[i % len(self.blocks)](x, self.templates)
        # Policy logits grow past 100; bfloat16 can't resolve them, so the heads must run in float32.
        with torch.autocast(device_type=boards.device.type, enabled=False):
            x = self.norm(x.float())
            pol = self.pq(x) @ self.pk(x).transpose(1, 2) * self.cfg.policy_dim**-0.5
            B = x.shape[0]
            v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
            return pol.reshape(B, -1), self.v3(v).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return sum(v.numel() for v in m.parameters())


def save(m: Pawn, path: str):
    path = str(path)
    save_file({k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}, path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f)


def load(path: str, device="auto") -> Pawn:
    path = str(path)
    with open(path + ".json") as f:
        m = Pawn(Config(**json.load(f)))
    # MLX and PyTorch use the same parameter names and Linear weight layout.
    # Loading into FP32 parameters also accepts the bundled mixed-BF16 checkpoint.
    m.load_state_dict(load_file(path + ".safetensors"))
    m.to(resolve_device(device))
    m.eval()
    return m
