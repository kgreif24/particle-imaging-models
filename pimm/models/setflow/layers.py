"""Embeddings and a packed-sequence transformer block for SetFlow."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from pimm.models.utils.misc import DropPath

try:
    from flash_attn import flash_attn_varlen_qkvpacked_func
except ImportError:
    flash_attn_varlen_qkvpacked_func = None


class PackedLayout:
    """Where each sequence sits in a batch of sequences stored back to back.

    Args:
        lengths: ``(S,)`` positive sequence lengths, in storage order.
    """

    def __init__(self, lengths: torch.Tensor):
        self.num_sequences = len(lengths)
        self.max_len = int(lengths.max())
        self.cu_seqlens = F.pad(lengths.cumsum(0), (1, 0)).int()
        # Row of each token in the padded (S * max_len) layout.
        sequence = torch.repeat_interleave(
            torch.arange(self.num_sequences, device=lengths.device), lengths
        )
        position = torch.arange(len(sequence), device=lengths.device) - self.cu_seqlens[sequence]
        self.padded_index = sequence * self.max_len + position
        self.padded_mask = torch.zeros(
            self.num_sequences * self.max_len, dtype=torch.bool, device=lengths.device
        )
        self.padded_mask[self.padded_index] = True


class PackedAttention(nn.Module):
    """Self-attention within each sequence of a packed batch.

    Uses FlashAttention's variable-length kernel on CUDA (in half precision,
    as the kernel requires) and padded ``scaled_dot_product_attention``
    otherwise or when ``enable_flash`` is off.
    """

    def __init__(self, dim, num_heads, qk_norm=True, enable_flash=True):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.enable_flash = enable_flash and flash_attn_varlen_qkvpacked_func is not None
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()

    def forward(self, x, layout: PackedLayout):
        tokens, dim = x.shape
        q, k, v = self.qkv(x).view(tokens, 3, self.num_heads, self.head_dim).unbind(1)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.enable_flash and x.is_cuda:
            assert flash_attn_varlen_qkvpacked_func is not None  # set in __init__
            dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            qkv = torch.stack([q.to(dtype), k.to(dtype), v.to(dtype)], dim=1)
            out = flash_attn_varlen_qkvpacked_func(qkv, layout.cu_seqlens, layout.max_len)
            out = cast(torch.Tensor, out).reshape(tokens, dim)
        else:
            out = self._padded_attention(q, k.to(q.dtype), v.to(q.dtype), layout)
        return self.proj(out.to(x.dtype))

    def _padded_attention(self, q, k, v, layout):
        shape = (layout.num_sequences, layout.max_len, self.num_heads, self.head_dim)

        def pad(t):
            padded = t.new_zeros(shape[0] * shape[1], *shape[2:])
            padded[layout.padded_index] = t
            return padded.view(shape).transpose(1, 2)

        key_mask = layout.padded_mask.view(shape[0], 1, 1, shape[1])
        out = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), attn_mask=key_mask)
        out = out.transpose(1, 2).reshape(shape[0] * shape[1], -1)
        return out[layout.padded_index]


class Mlp(nn.Module):
    """Two-layer GELU feed-forward network of a transformer block."""

    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm transformer block over a packed batch."""

    def __init__(
        self, dim, num_heads, mlp_ratio=4.0, qk_norm=True, drop_path=0.0, enable_flash=True
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PackedAttention(dim, num_heads, qk_norm=qk_norm, enable_flash=enable_flash)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, layout: PackedLayout):
        x = x + self.drop_path(self.attn(self.norm1(x), layout))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class FourierEmbed(nn.Module):
    """Embed continuous vectors through log-spaced Fourier features.

    Each input column is expanded into ``sin`` and ``cos`` at ``num_bands``
    frequencies between ``min_freq`` and ``max_freq`` (cycles per unit of the
    normalised input), so the model can resolve structure far finer than the
    extent of the data without any discrete index.
    """

    def __init__(self, in_dim, embed_dim, num_bands=20, min_freq=0.125, max_freq=64.0):
        super().__init__()
        freqs = torch.logspace(math.log10(min_freq), math.log10(max_freq), num_bands)
        self.register_buffer("freqs", 2 * math.pi * freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * (1 + 2 * num_bands), embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x):
        x = x.float()
        angles = (x[:, :, None] * self.freqs).flatten(1)
        return self.mlp(torch.cat([x, angles.sin(), angles.cos()], dim=1))


class TimeEmbed(nn.Module):
    """Sinusoidal embedding of a flow time in ``[0, 1]`` followed by an MLP."""

    def __init__(self, embed_dim, num_freqs=128):
        super().__init__()
        freqs = torch.exp(-math.log(10000.0) * torch.arange(num_freqs) / num_freqs)
        self.register_buffer("freqs", 1000.0 * freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * num_freqs, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, t):
        angles = t.float()[:, None] * self.freqs
        return self.mlp(torch.cat([angles.cos(), angles.sin()], dim=1))
