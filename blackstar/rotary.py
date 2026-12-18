"""LOGOS causal decoder with rotary attention and an optional inference KV cache."""

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import ScientificTokenizer as T

PRESETS = {
    "nano": {"width": 144, "heads": 4, "layers": 4, "context": 128},
    "genesis": {"width": 384, "heads": 6, "layers": 8, "context": 256},
    "proto": {"width": 768, "heads": 12, "layers": 10, "context": 512},
}


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.scale


class RotaryBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.post = RMSNorm(width)
        hidden = 8 * width // 3
        self.expand = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, angles, cache):
        b, n, d = x.shape

        def rotate(t):
            even, odd = t[..., 0::2], t[..., 1::2]
            c, s = angles.cos(), angles.sin()
            return torch.stack((even * c - odd * s, odd * c + even * s), -1).flatten(-2)

        q, k, v = (
            self.qkv(self.norm(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        )
        q, k = rotate(q), rotate(k)
        if cache is not None:
            k = torch.cat((cache[0], k), 2)
            v = torch.cat((cache[1], v), 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        gate, value = self.expand(self.post(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value), (k, v)


class RotaryDecoder(nn.Module):
    def __init__(self, width, heads, layers, context):
        super().__init__()
        if min(width, heads, layers, context) < 1 or width % (2 * heads):
            raise ValueError("require positive sizes and even head dimension")
        self.embedding = nn.Embedding(T.vocab_size, width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(RotaryBlock(width, heads) for _ in range(layers))
        self.norm = RMSNorm(width)
        self.aux = nn.Linear(width, 2)
        dim = width // heads
        angles = torch.outer(torch.arange(context), 10000 ** (-torch.arange(0, dim, 2) / dim))
        self.register_buffer("angles", angles, persistent=False)

    def hidden(self, ids, cache=None):
        offset = 0 if cache is None else cache[0][0].size(2)
        n = ids.size(1)
        if n < 1 or n + offset > len(self.angles) or (cache is not None and n != 1):
            raise ValueError("invalid context or incremental chunk")
        x = self.embedding(ids)
        result = []
        for i, block in enumerate(self.blocks):
            x, kv = block(
                x, self.angles[offset : offset + n], None if cache is None else cache[i]
            )
            result.append(kv)
        return self.norm(x), result

    def decode(self, ids, cache=None):
        x, kv = self.hidden(ids, cache)
        return F.linear(x, self.embedding.weight), kv

    def forward(self, ids, auxiliary=False):
        x, _ = self.hidden(ids)
        logits = F.linear(x, self.embedding.weight)
        return (logits, self.aux(x)) if auxiliary else logits
