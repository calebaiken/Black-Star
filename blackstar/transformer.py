"""Causal decoder shared by token and continuous state prediction tasks."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if heads <= 0 or width <= 0 or width % heads:
            raise ValueError("width must be a positive multiple of heads")
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self, width: int, heads: int, layers: int, context: int):
        super().__init__()
        if min(layers, context) <= 0:
            raise ValueError("layers and context must be positive")
        self.blocks = nn.Sequential(*(CausalBlock(width, heads) for _ in range(layers)))
        self.position = nn.Parameter(torch.randn(context, width) * 0.02)
        self.norm = nn.LayerNorm(width)

    def forward(self, x: Tensor) -> Tensor:
        if not 0 < x.shape[1] <= len(self.position):
            raise ValueError("sequence length outside configured context")
        return self.norm(self.blocks(x + self.position[: x.shape[1]]))


class TokenTransformer(nn.Module):
    """Integer token IDs [batch, time] -> next-token logits [batch, time, vocab]."""

    def __init__(self, vocab: int, width=64, heads=4, layers=2, context=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.decoder = Decoder(width, heads, layers, context)

    def forward(self, ids: Tensor) -> Tensor:
        if ids.ndim != 2:
            raise ValueError("expected [batch, time] token IDs")
        return F.linear(self.decoder(self.embedding(ids)), self.embedding.weight)


class StateTransformer(nn.Module):
    """Fixed-step dynamics. Each state [batch, time, features] predicts its successor."""

    def __init__(self, features: int, width=64, heads=4, layers=2, context=128):
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.decoder = Decoder(width, heads, layers, context)
        self.delta = nn.Linear(width, features)

    def forward(self, states: Tensor) -> Tensor:
        if states.ndim != 3 or states.size(-1) != self.embed.in_features:
            raise ValueError("expected [batch, time, features]")
        return states + self.delta(self.decoder(self.embed(states)))

    def rollout(self, prefix: Tensor, steps: int) -> Tensor:
        """Return only the generated states. Use no_grad for inference."""
        if steps < 1:
            raise ValueError("steps must be positive")
        context = len(self.decoder.position)
        history = prefix[:, -context:]
        outputs = []
        for _ in range(steps):
            successor = self(history)[:, -1:]
            outputs.append(successor)
            history = torch.cat((history, successor), dim=1)[:, -context:]
        return torch.cat(outputs, dim=1)
