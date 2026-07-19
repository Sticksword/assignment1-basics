from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn


class Linear(nn.Module):
    """Linear projection without bias.

    The weight is stored in the same layout as `torch.nn.Linear`:
    `(d_out, d_in)`. During the forward pass we multiply by the transpose so
    inputs ending in `d_in` become outputs ending in `d_out`.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out

        self.weight = nn.Parameter(torch.empty(d_out, d_in, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = (2 / (self.d_in + self.d_out)) ** 0.5
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, in_features: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return in_features @ self.weight.T


class Embedding(nn.Module):
    """Embedding lookup table.

    The weight is stored as `(vocab_size, d_model)`, so indexing by token IDs
    replaces each integer token with its corresponding embedding vector.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.weight = nn.Parameter(torch.empty(vocab_size, d_model, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Int[Tensor, " ..."]) -> Float[Tensor, " ... d_model"]:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Root mean square layer normalization.

    RMSNorm normalizes each vector over its final dimension, then applies a
    learned per-channel scale. The normalization math is done in float32 for
    numerical stability, and the result is cast back to the input dtype.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, in_features: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        in_dtype = in_features.dtype
        in_features = in_features.to(torch.float32)

        rms = torch.sqrt(torch.mean(in_features**2, dim=-1, keepdim=True) + self.eps)
        output = (in_features / rms) * self.weight

        return output.to(in_dtype)


class SiLU(nn.Module):
    """Sigmoid linear unit, also known as swish."""

    def forward(self, in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
        return in_features * torch.sigmoid(in_features)


class Softmax(nn.Module):
    """Numerically stable softmax over one tensor dimension."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
        max_values = torch.amax(in_features, dim=self.dim, keepdim=True)
        shifted = in_features - max_values
        exponentials = torch.exp(shifted)
        return exponentials / torch.sum(exponentials, dim=self.dim, keepdim=True)


class SwiGLUFeedForward(nn.Module):
    """Transformer feedforward network with a SwiGLU activation.

    The network computes `w2(SiLU(w1(x)) * w3(x))`, where `w1` learns the gate,
    `w3` learns the value path, and `w2` projects back to `d_model`.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.w1 = Linear(d_in=d_model, d_out=d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_in=d_ff, d_out=d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_in=d_model, d_out=d_ff, device=device, dtype=dtype)
        self.activation = SiLU()

    def forward(self, in_features: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        learned_gate = self.w1(in_features)
        value = self.w3(in_features)
        gated_value = self.activation(learned_gate) * value
        return self.w2(gated_value)


class RoPE(nn.Module):
    """Rotary positional embedding cache and application."""

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device=None,
    ) -> None:
        super().__init__()
        pair_indices = torch.arange(0, d_k, 2, device=device)  # values [0, 2] for d_k=4
        inv_freq = theta ** (-pair_indices / d_k)  # 1D vector w/ shape [d_k / 2]

        positions = torch.arange(max_seq_len, device=device)  # [max_seq_len]
        angles = positions[:, None] * inv_freq[None, :]  # [max_seq_len, 2]

        self.register_buffer("cos_cache", angles.cos())  # [max_seq_len, 2]
        self.register_buffer("sin_cache", angles.sin())  # [max_seq_len, 2]

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2 != 0:
            raise ValueError("RoPE requires an even final dimension.")

        # Select the rotation corresponding to every token's absolute position.
        token_positions = token_positions.to(device=self.cos_cache.device, dtype=torch.long)
        cos = self.cos_cache[token_positions].to(device=x.device, dtype=x.dtype)
        sin = self.sin_cache[token_positions].to(device=x.device, dtype=x.dtype)

        # Add singleton dimensions before the sequence axis until cos/sin can
        # broadcast against inputs like [batch, heads, sequence, d_k / 2].
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)

        x_even = x[..., 0::2]  # [B, T, d_k / 2]
        x_odd = x[..., 1::2]  # [B, T, d_k / 2]

        rotated_even = x_even * cos - x_odd * sin  # [B, T, d_k / 2]
        rotated_odd = x_even * sin + x_odd * cos  # [B, T, d_k / 2]

        # [..., n_pairs, 2] -> [..., d_k]
        # stack along the last dim to create new dim, then flatten last two into 1 dim
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
