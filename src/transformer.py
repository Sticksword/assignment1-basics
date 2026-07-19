from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn

from src.attention import MultiHeadSelfAttention
from src.layers import RMSNorm, SwiGLUFeedForward


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with RoPE self-attention and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            use_rope=True,
            theta=theta,
            max_seq_length=max_seq_len,
            device=device,
            dtype=dtype,
        )
        self.ln2 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.ffn = SwiGLUFeedForward(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(
        self,
        in_features: Float[Tensor, " batch sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ) -> Float[Tensor, " batch sequence_length d_model"]:
        # pt 1: y = x + MultiHeadSelfAttention(RMSNorm(x))
        attention_input = self.ln1(in_features)
        attention_output = self.attn(attention_input, token_positions)
        residual = in_features + attention_output

        # pt 2: out = y + SwiGLUFFN(RMSNorm(y))
        ffn_input = self.ln2(residual)
        return residual + self.ffn(ffn_input)
