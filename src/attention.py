from __future__ import annotations

import torch
from einops import rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn


from src.layers import Linear, Softmax, RoPE


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention.

    Computes attention weights from query/key dot products, optionally masks
    disallowed query-key positions, and applies the resulting probabilities to
    the value tensor.
    """

    def __init__(self) -> None:
        super().__init__()
        self.softmax = Softmax(dim=-1)

    def forward(
        self,
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys d_k"],
        V: Float[Tensor, " ... keys d_v"],
        mask: Bool[Tensor, " ... queries keys"] | None = None,
    ) -> Float[Tensor, " ... queries d_v"]:
        scale = K.size(-1) ** 0.5
        scores = Q @ K.transpose(-2, -1) / scale

        if mask is not None:
            # True = allowed, False = masked, so flip the mask before filling.
            scores = scores.masked_fill(~mask, float("-inf"))

        attention_probs = self.softmax(scores)
        return attention_probs @ V


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention.

    The projection weights follow the PyTorch `nn.Linear` layout:
    `(out_features, in_features)`. Since activations are row-vector-like tensors
    with `d_model` in the final dimension, applying a projection means
    `in_features @ weight.T`. A model could learn an equivalent matrix in the
    opposite orientation, but this class follows the test harness and PyTorch
    convention for how weights are stored and loaded.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        use_rope: bool = False,
        theta: float | None = None,
        max_seq_length: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = Linear(d_in=d_model, d_out=d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_in=d_model, d_out=d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_in=d_model, d_out=d_model, device=device, dtype=dtype)
        self.o_proj = Linear(d_in=d_model, d_out=d_model, device=device, dtype=dtype)
        self.attention = ScaledDotProductAttention()
        self.use_rope = use_rope
        if use_rope:
            if theta is None:
                raise ValueError("theta must be provided when use_rope=True.")
            if max_seq_length is None:
                raise ValueError("max_seq_length must be provided when use_rope=True.")

            self.rope = RoPE(
                theta=theta,
                d_k=self.d_head,
                max_seq_len=max_seq_length,
                device=device,
            )

    @staticmethod
    def _project(
        in_features: Float[Tensor, " ... d_model"],
        projection: Linear,
    ) -> Float[Tensor, " ... d_model"]:
        # PyTorch stores Linear weights as (out_features, in_features), so
        # applying the projection to row-vector activations is x @ W.T.
        return in_features @ projection.weight.T

    def forward(
        self,
        in_features: Float[Tensor, " ... sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ) -> Float[Tensor, " ... sequence_length d_model"]:
        Q = self._project(in_features, self.q_proj)
        K = self._project(in_features, self.k_proj)
        V = self._project(in_features, self.v_proj)

        sequence_length = in_features.size(-2)
        causal_mask = torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=in_features.device,
            )
        )

        Q = rearrange(Q, "... t (h d_head) -> ... h t d_head", h=self.num_heads)
        K = rearrange(K, "... t (h d_head) -> ... h t d_head", h=self.num_heads)
        V = rearrange(V, "... t (h d_head) -> ... h t d_head", h=self.num_heads)

        if self.use_rope:
            if token_positions is None:  # infer if None
                token_positions = torch.arange(sequence_length, device=in_features.device)

            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        multihead_out = self.attention(Q, K, V, causal_mask)

        multihead_out = rearrange(multihead_out, "... h t d_head -> ... t (h d_head)")

        return self._project(multihead_out, self.o_proj)
