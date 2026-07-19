from __future__ import annotations

import heapq
import os
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import IO, Any, BinaryIO
import regex as re

from src.attention import MultiHeadSelfAttention, ScaledDotProductAttention
from src.layers import Embedding, Linear, RMSNorm, RoPE, SiLU, Softmax, SwiGLUFeedForward
from src.tokenizer import BPETokenizer
from src.transformer import TransformerBlock

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

TokenPair = tuple[int, int]
HeapEntry = tuple[int, TokenPair]
Occurrence = tuple[int, int]


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """
    linear = Linear(
        d_in=d_in,
        d_out=d_out,
        device=weights.device,
        dtype=weights.dtype,
    )
    with torch.no_grad():
        linear.weight.copy_(weights)

    return linear(in_features)


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """
    embedding = Embedding(
        vocab_size=vocab_size,
        d_model=d_model,
        device=weights.device,
        dtype=weights.dtype,
    )
    with torch.no_grad():
        embedding.weight.copy_(weights)

    return embedding(token_ids)


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    swiglu = SwiGLUFeedForward(
        d_model=d_model,
        d_ff=d_ff,
        device=w1_weight.device,
        dtype=w1_weight.dtype,
    )
    with torch.no_grad():
        swiglu.w1.weight.copy_(w1_weight)
        swiglu.w2.weight.copy_(w2_weight)
        swiglu.w3.weight.copy_(w3_weight)

    return swiglu(in_features)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Note: you see that Q has seq_len queries and K and V have seq_len keys.
        This is because we want a generic attention function.
        This can also support cross attention where the query sequence and key sequence are different (and have different lengths).

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... keys d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    # only operates on last two dim of Q and K
    # can support multihead
    return ScaledDotProductAttention()(Q, K, V, mask)


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
) -> Float[Tensor, " ... sequence_length d_model"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_model"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    attention = MultiHeadSelfAttention(
        d_model=d_model,
        num_heads=num_heads,
        device=q_proj_weight.device,
        dtype=q_proj_weight.dtype,
    )
    with torch.no_grad():
        attention.q_proj.weight.copy_(q_proj_weight)
        attention.k_proj.weight.copy_(k_proj_weight)
        attention.v_proj.weight.copy_(v_proj_weight)
        attention.o_proj.weight.copy_(o_proj_weight)

    return attention(in_features)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_model"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_model"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    attention = MultiHeadSelfAttention(
        d_model=d_model,
        num_heads=num_heads,
        use_rope=True,
        theta=theta,
        max_seq_length=max_seq_len,
        device=q_proj_weight.device,
        dtype=q_proj_weight.dtype,
    )
    with torch.no_grad():
        attention.q_proj.weight.copy_(q_proj_weight)
        attention.k_proj.weight.copy_(k_proj_weight)
        attention.v_proj.weight.copy_(v_proj_weight)
        attention.o_proj.weight.copy_(o_proj_weight)

    return attention(in_features, token_positions)


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    rope = RoPE(
        theta=theta,
        d_k=d_k,
        max_seq_len=max_seq_len,
    )

    return rope(in_query_or_key, token_positions)


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    block = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        theta=theta,
        device=weights["ln1.weight"].device,
        dtype=weights["ln1.weight"].dtype,
    )
    with torch.no_grad():
        block.ln1.weight.copy_(weights["ln1.weight"])
        block.attn.q_proj.weight.copy_(weights["attn.q_proj.weight"])
        block.attn.k_proj.weight.copy_(weights["attn.k_proj.weight"])
        block.attn.v_proj.weight.copy_(weights["attn.v_proj.weight"])
        block.attn.o_proj.weight.copy_(weights["attn.output_proj.weight"])
        block.ln2.weight.copy_(weights["ln2.weight"])
        block.ffn.w1.weight.copy_(weights["ffn.w1.weight"])
        block.ffn.w2.weight.copy_(weights["ffn.w2.weight"])
        block.ffn.w3.weight.copy_(weights["ffn.w3.weight"])

    return block(in_features)


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    embedding = Embedding(
        vocab_size=vocab_size,
        d_model=d_model,
        device=weights["token_embeddings.weight"].device,
        dtype=weights["token_embeddings.weight"].dtype,
    )
    with torch.no_grad():
        embedding.weight.copy_(weights["token_embeddings.weight"])

    out = embedding(in_indices)
    transformer_blocks = []
    for layer in range(num_layers):
        block = TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_len=context_length,
            theta=rope_theta,
            device=weights[f"layers.{layer}.ln1.weight"].device,
            dtype=weights[f"layers.{layer}.ln1.weight"].dtype,
        )
        with torch.no_grad():
            block.ln1.weight.copy_(weights[f"layers.{layer}.ln1.weight"])
            block.attn.q_proj.weight.copy_(weights[f"layers.{layer}.attn.q_proj.weight"])
            block.attn.k_proj.weight.copy_(weights[f"layers.{layer}.attn.k_proj.weight"])
            block.attn.v_proj.weight.copy_(weights[f"layers.{layer}.attn.v_proj.weight"])
            block.attn.o_proj.weight.copy_(weights[f"layers.{layer}.attn.output_proj.weight"])
            block.ln2.weight.copy_(weights[f"layers.{layer}.ln2.weight"])
            block.ffn.w1.weight.copy_(weights[f"layers.{layer}.ffn.w1.weight"])
            block.ffn.w2.weight.copy_(weights[f"layers.{layer}.ffn.w2.weight"])
            block.ffn.w3.weight.copy_(weights[f"layers.{layer}.ffn.w3.weight"])
        transformer_blocks.append(block)

    for block in transformer_blocks:
        out = block(out)

    final_rmsnorm = RMSNorm(
        d_model=d_model,
    )
    with torch.no_grad():
        final_rmsnorm.weight.copy_(weights["ln_final.weight"])

    final_linear_projection = Linear(
        d_in=d_model,
        d_out=vocab_size,
        device=weights["lm_head.weight"].device,
        dtype=weights["lm_head.weight"].dtype,
    )
    with torch.no_grad():
        final_linear_projection.weight.copy_(weights["lm_head.weight"])


    return final_linear_projection(final_rmsnorm(out))


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    rmsnorm = RMSNorm(
        d_model=d_model,
        eps=eps,
        device=weights.device,
        dtype=weights.dtype,
    )
    with torch.no_grad():
        rmsnorm.weight.copy_(weights)

    return rmsnorm(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    # SiLU or sigmoid linear unit?? anyway is also known as swish
    # swish(x) = x * sigmoid(x)
    return SiLU()(in_features)


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    raise NotImplementedError


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    return Softmax(dim=dim)(in_features)


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    # log of softmax(z) derives into the following
    log_probs = inputs - torch.logsumexp(inputs, dim=-1, keepdim=True)

    # fancy advanced indexing
    batch_indices = torch.arange(inputs.shape[0], device=inputs.device)
    # batch_indices continues up from 0 to batch_size - 1
    # targets specifies the target index
    # use both to get the log_probs that we care about per batch
    target_log_probs = log_probs[batch_indices, targets]

    # and for cross entropy, we want negative log softmax AKA neg log proba
    return -target_log_probs.mean()


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    # l2norm of a vector means you take the sqrt of the sum of all the values
    # gradient clipping means if the l2norm of the weights/gradients pass some threshold c (or max_l2_norm)
    #   then we have to rescale all of the weights/gradients
    # of note, dividing by the norm turns a vector into a unit vector so this clipping is acting as a rescaling
    params = [p for p in parameters if p.grad is not None]

    if not params:
        return

    total_norm = torch.sqrt(
        sum(torch.sum(p.grad.square()) for p in params)
    )

    scale = torch.clamp(
        max_l2_norm / (total_norm + 1e-6),
        max=1.0,
    )

    with torch.no_grad():
        for p in params:
            p.grad.mul_(scale)


def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    raise NotImplementedError


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    raise NotImplementedError


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    raise NotImplementedError


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    raise NotImplementedError


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.
    """
    return BPETokenizer(vocab, merges, special_tokens)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def process_chunk(args):
    file_path, start, end = args

    with open(file_path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)

    chunk = raw.decode("utf-8", errors="ignore")

    special_token = "<|endoftext|>"
    docs = chunk.split(special_token)
    # Run pre-tokenization on your chunk and store the counts for each pre-token
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pretoken_counts = defaultdict(int)
    for doc in docs:
        pretokens = re.findall(PAT, doc)
        for token in pretokens:
            pretoken_counts[tuple(token.encode("utf-8"))] += 1

    return Counter(pretoken_counts)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    ### part 1: parallel pretokenization
    num_processes = os.cpu_count()
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    print(f"{boundaries=}")

    # send each start/end pair to a set of processes.
    jobs = [(input_path, start, end) for start, end in zip(boundaries[:-1], boundaries[1:])]

    total_counts = Counter()  # byte sequence : count

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        for partial_counts in executor.map(process_chunk, jobs):
            total_counts.update(partial_counts)

    ### part 2: efficient BPE merging
    num_merges = vocab_size - 256 - len(special_tokens)

    # seq_count[sid]        # frequency of this pretoken sequence

    # token[sid][i]         # current token id at node i
    # alive[sid][i]         # whether node i is still alive
    # prev[sid][i]          # previous live node index
    # next[sid][i]          # next live node index

    # token-id pair: count
    pair_counts: dict[TokenPair, int] = defaultdict(int)

    # token-id pair: list of seq_id, idx
    pair_occurrences: dict[TokenPair, list[Occurrence]] = defaultdict(list)

    # byte seq ID: count
    seq_counts = dict()

    token_dict: dict[int, list] = dict()
    alive_state = dict()
    prev = dict()
    next = dict()

    for seq_idx, (byte_sequence, count) in enumerate(total_counts.items()):
        seq_counts[seq_idx] = count
        token_dict[seq_idx] = list(byte_sequence)
        alive_state[seq_idx] = [True for _ in range(len(byte_sequence))]
        prev[seq_idx] = [None for _ in range(len(byte_sequence))]
        next[seq_idx] = [None for _ in range(len(byte_sequence))]

        for start in range(len(byte_sequence) - 1):
            tup = (byte_sequence[start], byte_sequence[start + 1])

            # this tuple has occurred 1 x count times
            pair_counts[tup] += count

            # this pair occurred for seq_idx at index start
            pair_occurrences[tup].append((seq_idx, start))

            prev[seq_idx][start + 1] = start
            next[seq_idx][start] = start + 1

    # setup heap
    max_heap = [(-count, tup) for tup, count in pair_counts.items()]
    heapq.heapify(max_heap)
    # print(token_dict)

    # initial vocab
    vocab = {i: bytes([i]) for i in range(256)}

    def byte_pair_key(token_pair: TokenPair) -> tuple[bytes, bytes]:
        """Return the byte-string view used only for lexicographic tie-breaking."""
        left_id, right_id = token_pair
        return (vocab[left_id], vocab[right_id])

    def is_current_heap_entry(heap_entry: HeapEntry) -> bool:
        """Heap entries can be stale because pair counts are updated lazily."""
        entry_neg_count, entry_pair = heap_entry
        return -entry_neg_count == pair_counts[entry_pair] and -entry_neg_count > 0

    merge_rules = []
    curr_token_id = 256
    merge_count = 0
    while merge_count < num_merges and max_heap:
        neg_count, selected_pair = heapq.heappop(max_heap)
        selected_entry = (neg_count, selected_pair)
        if not is_current_heap_entry(selected_entry):
            continue

        # The heap is ordered by count. For equal counts, BPE uses the
        # lexicographically greatest byte-pair, not the greatest token-id pair.
        tied_entries = [selected_entry]
        while max_heap:
            alt_neg_count, alt_pair = max_heap[0]
            if -alt_neg_count < -neg_count:
                break

            alt_entry = heapq.heappop(max_heap)
            if is_current_heap_entry(alt_entry):
                tied_entries.append(alt_entry)  # save
            # otherwise discard the stale heap entry

        # Compare by byte strings, but keep the original token-id pair for
        # pair_counts, pair_occurrences, merge_rules, and the linked-list update.
        best_entry = max(tied_entries, key=lambda entry: byte_pair_key(entry[1]))
        pair = best_entry[1]

        # insert back everything not equal to tiebreaker
        for tied_entry in tied_entries:
            if tied_entry != best_entry:
                heapq.heappush(max_heap, tied_entry)

        # merge update
        merged_at_least_once = False
        for sid, i in pair_occurrences[pair]:
            j = next[sid][i]
            if j is None:
                continue

            if (
                alive_state[sid][i]
                and alive_state[sid][j]
                and token_dict[sid][i] == pair[0]
                and token_dict[sid][j] == pair[1]
            ):
                merged_at_least_once = True
                w = seq_counts[sid]
                left = prev[sid][i]
                right = next[sid][j]
                affected_pairs = set()

                if left is not None:
                    old_left_pair = (token_dict[sid][left], pair[0])
                    pair_counts[old_left_pair] -= w
                    new_left_pair = (token_dict[sid][left], curr_token_id)
                    pair_counts[new_left_pair] += w
                    pair_occurrences[new_left_pair].append((sid, left))

                    affected_pairs.add(old_left_pair)
                    affected_pairs.add(new_left_pair)

                pair_counts[pair] -= w
                affected_pairs.add(pair)
                token_dict[sid][i] = curr_token_id
                alive_state[sid][j] = False
                next[sid][i] = right  # changed from j to right (collapsed one)

                if right is not None:
                    old_right_pair = (pair[1], token_dict[sid][right])
                    pair_counts[old_right_pair] -= w
                    new_right_pair = (curr_token_id, token_dict[sid][right])
                    pair_counts[new_right_pair] += w
                    pair_occurrences[new_right_pair].append((sid, i))

                    affected_pairs.add(old_right_pair)
                    affected_pairs.add(new_right_pair)

                    prev[sid][right] = i  # right now points to curr i token

                # lazy heap update
                for updated_pair in affected_pairs:
                    count = pair_counts[updated_pair]
                    if count > 0:
                        heapq.heappush(max_heap, (-count, updated_pair))

        if merged_at_least_once:
            merge_rules.append(pair)
            vocab[curr_token_id] = vocab[pair[0]] + vocab[pair[1]]
            merge_count += 1
            # after all the merges of this pair, update for the next merge update
            curr_token_id += 1

    for i in range(len(special_tokens)):
        vocab[curr_token_id + i] = special_tokens[i].encode("utf-8")

    # 0 to 255 is "both" the int and byte representation
    # but 256 onward we solely need the int version which basically means all pairs are denominated by their index
    # and actually we need the byte version of merge rules so...
    byte_merge_rules = [(vocab[index1], vocab[index2]) for index1, index2 in merge_rules]
    return vocab, byte_merge_rules
