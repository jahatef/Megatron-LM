# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams

import logging
import math
from functools import lru_cache

import torch
from torch import Tensor, nn

from megatron.core import parallel_state
from megatron.core.models.common.embeddings.rope_utils import (  # for backward compatibility; pylint: disable=unused-import
    _apply_rotary_pos_emb_bshd,
    _apply_rotary_pos_emb_thd,
    _rotate_half,
    apply_rotary_pos_emb,
    get_pos_emb_on_this_cp_rank,
)
from megatron.core.utils import deprecate_inference_params, internal_api

logger = logging.getLogger(__name__)


__all__ = ['RotaryEmbedding', 'MultimodalRotaryEmbedding','RotaryEmbeddingAxial',"RotaryEmbeddingViT", "RotaryEmbeddingMixedAxis","RotaryEmbeddingHilbert"]


class RotaryEmbedding(nn.Module):
    """Rotary Embedding for language model.

    Args:
        kv_channels (int): Projection weights dimension in multi-head attention. Obtained
            from transformer config
        rotary_percent (float): Percent of rotary dimension to use for rotary position
            embeddings.
        rotary_interleaved (bool, optional): If True, interleaved rotary position embeddings.
            Defaults to False.
        seq_len_interpolation_factor (float, optional): scale of linearly interpolating RoPE
            for longer sequences. The value must be a float larger than 1.0. Defaults to None
        rotary_base (int, optional): Base period for rotary position embeddings. Defaults to
            10000.
        rope_scaling (bool, optional): Apply rope scaling as used in llama 3.x.
        rope_scaling_factor (float, optional): rope scaling factor in llama 3.x. Defaults to 8.
        use_cpu_initialization (bool, optional): If False, initialize the inv_freq directly
            on the GPU. Defaults to False
        cp_group (torch.distributed.ProcessGroup, optional): Process group for context parallel.
            Defaults to None.
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: float = None,
        rotary_base: int = 10000,
        rope_scaling: bool = False,
        rope_scaling_factor: float = 8.0,
        use_cpu_initialization: bool = False,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> None:
        super().__init__()

        dim = kv_channels
        if rotary_percent < 1.0:
            dim = int(dim * rotary_percent)
        self.rotary_interleaved = rotary_interleaved

        self.seq_len_interpolation_factor = seq_len_interpolation_factor
        device = 'cpu' if use_cpu_initialization else torch.cuda.current_device()
        self.inv_freq = 1.0 / (
            rotary_base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )

        if rope_scaling:
            self.inv_freq = self._apply_scaling(self.inv_freq, factor=rope_scaling_factor)

        self.cp_group = (
            cp_group
            if cp_group is not None
            else parallel_state.get_context_parallel_group(check_initialized=False)
        )

    def _apply_scaling(
        self,
        freqs,
        factor=8,
        low_freq_factor=1,
        high_freq_factor=4,
        original_max_position_embeddings=8192,
    ):
        # This implementation is adapted from:
        # https://github.com/huggingface/transformers/blob/2a5a6ad18aa22e98429bb5ecb880660328030ea0/src/transformers/modeling_rope_utils.py#L303-L343

        factor = factor  # `8` in the original implementation
        low_freq_factor = low_freq_factor  # `1` in the original implementation
        high_freq_factor = high_freq_factor  # `4` in the original implementation
        old_context_len = original_max_position_embeddings  # `8192` in the original implementation

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor

        wavelen = 2 * math.pi / freqs
        # wavelen < high_freq_wavelen: do nothing
        # wavelen > low_freq_wavelen: divide by factor
        inv_freq_llama = torch.where(wavelen > low_freq_wavelen, freqs / factor, freqs)
        # otherwise: interpolate between the two, using a smooth factor
        smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed_inv_freq = (
            1 - smooth_factor
        ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
        inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

        return inv_freq_llama

    def get_freqs_non_repeated(self, max_seq_len: int, offset: int = 0) -> Tensor:
        """Generates matrix of frequencies based on positions in the sequence,
        used to create positional encodings"""
        seq = (
            torch.arange(max_seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
            + offset
        )

        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor

        freqs = torch.outer(seq, self.inv_freq)  # [seq len, dim]

        return freqs

    def get_cos_sin(self, max_seq_len: int, offset: int = 0) -> (Tensor, Tensor):
        """Cosine and sine values for RoPE are precomputed for all positions up to the maximum
        sequence length"""
        freqs = self.get_freqs_non_repeated(max_seq_len, offset)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)
        return cos, sin

    def get_emb(self, max_seq_len: int, offset: int = 0) -> Tensor:
        """Forward pass of RoPE embedding before CP sharding.

        Args:
            max_seq_len (int): Maximum size of sequence
            offset (int, optional): RoPE offset. Defaults to 0.

        Returns:
            Tensor: Embeddings after applying RoPE.
        """
        if self.inv_freq.device.type == 'cpu':
            # move `inv_freq` to GPU once at the first micro-batch forward pass
            self.inv_freq = self.inv_freq.to(device=torch.cuda.current_device())
        freqs = self.get_freqs_non_repeated(max_seq_len, offset)
        # first part even vector components, second part odd vector components,
        #  2 * dim in dimension size
        if not self.rotary_interleaved:
            emb = torch.cat((freqs, freqs), dim=-1)
        else:
            emb = torch.stack((freqs.view(-1, 1), freqs.view(-1, 1)), dim=-1).view(
                freqs.shape[0], -1
            )
        # emb [seq_length, .., dim]
        emb = emb[:, None, None, :]
        return emb

    @lru_cache(maxsize=32)
    @internal_api
    def forward(
        self,
        max_seq_len: int,
        offset: int = 0,
        packed_seq: bool = False,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> Tensor:
        """Forward pass of RoPE embedding.

        Args:
            max_seq_len (int): Maximum size of sequence
            offset (int, optional): RoPE offset. Defaults to 0.
            packed_seq (bool, optional): Whether to use packed sequence. Defaults to False.
            cp_group (torch.distributed.ProcessGroup, optional): Context parallel group.
                Defaults to None.

        Returns:
            Tensor: Embeddings after applying RoPE.
        """
        emb = self.get_emb(max_seq_len, offset)
        if cp_group is None:
            cp_group = self.cp_group
        if cp_group is not None and cp_group.size() > 1 and not packed_seq:
            # slice rotary_pos_emb along sequence dimension
            # and select the parition of the current CP rank
            emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
        return emb

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(f'{prefix}inv_freq', None)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def get_rotary_seq_len(
        self,
        inference_context: BaseInferenceContext,
        transformer: TransformerBlock,
        transformer_input: Tensor,
        transformer_config: TransformerConfig,
        packed_seq_params: Optional[PackedSeqParams] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
    ) -> int:
        """Function to get the rotary sequence length.

        Args:
            inference_context : Used during Inference time
            transformer (TransformerBlock): The transformer block (decoder/encoder) used
                by the model
            transformer_input (Tensor): Input tensor to the transformer
            transformer_config (TransformerConfig): Transformer config used by the model
            packed_seq_params (PackedSeqParams): Packed sequence params

        Returns:
            int: The rotary sequence length
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)

        if packed_seq_params is not None:
            # max_seqlen are the max sequence length in the packed sequence before being divived
            # by the tp and cp size.
            return max(packed_seq_params.max_seqlen_q, packed_seq_params.max_seqlen_kv)
        elif inference_context is not None:
            rotary_seq_len = inference_context.max_sequence_length
        else:
            if transformer is not None and transformer.input_tensor is not None:
                rotary_seq_len = transformer.input_tensor.size(0)
            else:
                rotary_seq_len = transformer_input.size(0)

            if transformer_config.sequence_parallel:
                rotary_seq_len *= transformer_config.tensor_model_parallel_size

        rotary_seq_len *= transformer_config.context_parallel_size

        return rotary_seq_len


class MultimodalRotaryEmbedding(nn.Module):
    """Multimodal Rotary Embedding for language model.
    Based on https://github.com/alibaba/Pai-Megatron-Patch/blob/
    efa5a752e845267936db9ae7df1b6aba92e9ff9a/megatron_patch/model/qwen2_vl/rotary_pos_embedding.py
    Copyright (c) 2025 alibaba/Pai-Megatron-Patch. Apache 2.0 license.

    Args:
        kv_channels (int): Projection weights dimension in multi-head attention. Obtained
            from transformer config
        rotary_percent (float): Percent of rotary dimension to use for rotary position
            embeddings.
        rotary_interleaved (bool, optional): If True, interleaved rotary position embeddings.
            Defaults to False.
        seq_len_interpolation_factor (float, optional): scale of linearly interpolating RoPE
            for longer sequences. The value must be a float larger than 1.0. Defaults to None
        rotary_base (int, optional): Base period for rotary position embeddings. Defaults to
            10000.
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: Optional[float] = None,
        rotary_base: int = 10000,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> None:
        super().__init__()

        dim = kv_channels
        if rotary_percent < 1.0:
            dim = int(dim * rotary_percent)
        self.rotary_interleaved = rotary_interleaved

        self.seq_len_interpolation_factor = seq_len_interpolation_factor
        self.inv_freq = 1.0 / (
            rotary_base
            ** (
                torch.arange(0, dim, 2, dtype=torch.float32, device=torch.cuda.current_device())
                / dim
            )
        )
        self.cp_group = (
            cp_group
            if cp_group is not None
            else parallel_state.get_context_parallel_group(check_initialized=False)
        )

    def forward(
        self,
        position_ids: torch.Tensor,
        mrope_section: List[int],
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> Tensor:
        """Forward pass of multimodal RoPE embedding.

        Args:
            position_ids (torch.Tensor): A postion_id tensor with shape [3, batchsize, seqlens]
            mrope_section (list[int]): Multimodal rope section is for channel dimension of temporal,
                height and width in rope calculation.
            cp_group (torch.distributed.ProcessGroup, optional): Context parallel group.
                Defaults to None.

        Returns:
            Tensor: Embeddings after applying RoPE.
        """
        seq = position_ids.to(device=self.inv_freq.device, dtype=self.inv_freq.dtype)

        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor

        # shape (3, bs, dim, 1)
        inv_freq_expanded = self.inv_freq[None, None, :, None].expand(3, seq.shape[1], -1, 1)
        # shape (3, bs, 1, seq_length)
        seq_expanded = seq[:, :, None, :].float()
        # shape (3, bs, seq_length, dim)
        freqs = (inv_freq_expanded @ seq_expanded).transpose(2, 3)
        # first part even vector components, second part odd vector components,
        #  2 * dim in dimension size
        if not self.rotary_interleaved:
            emb = torch.cat((freqs, freqs), dim=-1)  # shape (3, bs, seq_length, 2 * dim)
        else:
            bs = freqs.shape[1]
            emb = torch.stack((freqs.view(3, bs, -1, 1), freqs.view(3, bs, -1, 1)), dim=-1).view(
                3, bs, freqs.shape[0], -1
            )

        # generate freqs with mrope_section
        # shape (bs, seq_length, 2 * dim)
        mrope_section = mrope_section * 2
        emb = torch.cat([m[i % 3] for i, m in enumerate(emb.split(mrope_section, dim=-1))], dim=-1)

        # shape (seq_length, bs, 1, 2 * dim)
        emb = emb[..., None, :].transpose(0, 1).contiguous()
        if cp_group is None:
            cp_group = self.cp_group
        if cp_group is not None and cp_group.size() > 1:
            # slice rotary_pos_emb along sequence dimension and select the parition of the current
            # CP rank
            emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
        return emb

# ---------------------------------------------------------------------------
# 2D RoPE variants for Vision Transformers
#
# Every variant returns Megatron-style angle tensors of shape
#     [H*W, 1, num_heads, rotary_dim]
# (tokens in row-major patch order). Megatron's apply_rotary_pos_emb rotates the
# first rotary_dim channels of q/k by these angles and passes the remaining
# dim - rotary_dim channels through untouched (NoPE channels).
#
# A variant only has to produce one angle per rotary channel *pair*,
# [H*W, num_heads, rotary_dim // 2]; the shared base class duplicates it into the
# rotate_half ([a, a]) or interleaved ([a0, a0, a1, a1, ...]) layout.
# ---------------------------------------------------------------------------


def _rotary_dim_from_fraction(dim, rope_fraction, multiple):
    """Number of head channels that get RoPE, rounded down to a multiple of `multiple`."""
    assert 0.0 < rope_fraction <= 1.0, f"rope_fraction must be in (0, 1], got {rope_fraction}"
    rotary_dim = int(dim * rope_fraction)
    rotary_dim = (rotary_dim // multiple) * multiple
    rotary_dim = max(multiple, min(rotary_dim, dim))
    if rotary_dim != dim * rope_fraction:
        logger.warning(
            "rope_fraction=%s of head dim %d is %.2f channels; using rotary_dim=%d "
            "(must be a multiple of %d)",
            rope_fraction, dim, dim * rope_fraction, rotary_dim, multiple,
        )
    return rotary_dim


def _get_frequencies(rotary_dim, rotary_base, multiple):
    """Per-head frequencies, [num_heads, rotary_dim // multiple].

    Geometric from 1 (fastest) down to exactly 1 / base (slowest), so with
    rotary_base of shape [num_heads, 1] each head can have its own base.
    """
    n = rotary_dim // multiple
    exponents = torch.linspace(0, 1, n, dtype=torch.float32, device=rotary_base.device)
    return 1 / (rotary_base ** exponents)


def _grid_xy(H, W, device):
    """Patch coordinates (x, y), each [H*W] float, in row-major token order."""
    y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return x.flatten(), y.flatten()


def _grid_polar(H, W, device):
    """Patch coordinates (r, theta) about the top-left patch, each [H*W]."""
    x, y = _grid_xy(H, W, device)
    return torch.sqrt(x**2 + y**2), torch.atan2(y, x)


class _VisionRotaryEmbedding(nn.Module):
    """Shared setup and output layout for the 2D RoPE variants.

    Subclasses set `multiple` (rotary_dim must divide by it) and
    `learned_base_scale`, and implement `_half_angles`.

    Args:
        dim: Head dimension.
        num_heads: Number of attention heads.
        rotary_base: RoPE base(s): a scalar, a sequence of length 1, or one per head.
            If None, a per-head base is learned, initialised to U(0, learned_base_scale).
        rotate_half: True for Megatron's rotate_half layout, False for interleaved
            (i.e. rotary_interleaved = not rotate_half).
        rope_fraction: Fraction of head channels that receive RoPE, in (0, 1].
        normalize_coords: Reserved for future use.
    """

    multiple = 4
    learned_base_scale = 200.0

    def __init__(
        self,
        dim: int,
        num_heads: int,
        rotary_base=None,
        rotate_half: bool = True,
        rope_fraction: float = 1.0,
        normalize_coords: str = "separate",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.rotate_half = rotate_half
        self.normalize_coords = normalize_coords
        self.axes = 1
        self.rotary_dim = _rotary_dim_from_fraction(dim, rope_fraction, self.multiple)
        self.rotary_base = self._init_rotary_base(rotary_base)

    def _init_rotary_base(self, rotary_base):
        """[num_heads, axes] bases: a learned Parameter if None, else a fixed tensor."""
        if rotary_base is None:
            return nn.Parameter(
                torch.rand(self.num_heads, self.axes) * self.learned_base_scale
            )
        rotary_base = torch.tensor(rotary_base, dtype=torch.float32).reshape(-1, 1)
        assert rotary_base.shape[0] in (1, self.num_heads), (
            f"rotary_base must have 1 or num_heads={self.num_heads} values, "
            f"got {rotary_base.shape[0]}"
        )
        return rotary_base.expand(self.num_heads, self.axes).clone()

    def _frequencies(self, device):
        """[num_heads, rotary_dim // multiple] frequencies on `device`."""
        return _get_frequencies(self.rotary_dim, self.rotary_base, self.multiple).to(device)

    def _default_device(self):
        return self.rotary_base.device

    def _half_angles(self, H: int, W: int, device) -> Tensor:
        """One angle per rotary channel pair: [H*W, num_heads, rotary_dim // 2]."""
        raise NotImplementedError

    def get_embed(self, H: int, W: int, device) -> Tensor:
        angles = self._half_angles(H, W, device)
        if self.rotate_half:
            angles = torch.cat([angles, angles], dim=-1)
        else:
            angles = angles.repeat_interleave(2, dim=-1)
        return angles[:, None, :, :]

    def forward(self, H: int, W: int, device=None) -> Tensor:
        if device is None:
            device = self._default_device()
        return self.get_embed(H, W, device)


class RotaryEmbeddingAxial(_VisionRotaryEmbedding):
    """Axial 2D RoPE (DINOv3-style frequency layout, integer patch coordinates).

    The first half of the channel pairs rotate by x * f_k, the second half by
    y * f_k, with f_k = base^(-k / (n - 1)), k = 0..n-1, n = rotary_dim / 4.
    """

    multiple = 4
    learned_base_scale = 1000.0

    def _coords(self, H, W, device):
        return _grid_xy(H, W, device)

    def _half_angles(self, H, W, device):
        a, b = self._coords(H, W, device)
        freqs = self._frequencies(device)  # [heads, n]
        return torch.cat([a[:, None, None] * freqs, b[:, None, None] * freqs], dim=-1)


class RotaryEmbeddingPolar(RotaryEmbeddingAxial):
    """Axial RoPE on polar coordinates (r, theta) instead of (x, y)."""

    learned_base_scale = 200.0

    def _coords(self, H, W, device):
        return _grid_polar(H, W, device)


class RotaryEmbeddingMixedAxis(_VisionRotaryEmbedding):
    """Mixed-axis 2D RoPE (RoPE-Mixed).

    Each head draws a random direction alpha. Pair k of the first half rotates by
    f_k * (x cos(alpha) + y sin(alpha)); pair k of the second half uses the
    orthogonal direction alpha + pi/2. The resulting 2D frequencies are stored in
    `freqs` [num_heads, 2, rotary_dim // 2] (learned if rotary_base is None).
    """

    multiple = 4
    learned_base_scale = 200.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        mag = _get_frequencies(self.rotary_dim, self.rotary_base, self.multiple)  # [heads, n]
        # One draw per head, in order, so the directions are reproducible under a seed.
        alpha = torch.stack([torch.rand(1) for _ in range(self.num_heads)]) * 2 * math.pi
        directions = (alpha, math.pi / 2 + alpha)
        f_a = torch.cat([mag * torch.cos(d) for d in directions], dim=-1)
        f_b = torch.cat([mag * torch.sin(d) for d in directions], dim=-1)
        freqs = torch.stack([f_a, f_b], dim=1)  # [heads, 2, rotary_dim // 2]

        if isinstance(self.rotary_base, nn.Parameter):
            # NOTE: in this mode freqs is what is trained; rotary_base gets no gradient.
            self.freqs = nn.Parameter(freqs)
        else:
            self.register_buffer("freqs", freqs)

    def _default_device(self):
        return self.freqs.device

    def _coords(self, H, W, device):
        return _grid_xy(H, W, device)

    def _half_angles(self, H, W, device):
        a, b = self._coords(H, W, device)
        return torch.einsum("n,hd->nhd", a, self.freqs[:, 0]) + torch.einsum(
            "n,hd->nhd", b, self.freqs[:, 1]
        )


class RotaryEmbeddingPolarMixedAxis(RotaryEmbeddingMixedAxis):
    """Mixed-axis RoPE on polar coordinates: angle = r * f_r(head) + theta * f_theta(head)."""

    def _coords(self, H, W, device):
        return _grid_polar(H, W, device)


def _hilbert_d2xy(n, d):
    """(x, y) of the d-th cell along the Hilbert curve on an n x n grid (n a power of 2)."""
    x = y = 0
    s = 1
    while s < n:
        rx = 1 & (d // 2)
        ry = 1 & (d ^ rx)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        d //= 4
        s *= 2
    return x, y


@lru_cache(maxsize=None)
def _hilbert_rank(H, W):
    """Position along the Hilbert curve of each patch, in row-major order (tuple of H*W ints).

    The curve is drawn on the next power-of-2 grid; cells outside H x W are skipped.
    """
    n = 1 << (H - 1).bit_length()
    rank = [None] * (H * W)
    t = 0
    for d in range(n * n):
        x, y = _hilbert_d2xy(n, d)
        if x < W and y < H:
            rank[y * W + x] = t
            t += 1
            if t == H * W:
                break
    return tuple(rank)


class RotaryEmbeddingHilbert(_VisionRotaryEmbedding):
    """1D RoPE along a Hilbert curve through the patch grid.

    Each patch gets the 1D position t of its cell along the curve, and pair k
    rotates by t * f_k with f_k = (base^2)^(-k / (n - 1)), n = rotary_dim / 2.
    The supplied (or learned) base is squared, i.e. treated as sqrt(base).
    """

    multiple = 2
    learned_base_scale = 200.0

    def _frequencies(self, device):
        return _get_frequencies(self.rotary_dim, self.rotary_base ** 2, self.multiple).to(device)

    def _half_angles(self, H, W, device):
        assert H == W, "Hilbert RoPE requires square grids"
        rank = torch.tensor(_hilbert_rank(H, W), device=device, dtype=torch.float32)
        return rank[:, None, None] * self._frequencies(device)


_VISION_ROPE_IMPLS = {
    "axial": RotaryEmbeddingAxial,
    "mixed_axis": RotaryEmbeddingMixedAxis,
    "hilbert": RotaryEmbeddingHilbert,
    "polar": RotaryEmbeddingPolar,
    "mixed_polar": RotaryEmbeddingPolarMixedAxis,
}


class RotaryEmbeddingViT(nn.Module):
    """Unified interface for the 2D RoPE variants.

    rope_impl is one of: "axial", "mixed_axis", "hilbert", "polar", "mixed_polar".
    forward(H, W, device) returns angles of shape [H*W, 1, num_heads, rotary_dim].
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = None,
        rotary_base: float = None,
        rotate_half: bool = True,
        rope_impl: str = "axial",
        rope_fraction: float = 1.0,
    ):
        super().__init__()
        if rope_impl not in _VISION_ROPE_IMPLS:
            raise ValueError(
                f"Unknown rope_impl '{rope_impl}'. "
                f"Supported: {', '.join(_VISION_ROPE_IMPLS)}"
            )
        assert num_heads is not None, f"{rope_impl} RoPE requires num_heads"
        self.rope_impl = rope_impl
        self.impl = _VISION_ROPE_IMPLS[rope_impl](
            dim=dim,
            num_heads=num_heads,
            rotary_base=rotary_base,
            rotate_half=rotate_half,
            rope_fraction=rope_fraction,
        )

    def forward(self, H, W, device=None):
        return self.impl(H, W, device=device)
