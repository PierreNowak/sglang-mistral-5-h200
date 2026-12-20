# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Triton sigmoid + bias + Top-K router for Nemotron Shortcut / Mistral 5."""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import load_jit
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.runtime_context import get_platform


@functools.lru_cache(maxsize=1)
def _jit_sm90_sigmoid_topk():
    return load_jit(
        "sm90_sigmoid_topk_e512_k12",
        cuda_files=["moe/sm90_sigmoid_topk.cuh"],
        cuda_wrappers=[("run_e512_k12", "sglang::sm90_sigmoid_topk::run_e512_k12")],
        cuda_arch_policy="specific",
    )


@triton.jit
def _nemotron_shortcut_sigmoid_topk_kernel(
    logits_ptr,
    bias_ptr,
    weights_out_ptr,
    ids_out_ptr,
    num_non_padded_ptr,
    l2p_ptr,
    stride_l,
    stride_w,
    stride_i,
    routed_scaling_factor,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_IN_LOGIT_SPACE: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    HAS_L2P: tl.constexpr,
    MAP_EP_LOCAL: tl.constexpr,
    EP_START: tl.constexpr,
    EP_END: tl.constexpr,
    HAS_NON_PADDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_pad = False
    if HAS_NON_PADDED:
        is_pad = row >= tl.load(num_non_padded_ptr).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < NUM_EXPERTS
    logits = tl.load(
        logits_ptr + row * stride_l + offs, mask=mask, other=-float("inf")
    ).to(tl.float32)
    scores = tl.where(mask, tl.sigmoid(logits), -float("inf"))
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if BIAS_IN_LOGIT_SPACE:
            keys = tl.where(mask, logits + bias, -float("inf"))
        else:
            keys = tl.where(mask, scores + bias, -float("inf"))
    else:
        keys = scores

    w_sum = tl.full([], 0.0, dtype=tl.float32)
    for k in tl.static_range(TOPK):
        best_idx = tl.argmax(keys, axis=0)
        is_best = offs == best_idx
        best_score = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        out_id = best_idx.to(tl.int32)
        if HAS_L2P:
            valid_l2p = out_id >= 0
            out_id = tl.load(
                l2p_ptr + tl.where(valid_l2p, out_id, 0),
                mask=valid_l2p,
                other=-1,
            )
        if MAP_EP_LOCAL:
            in_range = (out_id >= EP_START) & (out_id < EP_END)
            out_id = tl.where(in_range, out_id - EP_START, -1)
        if HAS_NON_PADDED:
            out_id = tl.where(is_pad, -1, out_id)
        tl.store(ids_out_ptr + row * stride_i + k, out_id)
        w_store = best_score
        if not RENORMALIZE and APPLY_SCALE:
            w_store = w_store * routed_scaling_factor
        tl.store(weights_out_ptr + row * stride_w + k, w_store)
        w_sum += best_score
        keys = tl.where(is_best, -float("inf"), keys)

    if RENORMALIZE:
        inv_sum = 1.0 / (w_sum + 1e-20)
        for k in tl.static_range(TOPK):
            w_k = tl.load(weights_out_ptr + row * stride_w + k) * inv_sum
            if APPLY_SCALE:
                w_k = w_k * routed_scaling_factor
            tl.store(weights_out_ptr + row * stride_w + k, w_k)


@triton.jit
def _unpack_sp_routed_kernel(
    packed_ptr,
    latent_out_ptr,
    weights_out_ptr,
    ids_out_ptr,
    num_non_padded_ptr,
    l2p_ptr,
    stride_p,
    stride_l,
    LAT_DIM: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_L: tl.constexpr,
    EP_START: tl.constexpr,
    EP_NUM_LOCAL: tl.constexpr,
    HAS_L2P: tl.constexpr,
    MAP_EP_LOCAL: tl.constexpr,
    HAS_NON_PADDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_pad = False
    if HAS_NON_PADDED:
        is_pad = row >= tl.load(num_non_padded_ptr).to(tl.int64)
    p_base = packed_ptr + row * stride_p
    l_base = latent_out_ptr + row * stride_l
    for off in tl.static_range(0, LAT_DIM, BLOCK_L):
        cols = off + tl.arange(0, BLOCK_L)
        m = cols < LAT_DIM
        val = tl.load(p_base + cols, mask=m)
        if HAS_NON_PADDED:
            val = tl.where(is_pad, 0.0, val)
        tl.store(l_base + cols, val, mask=m)
    # Tail layout: [LAT_DIM : LAT_DIM + 2*TOPK] = float32 weights,
    #              [LAT_DIM + 2*TOPK : LAT_DIM + 4*TOPK] = int32 ids
    w_in_ptr = (p_base + LAT_DIM).to(tl.pointer_type(tl.float32))
    i_in_ptr = (p_base + LAT_DIM + 2 * TOPK).to(tl.pointer_type(tl.int32))
    k_offs = tl.arange(0, 16)
    km = k_offs < TOPK
    w_val = tl.load(w_in_ptr + k_offs, mask=km)
    i_val = tl.load(i_in_ptr + k_offs, mask=km)
    if HAS_L2P:
        valid_l2p = km & (i_val >= 0)
        i_val = tl.load(
            l2p_ptr + tl.where(valid_l2p, i_val, 0),
            mask=valid_l2p,
            other=-1,
        )
    if MAP_EP_LOCAL:
        loc = i_val - EP_START
        i_val = tl.where((loc >= 0) & (loc < EP_NUM_LOCAL), loc, -1)
    if HAS_NON_PADDED:
        w_val = tl.where(is_pad, 0.0, w_val)
        i_val = tl.where(is_pad, -1, i_val)
    tl.store(weights_out_ptr + row * TOPK + k_offs, w_val, mask=km)
    tl.store(ids_out_ptr + row * TOPK + k_offs, i_val, mask=km)


def unpack_sp_routed_triton(
    packed_full: torch.Tensor,
    *,
    lat_dim: int,
    topk: int,
    ep_start: int = 0,
    ep_num_local: int = 0,
    map_ep_local: bool = False,
    num_token_non_padded: Optional[torch.Tensor] = None,
    logical_to_physical: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1-launch unpack of [latent_bf16 | weights_f32 | ids_i32] + L2P + EP-local & pad mask."""
    num_tokens = packed_full.shape[0]
    dev = packed_full.device
    latent = torch.empty((num_tokens, lat_dim), dtype=torch.bfloat16, device=dev)
    weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=dev)
    ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=dev)
    if num_tokens == 0:
        return latent, weights, ids
    assert topk <= 16 and packed_full.stride(1) == 1
    has_non_padded = num_token_non_padded is not None
    non_padded_c = num_token_non_padded if has_non_padded else ids
    has_l2p = logical_to_physical is not None
    if has_l2p:
        if (
            not logical_to_physical.is_cuda
            or logical_to_physical.device != dev
            or logical_to_physical.dtype != torch.int32
            or not logical_to_physical.is_contiguous()
            or logical_to_physical.ndim != 1
            or (
                ep_num_local > 0
                and logical_to_physical.shape[0] < ep_start + ep_num_local
            )
        ):
            raise ValueError(
                "logical_to_physical must be a contiguous 1D int32 CUDA tensor on packed_full.device."
            )
    l2p_c = logical_to_physical if has_l2p else ids
    _unpack_sp_routed_kernel[(num_tokens,)](
        packed_full,
        latent,
        weights,
        ids,
        non_padded_c,
        l2p_c,
        packed_full.stride(0),
        latent.stride(0),
        LAT_DIM=lat_dim,
        TOPK=topk,
        BLOCK_L=256,
        EP_START=ep_start,
        EP_NUM_LOCAL=ep_num_local,
        HAS_L2P=has_l2p,
        MAP_EP_LOCAL=map_ep_local,
        HAS_NON_PADDED=has_non_padded,
        num_warps=4,
    )
    return latent, weights, ids


def nemotron_shortcut_sigmoid_topk_triton(
    *,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: Optional[torch.Tensor],
    bias_space: str,
    routed_scaling_factor: Optional[float] = None,
    ep_start: int = 0,
    ep_end: int = -1,
    num_token_non_padded: Optional[torch.Tensor] = None,
    weights_out: Optional[torch.Tensor] = None,
    ids_out: Optional[torch.Tensor] = None,
    logical_to_physical: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 sigmoid + bias (``"logit"`` or ``"score"``) + Top-K routing.

    Optionally fuses logical-to-physical expert permutation (``logical_to_physical``),
    EP-local expert ID mapping (``[ep_start, ep_end) -> [0, ep_end - ep_start)``,
    else ``-1``), CUDA-graph padded-row masking (``num_token_non_padded``), and
    ``routed_scaling_factor`` weight scaling into the same kernel.

    Matches ``route_logit_space`` and ``route_score_space`` in
    ``nemotron_shortcut.py``; safely early-returns on ``M == 0`` (idle Attn-DP).
    """
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unsupported moe_router_bias_space={bias_space!r}.")
    num_tokens, num_experts = gating_output.shape
    if weights_out is None:
        weights_out = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device=gating_output.device
        )
    if ids_out is None:
        ids_out = torch.empty(
            (num_tokens, topk), dtype=torch.int32, device=gating_output.device
        )
    if num_tokens == 0:
        return weights_out, ids_out
    logits_c = gating_output.contiguous()
    bias_c = bias.contiguous() if bias is not None else logits_c
    has_non_padded = num_token_non_padded is not None
    non_padded_c = num_token_non_padded if has_non_padded else ids_out
    has_l2p = logical_to_physical is not None
    if has_l2p:
        if (
            not logical_to_physical.is_cuda
            or logical_to_physical.device != gating_output.device
            or logical_to_physical.dtype != torch.int32
            or not logical_to_physical.is_contiguous()
            or logical_to_physical.shape != (num_experts,)
        ):
            raise ValueError(
                f"logical_to_physical must be contiguous int32 CUDA tensor of shape ({num_experts},) on gating_output.device."
            )
    l2p_c = logical_to_physical if has_l2p else ids_out
    apply_scale = (
        routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0
    )
    scale_f = float(routed_scaling_factor) if apply_scale else 1.0
    map_ep_local = ep_end > ep_start
    if (
        num_experts == 512
        and topk == 12
        and logits_c.is_cuda
        and logits_c.dtype == torch.float32
        and logits_c.stride(0) % 4 == 0
        and logits_c.data_ptr() % 16 == 0
        and (
            bias is None
            or (bias_c.dtype == torch.float32 and bias_c.data_ptr() % 16 == 0)
        )
        and (not has_non_padded or non_padded_c.dtype == torch.int32)
        and bool(get_platform().is_sm90)
        and not batch_invariant_or_deterministic()
    ):
        _jit_sm90_sigmoid_topk().run_e512_k12(
            logits_c,
            bias_c,
            weights_out,
            ids_out,
            non_padded_c,
            l2p_c,
            scale_f,
            apply_scale,
            bias is not None,
            bias_space == "logit",
            renormalize,
            has_l2p,
            map_ep_local,
            ep_start if map_ep_local else 0,
            ep_end if map_ep_local else num_experts,
            has_non_padded,
        )
        return weights_out, ids_out
    block_e = triton.next_power_of_2(num_experts)
    _nemotron_shortcut_sigmoid_topk_kernel[(num_tokens,)](
        logits_c,
        bias_c,
        weights_out,
        ids_out,
        non_padded_c,
        l2p_c,
        logits_c.stride(0),
        weights_out.stride(0),
        ids_out.stride(0),
        scale_f,
        NUM_EXPERTS=num_experts,
        BLOCK_E=block_e,
        TOPK=topk,
        HAS_BIAS=bias is not None,
        BIAS_IN_LOGIT_SPACE=(bias_space == "logit"),
        RENORMALIZE=renormalize,
        APPLY_SCALE=apply_scale,
        HAS_L2P=has_l2p,
        MAP_EP_LOCAL=map_ep_local,
        EP_START=ep_start if map_ep_local else 0,
        EP_END=ep_end if map_ep_local else num_experts,
        HAS_NON_PADDED=has_non_padded,
        num_warps=4 if block_e <= 512 else 8,
    )
    return weights_out, ids_out
