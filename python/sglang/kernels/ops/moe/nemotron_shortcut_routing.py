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

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _nemotron_shortcut_sigmoid_topk_kernel(
    logits_ptr,
    bias_ptr,
    weights_out_ptr,
    ids_out_ptr,
    stride_l,
    stride_o,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_IN_LOGIT_SPACE: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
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
        tl.store(ids_out_ptr + row * stride_o + k, best_idx.to(tl.int32))
        tl.store(weights_out_ptr + row * stride_o + k, best_score)
        w_sum += best_score
        keys = tl.where(is_best, -float("inf"), keys)

    if RENORMALIZE:
        inv_sum = 1.0 / (w_sum + 1e-20)
        for k in tl.static_range(TOPK):
            w_k = tl.load(weights_out_ptr + row * stride_o + k)
            tl.store(weights_out_ptr + row * stride_o + k, w_k * inv_sum)


def nemotron_shortcut_sigmoid_topk_triton(
    *,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: Optional[torch.Tensor],
    bias_space: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 sigmoid + bias (``"logit"`` or ``"score"``) + Top-K routing.

    Matches ``route_logit_space`` and ``route_score_space`` in
    ``nemotron_shortcut.py``; safely early-returns on ``M == 0`` (idle Attn-DP).
    """
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unsupported moe_router_bias_space={bias_space!r}.")
    num_tokens, num_experts = gating_output.shape
    weights_out = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=gating_output.device
    )
    ids_out = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=gating_output.device
    )
    if num_tokens == 0:
        return weights_out, ids_out
    logits_c = gating_output.contiguous()
    bias_c = bias.contiguous() if bias is not None else logits_c
    block_e = triton.next_power_of_2(num_experts)
    _nemotron_shortcut_sigmoid_topk_kernel[(num_tokens,)](
        logits_c,
        bias_c,
        weights_out,
        ids_out,
        logits_c.stride(0),
        weights_out.stride(0),
        NUM_EXPERTS=num_experts,
        BLOCK_E=block_e,
        TOPK=topk,
        HAS_BIAS=bias is not None,
        BIAS_IN_LOGIT_SPACE=(bias_space == "logit"),
        RENORMALIZE=renormalize,
        num_warps=4 if block_e <= 512 else 8,
    )
    return weights_out, ids_out
