# Copyright 2026 SGLang Team
#
# Adapted from https://github.com/gauravjain14/muse-okc-submissions
# (muse_moe_w4a16, commit 30a2bcfcee0f0f4b1a10043191a359c725c2f5e1, Apache-2.0);
# see python/sglang/kernels/jit/csrc/moe/sm90_mxfp4_w4a16/THIRD_PARTY_NOTICES.
#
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
"""JIT launcher and weight packer for SM90 W4A16 MXFP4 persistent fused MoE.

Supports non-gated unary soft-clamped ReLU^2 (``16 * tanh(x / 16) -> BF16 -> relu^2``)
MXFP4 (E2M1 weights with per-32 UE8M0 scales) routed experts on Hopper
(SM90 / H100 / H200), compiled through SGLang's ``load_jit`` TVM-FFI toolchain.

Kernel sources: ``kernels/jit/csrc/moe/sm90_mxfp4_w4a16/``.

Note: ``sglang.srt.*`` and TVM-FFI JIT helpers are imported lazily inside
functions so CPU-only callers (such as weight-packing unit tests) import this
module with zero CUDA/SRT dependencies.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SUPPORTED_CLAMP_LIMIT = 16.0
_MAX_SUPPORTED_EXPERTS = 512
_MAX_SUPPORTED_TOPK = 16
_PREFILL_MIN_M = 896
_PREFILL_CHUNK_TOKENS = 8192
_PREFILL_MAX_M = 8192
_PREFILL_EP_CHUNK_TOKENS = 10240
_PREFILL_EP_MAX_M = 32768


class _PrefillWorkspace(NamedTuple):
    xt: torch.Tensor
    h: torch.Tensor
    maps: torch.Tensor
    recv: torch.Tensor
    rev: torch.Tensor
    ucnt: torch.Tensor
    ctr: torch.Tensor
    max_m: int
    chunk: int
    plan_buf: torch.Tensor


def _prefill_min_m(max_chunk_m: int, intermediate_size: int) -> int:
    """Minimum token count to dispatch to the 2-CTA prefill kernel.

    For wide-intermediate shapes (``intermediate_size >= 6144``, ``E_local <= 128``),
    dispatch to 2-CTA prefill starting at ``M >= 768``; for narrower shapes with
    ``E_local <= 128`` (``max_chunk_m >= 1024``), use ``1025``; for ``E_local > 128``
    (``max_chunk_m == 512``), use ``896``.
    """
    if max_chunk_m >= 1024 and intermediate_size >= 6144:
        return 768
    return 1025 if max_chunk_m >= 1024 else _PREFILL_MIN_M


def _prefill_workspace_dims(
    expert_cap: int, num_global_experts: int = 0
) -> tuple[int, int]:
    """Return ``(max_m, chunk_tokens)`` for the shared prefill workspace.

    When ``expert_cap <= 128`` and ``num_global_experts >= 4 * expert_cap``
    (EP>=4 sharded MoE), <=25% of routes are local per rank. Sizing
    ``max_m=32768`` with ``chunk_tokens=10240`` lets a 32K prefill chunk execute
    in a single weight-streaming wave while ``prefill.cuh`` automatically slices
    into multiple kernel waves if a skewed batch exceeds the slot budget.
    """
    if expert_cap <= 128 and num_global_experts >= 4 * expert_cap:
        return _PREFILL_EP_MAX_M, _PREFILL_EP_CHUNK_TOKENS
    return _PREFILL_MAX_M, _PREFILL_CHUNK_TOKENS


_MXFP4_WEIGHT_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for name in ("uint8", "float4_e2m1fn_x2")
    if (dt := getattr(torch, name, None)) is not None
)
_MXFP4_SCALE_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for name in ("uint8", "float8_e8m0fnu")
    if (dt := getattr(torch, name, None)) is not None
)

# Shared per-device decode workspace and persistent parity counters. Safe across
# serialized MoE layers on one stream; concurrent multi-stream MoE launches on
# the same device are not supported.
_WORKSPACE_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_PREFILL_WS_CACHE: dict[tuple[int, int, int, int, int, int], _PrefillWorkspace] = {}
_ENC_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}
_LOGGED_SHAPES: set[tuple[int, int, int, int, int]] = set()


class Sm90Mxfp4XdecLayerState:
    """Packed MXFP4 weights and compiled JIT kernel handles for one MoE layer."""

    __slots__ = (
        "w13_packed",
        "gs13",
        "w2_packed",
        "gs2",
        "num_local_experts",
        "num_global_experts",
        "hidden_size",
        "intermediate_size",
        "expert_cap",
        "max_chunk_m",
        "top_k",
        "decode_mod",
        "prefill_mod",
        "decode_ws",
        "decode_ctr",
        "prefill_min_m",
    )

    def __init__(
        self,
        *,
        w13_packed: torch.Tensor,
        gs13: torch.Tensor,
        w2_packed: torch.Tensor,
        gs2: torch.Tensor,
        num_local_experts: int,
        num_global_experts: int = 0,
        hidden_size: int,
        intermediate_size: int,
        expert_cap: int,
        max_chunk_m: int,
        top_k: int,
        decode_mod: Any = None,
        prefill_mod: Any = None,
        decode_ws: torch.Tensor | None = None,
        decode_ctr: torch.Tensor | None = None,
    ) -> None:
        self.w13_packed = w13_packed
        self.gs13 = gs13
        self.w2_packed = w2_packed
        self.gs2 = gs2
        self.num_local_experts = num_local_experts
        self.num_global_experts = num_global_experts or num_local_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.expert_cap = expert_cap
        self.max_chunk_m = max_chunk_m
        self.top_k = top_k
        self.decode_mod = decode_mod
        self.prefill_mod = prefill_mod
        self.decode_ws = decode_ws
        self.decode_ctr = decode_ctr
        self.prefill_min_m = _prefill_min_m(max_chunk_m, intermediate_size)


def _decoded(pair: int) -> int:
    """16 FP4 codes decoded by the register decoder from a stored 64-bit pair.

    Mirrors the in-register Hopper FP4-to-BF16 unpack sequence used by the
    SM90 MXFP4 W4A16 MoE kernels under ``csrc/moe/sm90_mxfp4_w4a16/``.
    """
    w0, w1 = pair & 0xFFFFFFFF, pair >> 32

    def rotl(x: int, n: int) -> int:
        return (x << n | x >> (32 - n)) & 0xFFFFFFFF

    f = (w0 >> 8 & 255) | (w1 & 255) << 8 | (w0 >> 24) << 16 | (w1 >> 16 & 255) << 24
    regs = (
        w0,
        (w0 << 2) ^ f,
        w0 << 6,
        rotl(w0, 12),
        w1,
        w1 << 4,
        rotl(w1, 10),
        rotl(w1, 14) ^ f,
    )
    codes = 0
    for n in range(16):
        o = regs[n // 2] >> 16 * (n % 2)
        codes |= ((o >> 6 & 7) | (o >> 15 & 1) << 3) << 4 * n
    return codes


def _signed64(v: int) -> int:
    return v - (v >> 63 << 64)


@functools.cache
def _code_encode_table_cpu() -> torch.Tensor:
    """GF(2) inverse lookup table ``enc[i, b]`` -> stored int64 word pair."""
    rows = [[_decoded(1 << k), 1 << k] for k in range(64)]
    for i in range(64):
        pivot = next(r for r in rows[i:] if r[0] >> i & 1)
        rows.remove(pivot)
        rows.insert(i, pivot)
        for r in rows:
            if r is not pivot and r[0] >> i & 1:
                r[0] ^= pivot[0]
                r[1] ^= pivot[1]
    byte = torch.arange(256, dtype=torch.int64)
    enc = torch.zeros(8, 256, dtype=torch.int64)
    for k, (_, pair) in enumerate(rows):
        enc[k // 8] ^= (byte >> (k % 8) & 1) * _signed64(pair)
    return enc


def _get_enc_table(device: torch.device) -> torch.Tensor:
    table = _ENC_TABLE_CACHE.get(device)
    if table is None:
        table = _code_encode_table_cpu().to(device=device)
        _ENC_TABLE_CACHE[device] = table
    return table


def select_expert_cap(num_local_experts: int) -> tuple[int, int]:
    """Return ``(expert_cap, max_chunk_m)`` tuned for SM90 228 KiB shared memory."""
    if num_local_experts <= 64:
        return 64, 1024
    if num_local_experts <= 128:
        return 128, 1024
    return 512, 512


@functools.cache
def _load_decode_module(
    hidden_size: int, intermediate_size: int, expert_cap: int
) -> Module:
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(hidden_size, intermediate_size)
    cls = f"sm90_mxfp4_w4a16_moe::Sm90Mxfp4DecodeMoE<{args}>"
    return load_jit(
        "sm90_mxfp4_w4a16_decode",
        *args,
        f"e{expert_cap}",
        cuda_files=["moe/sm90_mxfp4_w4a16/decode_entry.cuh"],
        cuda_wrappers=[
            ("run", f"{cls}::run"),
            ("workspace_bytes", f"{cls}::workspace_bytes"),
            ("counter_words", f"{cls}::counter_words"),
        ],
        extra_cuda_cflags=[f"-DSGLANG_SM90_MXFP4_MAX_LOCAL_EXPERTS={expert_cap}"],
        cuda_arch_policy="specific",
    )


@functools.cache
def _load_prefill_module(
    hidden_size: int, intermediate_size: int, expert_cap: int
) -> Module:
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(hidden_size, intermediate_size)
    cls = f"sm90_mxfp4_w4a16_moe::Sm90Mxfp4PrefillMoE<{args}>"
    return load_jit(
        "sm90_mxfp4_w4a16_prefill",
        *args,
        f"e{expert_cap}",
        cuda_files=["moe/sm90_mxfp4_w4a16/prefill_entry.cuh"],
        cuda_wrappers=[
            ("init", f"{cls}::init"),
            ("run", f"{cls}::run"),
            ("counter_words", f"{cls}::counter_words"),
            ("map_bytes", f"{cls}::map_bytes"),
            ("plan_bytes", f"{cls}::plan_bytes"),
            ("max_chunk_tokens", f"{cls}::max_chunk_tokens"),
            ("ucnt_stride", f"{cls}::ucnt_stride"),
            ("slots", f"{cls}::slots"),
        ],
        extra_cuda_cflags=[f"-DSGLANG_SM90_MXFP4_MAX_LOCAL_EXPERTS={expert_cap}"],
        cuda_arch_policy="specific",
    )


def _get_prefill_workspace(
    *,
    device: torch.device,
    prefill_mod: Any,
    hidden_size: int,
    intermediate_size: int,
    expert_cap: int,
    top_k: int,
    num_global_experts: int = 0,
) -> _PrefillWorkspace:
    """Return a fixed-size prefill workspace cached per device and shape.

    Allocated once during ``prepare_sm90_mxfp4_xdec_layer()`` before KV cache
    sizing and never reallocated or freed at runtime (batches with
    ``M > max_m`` are chunked into slices of at most ``max_m`` tokens).
    """
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        dev_idx,
        hidden_size,
        intermediate_size,
        expert_cap,
        top_k,
        num_global_experts,
    )
    cached = _PREFILL_WS_CACHE.get(key)
    if cached is not None:
        return cached
    max_m, default_chunk = _prefill_workspace_dims(expert_cap, num_global_experts)
    max_kernel_chunk = int(prefill_mod.max_chunk_tokens())
    chunk = min(default_chunk, max_kernel_chunk)
    chunk = min(max_kernel_chunk, max(128, (chunk // 128) * 128))
    slots = int(prefill_mod.slots(chunk, top_k))
    xt = torch.empty((slots, hidden_size), dtype=torch.bfloat16, device=device)
    h = torch.empty((slots, intermediate_size), dtype=torch.bfloat16, device=device)
    maps = torch.empty(int(prefill_mod.map_bytes()), dtype=torch.uint8, device=device)
    prefill_mod.init(xt, h, maps)
    recv = torch.empty((top_k, max_m, hidden_size), dtype=torch.bfloat16, device=device)
    # prefill.cuh indexes `rev` with hardcoded stride kTopKSlots (_MAX_SUPPORTED_TOPK=16).
    rev = torch.empty(
        (expert_cap + 1) * _MAX_SUPPORTED_TOPK * max_m,
        dtype=torch.int32,
        device=device,
    )
    ucnt = torch.empty(
        ((max_m + 127) // 128) * int(prefill_mod.ucnt_stride()),
        dtype=torch.int32,
        device=device,
    )
    ctr = torch.zeros(
        int(prefill_mod.counter_words()), dtype=torch.int32, device=device
    )
    plan_buf = torch.empty(
        int(prefill_mod.plan_bytes()), dtype=torch.uint8, device=device
    )
    entry = _PrefillWorkspace(
        xt=xt,
        h=h,
        maps=maps,
        recv=recv,
        rev=rev,
        ucnt=ucnt,
        ctr=ctr,
        max_m=max_m,
        chunk=chunk,
        plan_buf=plan_buf,
    )
    _PREFILL_WS_CACHE[key] = entry
    return entry


def _get_workspace(
    *, device: torch.device, decode_mod: Any, max_chunk_m: int
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    req_bytes = int(decode_mod.workspace_bytes(max_chunk_m))
    req_ctr = int(decode_mod.counter_words())
    entry = _WORKSPACE_CACHE.get((dev_idx, req_ctr))
    if entry is not None and entry[0].numel() >= req_bytes:
        return entry
    # Preserve existing counter buffer if already allocated (keeps parity state intact
    # across serialized launches; decode.cuh advances counters monotonically per call).
    ctr = (
        entry[1]
        if entry is not None
        else torch.zeros(req_ctr, dtype=torch.int32, device=device)
    )
    ws = torch.empty(req_bytes, dtype=torch.uint8, device=device)
    _WORKSPACE_CACHE[(dev_idx, req_ctr)] = (ws, ctr)
    return ws, ctr


def _pack_mxfp4_batch(
    *,
    packed_u8: torch.Tensor,
    sf_u8: torch.Tensor,
    enc: torch.Tensor,
    pi_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a batch of ``[B, R, K/2]`` MXFP4 weights + ``[B, R, K/32]`` UE8M0 scales.

    UE8M0 scales must be finite (``<= 254``; ``0xFF`` is NaN per the OCP MX spec).
    Per-expert shifts keep ``e_stored`` in ``[1, 254]`` and ``gs = 2^(126 - shift)``
    exact in FP32 for typical checkpoint exponent windows (nonzero spread ``<= 126``).
    """
    B, R, half_k = packed_u8.shape
    K = half_k * 2
    kc = K // 256
    r_blk = R // 256

    if pi_inv is not None:
        packed_u8 = (
            packed_u8.view(B, R // 64, 32, 2, half_k)[:, :, pi_inv]
            .reshape(B, R, half_k)
            .contiguous()
        )
        sf_u8 = (
            sf_u8.view(B, R // 64, 32, 2, -1)[:, :, pi_inv]
            .reshape(B, R, -1)
            .contiguous()
        )

    codes = torch.stack((packed_u8 & 15, packed_u8 >> 4), dim=-1).reshape(B, R, K)
    sf_i32 = sf_u8.to(torch.int32)
    max_e = sf_i32.amax(dim=(1, 2))
    if bool((max_e > 254).any()):
        raise ValueError("UE8M0 scale_u8 contains NaN exponent 0xFF (> 254)")
    shift = 254 - max_e  # [B]
    e_stored = (sf_i32 + shift.view(B, 1, 1)).clamp(min=1, max=254).to(torch.uint8)
    # Zero out FP4 codes wherever the original UE8M0 scale was 0 (subnormal/zero).
    zero_mask = (sf_u8 == 0).repeat_interleave(32, dim=2)
    codes = codes.masked_fill(zero_mask, 0)

    gs = torch.pow(2.0, (126 - shift).to(torch.float32)).contiguous()

    c = (
        codes.view(B, R // 16, 2, 8, kc, 4, 4, 4, 2, 2)
        .permute(0, 4, 1, 5, 3, 6, 7, 8, 2, 9)
        .reshape(B, -1, 16)
    )
    pairs = torch.zeros((c.shape[0], c.shape[1]), dtype=torch.int64, device=c.device)
    for i in range(8):
        byte_idx = (c[:, :, 2 * i] | (c[:, :, 2 * i + 1] << 4)).long()
        pairs ^= enc[i][byte_idx]
    del c

    # Deduplicated MXFP4 (per-32) UE8M0 scales: 2048 B per 256x256 block (128 B/RG).
    scales = (
        e_stored.reshape(B, R // 32, 2, 2, 8, kc, 4, 2)
        .permute(0, 5, 1, 4, 7, 2, 6, 3)
        .reshape(B, kc, r_blk, 2048)
        .contiguous()
    )
    packed_out = torch.cat(
        [pairs.view(torch.uint8).view(B, kc, r_blk, 32768), scales], dim=-1
    ).contiguous()
    return packed_out, gs


def pack_mxfp4_weights(
    *,
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    batch_size: int = 16,
    permute_g1_slab: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[E, R, K/2]`` uint8 MXFP4 weights + ``[E, R, K/32]`` UE8M0 scales."""
    if weight_u8.ndim != 3:
        raise ValueError(
            f"weight_u8 must be 3D [E, R, K/2], got shape={tuple(weight_u8.shape)}"
        )
    E, R, half_k = weight_u8.shape
    K = half_k * 2
    if R <= 0 or R % 256 != 0 or K <= 0 or K % 256 != 0:
        raise ValueError(f"R and K must be positive multiples of 256, got R={R}, K={K}")
    if scale_u8.shape != (E, R, K // 32):
        raise ValueError(
            f"scale_u8 shape mismatch: got {tuple(scale_u8.shape)}, "
            f"expected {(E, R, K // 32)}"
        )
    kc = K // 256
    r_blk = R // 256
    device = weight_u8.device
    enc = _get_enc_table(device)

    pi_inv = None
    if permute_g1_slab:
        s = torch.arange(32, device=device)
        wq, wa = s >> 2, s & 3
        pi = 16 * (wq & 1) + 4 * wa + (wq >> 1)
        pi_inv = torch.argsort(pi)

    packed = torch.empty((E, kc, r_blk, 34816), dtype=torch.uint8, device=device)
    gs = torch.empty((E,), dtype=torch.float32, device=device)
    for e0 in range(0, E, batch_size):
        e1 = min(e0 + batch_size, E)
        p_blk, g_blk = _pack_mxfp4_batch(
            packed_u8=weight_u8[e0:e1],
            sf_u8=scale_u8[e0:e1],
            enc=enc,
            pi_inv=pi_inv,
        )
        packed[e0:e1].copy_(p_blk)
        gs[e0:e1].copy_(g_blk)
    return packed, gs


def can_use_sm90_mxfp4_xdec(layer: torch.nn.Module) -> bool:
    """Return True if this FusedMoE layer satisfies every SM90 MXFP4 invariant.

    Note: ``prepare_sm90_mxfp4_xdec_layer`` replaces raw ``w13_weight`` /
    ``w2_weight`` parameters in place, so callers must not enable this path
    alongside dynamic weight-rebalancing/refit flows (e.g. EPLB) that read the
    raw checkpoint tensors after load. Activation clamp uses soft-clamp
    ``16 * tanh(x / 16) -> BF16 -> relu^2``.
    """
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.layers.quantization.mxfp8_input import (
        batch_invariant_or_deterministic,
    )

    if not envs.SGLANG_USE_SM90_MXFP4_W4A16_MOE.get():
        return False
    if batch_invariant_or_deterministic():
        return False
    if not torch.cuda.is_available():
        return False

    w13 = getattr(layer, "w13_weight", None)
    s13 = getattr(layer, "w13_weight_scale", None)
    w2 = getattr(layer, "w2_weight", None)
    s2 = getattr(layer, "w2_weight_scale", None)
    if w13 is None or s13 is None or w2 is None or s2 is None:
        return False
    if (
        w13.dtype not in _MXFP4_WEIGHT_DTYPES
        or w2.dtype not in _MXFP4_WEIGHT_DTYPES
        or s13.dtype not in _MXFP4_SCALE_DTYPES
        or s2.dtype not in _MXFP4_SCALE_DTYPES
    ):
        return False

    if not (w13.is_cuda and s13.is_cuda and w2.is_cuda and s2.is_cuda) or not (
        w13.device == s13.device == w2.device == s2.device
    ):
        return False

    if torch.cuda.get_device_capability(w13.device) != (9, 0):
        return False

    cfg = getattr(layer, "moe_runner_config", None)
    if cfg is None:
        return False
    if cfg.is_gated:
        return False
    if cfg.activation != "relu2":
        return False
    if (
        cfg.gemm1_clamp_limit is None
        or abs(float(cfg.gemm1_clamp_limit) - _SUPPORTED_CLAMP_LIMIT) > 1e-6
    ):
        return False
    if layer.params_dtype != torch.bfloat16:
        return False
    if getattr(layer, "with_bias", False):
        return False
    if layer.num_local_experts > _MAX_SUPPORTED_EXPERTS:
        return False
    if cfg.top_k > _MAX_SUPPORTED_TOPK:
        return False
    if layer.hidden_size % 256 != 0 or layer.intermediate_size_per_partition % 256 != 0:
        return False
    if (
        layer.hidden_size // 256 > 32
        or layer.intermediate_size_per_partition // 256 > 32
    ):
        return False
    if not get_moe_a2a_backend().is_none():
        return False
    return True


def prepare_sm90_mxfp4_xdec_layer(layer: torch.nn.Module) -> None:
    """Pack raw checkpoint MXFP4 weights into SM90 layout in place (steady-state zero dual storage)."""
    hidden_size = int(layer.hidden_size)
    intermediate_size = int(layer.intermediate_size_per_partition)
    num_local_experts = int(layer.num_local_experts)
    num_global_experts = int(getattr(layer, "num_experts", num_local_experts))
    top_k = int(layer.moe_runner_config.top_k)
    expert_cap, max_chunk_m = select_expert_cap(num_local_experts)

    decode_mod = _load_decode_module(hidden_size, intermediate_size, expert_cap)
    prefill_mod = _load_prefill_module(hidden_size, intermediate_size, expert_cap)

    w13_u8 = layer.w13_weight.data.view(torch.uint8)
    s13_u8 = layer.w13_weight_scale.data.view(torch.uint8)
    w13_packed, gs13 = pack_mxfp4_weights(
        weight_u8=w13_u8, scale_u8=s13_u8, permute_g1_slab=True
    )
    del w13_u8, s13_u8
    delattr(layer, "w13_weight")
    delattr(layer, "w13_weight_scale")
    torch.cuda.empty_cache()

    w2_u8 = layer.w2_weight.data.view(torch.uint8)
    s2_u8 = layer.w2_weight_scale.data.view(torch.uint8)
    w2_packed, gs2 = pack_mxfp4_weights(weight_u8=w2_u8, scale_u8=s2_u8)
    del w2_u8, s2_u8
    delattr(layer, "w2_weight")
    delattr(layer, "w2_weight_scale")
    torch.cuda.empty_cache()

    layer.register_parameter(
        "w13_xdec_weight", torch.nn.Parameter(w13_packed, requires_grad=False)
    )
    layer.register_parameter(
        "w13_xdec_gs", torch.nn.Parameter(gs13, requires_grad=False)
    )
    layer.register_parameter(
        "w2_xdec_weight", torch.nn.Parameter(w2_packed, requires_grad=False)
    )
    layer.register_parameter("w2_xdec_gs", torch.nn.Parameter(gs2, requires_grad=False))

    # Pre-allocate shared per-device workspaces before KV cache profiling.
    ws, ctr = _get_workspace(
        device=w13_packed.device, decode_mod=decode_mod, max_chunk_m=max_chunk_m
    )
    _get_prefill_workspace(
        device=w13_packed.device,
        prefill_mod=prefill_mod,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        expert_cap=expert_cap,
        top_k=top_k,
        num_global_experts=num_global_experts,
    )

    layer.sm90_mxfp4_xdec_state = Sm90Mxfp4XdecLayerState(
        w13_packed=w13_packed,
        gs13=gs13,
        w2_packed=w2_packed,
        gs2=gs2,
        num_local_experts=num_local_experts,
        num_global_experts=num_global_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        expert_cap=expert_cap,
        max_chunk_m=max_chunk_m,
        top_k=top_k,
        decode_mod=decode_mod,
        prefill_mod=prefill_mod,
        decode_ws=ws,
        decode_ctr=ctr,
    )
    log_key = (
        hidden_size,
        intermediate_size,
        num_local_experts,
        expert_cap,
        max_chunk_m,
    )
    if log_key not in _LOGGED_SHAPES:
        _LOGGED_SHAPES.add(log_key)
        logger.info(
            "Enabled SM90 persistent W4A16 MXFP4 fused MoE "
            "(H=%d, I=%d, E_local=%d, cap=%d, max_chunk_m=%d).",
            hidden_size,
            intermediate_size,
            num_local_experts,
            expert_cap,
            max_chunk_m,
        )


def run_sm90_mxfp4_xdec_moe(
    *,
    state: Sm90Mxfp4XdecLayerState,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM90 persistent W4A16 MXFP4 MoE, chunking large batches automatically.

    Ownership of ``routed_scaling_factor``: when provided (and ``!= 1.0``),
    this function multiplies ``topk_weights`` by ``routed_scaling_factor``; the
    caller must not also pre-scale ``topk_weights`` or post-scale ``out``.
    """
    if state.decode_mod is None:
        raise ValueError("state.decode_mod must be initialized before running MoE")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(
            f"hidden_states must be torch.bfloat16, got {hidden_states.dtype}"
        )
    if state.top_k <= 0 or state.top_k > _MAX_SUPPORTED_TOPK:
        raise ValueError(
            f"state.top_k must be in [1, {_MAX_SUPPORTED_TOPK}], got {state.top_k}"
        )
    x = hidden_states.reshape(-1, state.hidden_size).contiguous()
    M = x.shape[0]
    if topk_ids.shape != (M, state.top_k) or topk_weights.shape != (M, state.top_k):
        raise ValueError(
            f"topk_ids/topk_weights shape mismatch: got {tuple(topk_ids.shape)} / "
            f"{tuple(topk_weights.shape)}, expected ({M}, {state.top_k})"
        )
    if out is not None:
        if (
            out.shape != (M, state.hidden_size)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.device != x.device
        ):
            raise ValueError(
                f"out mismatch: got shape={tuple(out.shape)} dtype={out.dtype} "
                f"contiguous={out.is_contiguous()} device={out.device}, expected "
                f"shape=({M}, {state.hidden_size}) dtype=torch.bfloat16 "
                f"contiguous=True device={x.device}"
            )
    if M == 0:
        if out is not None:
            return out
        return torch.empty(
            (0, state.hidden_size), dtype=torch.bfloat16, device=x.device
        )
    ids = (
        topk_ids
        if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        else topk_ids.to(torch.int32).contiguous()
    )
    tw = (
        topk_weights
        if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
        else topk_weights.to(torch.float32).contiguous()
    )
    if routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0:
        tw = tw * float(routed_scaling_factor)

    if out is None:
        out = torch.empty((M, state.hidden_size), dtype=torch.bfloat16, device=x.device)
    if state.decode_ws is not None and state.decode_ctr is not None:
        ws, ctr = state.decode_ws, state.decode_ctr
    else:
        ws, ctr = _get_workspace(
            device=x.device, decode_mod=state.decode_mod, max_chunk_m=state.max_chunk_m
        )

    if (
        M >= state.prefill_min_m
        and state.prefill_mod is not None
        and not torch.cuda.is_current_stream_capturing()
    ):
        pws = _get_prefill_workspace(
            device=x.device,
            prefill_mod=state.prefill_mod,
            hidden_size=state.hidden_size,
            intermediate_size=state.intermediate_size,
            expert_cap=state.expert_cap,
            top_k=state.top_k,
            num_global_experts=state.num_global_experts,
        )
        for m0 in range(0, M, pws.max_m):
            m1 = min(m0 + pws.max_m, M)
            slice_m = m1 - m0
            if slice_m >= state.prefill_min_m:
                state.prefill_mod.run(
                    x[m0:m1],
                    ids[m0:m1],
                    tw[m0:m1],
                    state.w13_packed,
                    state.gs13,
                    state.w2_packed,
                    state.gs2,
                    out[m0:m1],
                    pws.recv,
                    pws.xt,
                    pws.h,
                    pws.maps,
                    pws.rev,
                    pws.ucnt,
                    pws.ctr,
                    pws.plan_buf,
                    state.num_local_experts,
                    pws.chunk,
                )
            else:
                for dm0 in range(m0, m1, state.max_chunk_m):
                    dm1 = min(dm0 + state.max_chunk_m, m1)
                    state.decode_mod.run(
                        x[dm0:dm1],
                        ids[dm0:dm1],
                        tw[dm0:dm1],
                        state.w13_packed,
                        state.gs13,
                        state.w2_packed,
                        state.gs2,
                        out[dm0:dm1],
                        ws,
                        ctr,
                        state.num_local_experts,
                    )
        return out

    if M <= state.max_chunk_m:
        state.decode_mod.run(
            x,
            ids,
            tw,
            state.w13_packed,
            state.gs13,
            state.w2_packed,
            state.gs2,
            out,
            ws,
            ctr,
            state.num_local_experts,
        )
        return out

    for m0 in range(0, M, state.max_chunk_m):
        m1 = min(m0 + state.max_chunk_m, M)
        state.decode_mod.run(
            x[m0:m1],
            ids[m0:m1],
            tw[m0:m1],
            state.w13_packed,
            state.gs13,
            state.w2_packed,
            state.gs2,
            out[m0:m1],
            ws,
            ctr,
            state.num_local_experts,
        )
    return out
