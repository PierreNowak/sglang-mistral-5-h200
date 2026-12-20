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
"""One-sided NVLink per-chunk expert loan for dynamic EP prefill load balancing.

When an EP-sharded prefill chunk exhibits dynamic domain skew (a single EP rank
exceeds the single-wave route slot budget and spills into a second
weight-streaming wave while other EP ranks sit idle), idle ranks pull 1..L hot
expert slices directly from the overloaded rank's VRAM over NVLink copy engines
(via ``cudaIpcOpenMemHandle`` with ``LazyEnablePeerAccess`` and
``cudaMemcpyAsync``) overlapped behind the main MoE kernel, execute a small
borrowed-slice MoE kernel, and accumulate into their partial routed output
before ReduceScatter.

Invariants:
- Single-block GPU histogram + deterministic wave-aware greedy planner on group
  rank 0 followed by a 64-byte device-side NCCL broadcast guarantees rank
  consensus.
- Deterministic token-hash route split ``((t * 2654435761) >> 26) & 63 < frac_k``
  guarantees route-exact multiset conservation (every valid ``(t, k)`` route
  executes on exactly one rank).
- Host ordering: host syncs the 64-byte pinned plan only after the main MoE
  kernel is already enqueued on the compute stream.
- Double-buffered loan weight storage (``2 * L`` slots, ~89 MiB total at
  ``L=4``) + per-buffer ``loan_done`` and ``plan_consumed`` events prevent WAR
  hazards on both loan weight buffers and ``plan_dev`` across streams.
- Eagerly finalized once right after model weight loading (before KV cache
  sizing and CUDA graph capture) and cleanly invalidated on weight updates or
  process exit via ``cudaIpcCloseMemHandle``.
- Prefill only (``M >= EP_CHUNK_LOAN_MIN_PREFILL_M``), never inside CUDA graph
  capture or decode.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
from typing import Any, Optional

import torch
import torch.distributed as dist
import triton

from sglang.kernels.ops.moe.ep_chunk_loan_kernels import (
    _hist_global_phys_ids_kernel,
    _plan_ep_chunk_loan_kernel,
    _remap_ep_loan_kernel,
)
from sglang.srt.distributed.device_communicators.cuda_wrapper import (
    CudaRTLibrary,
    cudaIpcMemHandle_t,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic

logger = logging.getLogger(__name__)

_PLAN_ROW_INTS = 4  # (src_rank, dst_rank, global_expert_id, frac_k_of_64)
EP_CHUNK_LOAN_MIN_PREFILL_M = 8192

# Calibrated H200 / SM90 W4A16 MXFP4 prefill cost model constants:
# - WAVE_FIXED_MS: fixed per-wave weight-streaming cost (ms) for 128 local experts.
# - ROUTE_US_PER_K: marginal compute time (us) per 1K routes in main MoE.
# - LOAN_FIXED_MS / LOAN_US_PER_K: fixed launch + marginal compute time for borrowed slice.
# - MIN_SAVE_MS: minimum predicted makespan reduction required to trigger a loan.
_WAVE_FIXED_MS = 1.45
_ROUTE_US_PER_K = 56.0
_LOAN_FIXED_MS = 0.25
_LOAN_US_PER_K = 63.0
_MIN_SAVE_MS = 0.35

_PER_EXPERT_TENSOR_FIELDS = ("w13_packed", "gs13", "w2_packed", "gs2")


_DEFAULT_LOAN_SLOTS = 4


def ep_chunk_loan_max_l() -> int:
    from sglang.srt.runtime_context import get_platform

    if (
        not get_platform().is_sm90
        or not envs.SGLANG_MISTRAL5_OPT_DIST.get()
        or batch_invariant_or_deterministic()
    ):
        return 0
    return _DEFAULT_LOAN_SLOTS


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _allocator_uses_expandable_segments() -> bool:
    for env_name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        alloc_conf = os.environ.get(env_name, "")
        normalized = "".join(alloc_conf.lower().split())
        if "expandable_segments:true" in normalized:
            return True
    return False


def _state_attr_names(st: Any) -> tuple[str, ...]:
    """Return all attribute names on ``st``, supporting both ``__slots__`` and ``__dict__``."""
    names: list[str] = []
    for cls in type(st).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            names.append(slots)
        else:
            names.extend(slots)
    if hasattr(st, "__dict__"):
        names.extend(st.__dict__.keys())
    return tuple(dict.fromkeys(names))


class EpChunkLoanManager:
    """Process-local manager for one-sided NVLink per-chunk expert loans."""

    def __init__(
        self,
        *,
        ep_group,
        device: torch.device,
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        num_global_experts: int,
        top_k: int,
        max_l: int,
    ) -> None:
        self.ep_group = ep_group
        self.ep_size = int(ep_group.world_size)
        self.ep_rank = int(ep_group.rank_in_group)
        self.device = device
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_local_experts = int(num_local_experts)
        self.num_global_experts = int(num_global_experts)
        self.top_k = int(top_k)
        self.max_l = int(max_l)

        self._layers: dict[int, Any] = {}  # layer_id -> Sm90Mxfp4XdecLayerState
        self._peer_ptrs: dict[int, dict[int, dict[str, tuple[int, int]]]] = {}
        self._opened_bases: list[ctypes.c_void_p] = []
        self._finalized = False
        self.enabled = False

        # Double-buffered loan states, streams, events, and 64B pinned plan buffers
        self._parity = 0
        self._copy_stream: Optional[torch.cuda.Stream] = None
        self._loan_done_events: list[torch.cuda.Event] = []
        self._copy_done_events: list[torch.cuda.Event] = []
        self._plan_ready_events: list[torch.cuda.Event] = []
        self._plan_consumed_events: list[torch.cuda.Event] = []
        self._loan_states: list[Any] = []
        self._hist_buf = torch.zeros(
            (self.num_global_experts,), dtype=torch.int32, device=device
        )
        self._plan_dev = [
            torch.zeros(
                (self.max_l + 1, _PLAN_ROW_INTS), dtype=torch.int32, device=device
            )
            for _ in range(2)
        ]
        self._plan_pinned = [
            torch.zeros(
                (self.max_l + 1, _PLAN_ROW_INTS),
                dtype=torch.int32,
                pin_memory=True,
            )
            for _ in range(2)
        ]
        self._cudart: Optional[CudaRTLibrary] = None
        self._cu_get_range = None
        self._slot_budget = self._resolve_slot_budget()

    def _resolve_slot_budget(self) -> int:
        from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
            _PREFILL_EP_CHUNK_TOKENS,
        )

        return int(_PREFILL_EP_CHUNK_TOKENS) * self.top_k

    def register_layer(self, layer_id: int, xdec_state: Any) -> None:
        lid = int(layer_id)
        if self._finalized:
            raise RuntimeError(
                f"Cannot register layer {lid} after EpChunkLoanManager is finalized."
            )
        if lid in self._layers:
            raise RuntimeError(
                f"Duplicate layer_id {lid} registered in EpChunkLoanManager."
            )
        self._layers[lid] = xdec_state

    def is_layer_registered(self, layer_id: int) -> bool:
        return self.enabled and int(layer_id) in self._peer_ptrs

    def close(self, *, sync: bool = True) -> None:
        """Close all opened IPC peer mappings and disable this manager."""
        self.enabled = False
        self._peer_ptrs.clear()
        self._loan_states.clear()
        if self._cudart is not None and self._opened_bases:
            if sync:
                try:
                    if torch.cuda.is_initialized():
                        torch.cuda.synchronize(self.device)
                except Exception:
                    pass
            for base_ptr in self._opened_bases:
                try:
                    self._cudart.cudaIpcCloseMemHandle(base_ptr)
                except Exception:
                    pass
        self._opened_bases.clear()

    def _check_static_eligibility(self) -> tuple[bool, str]:
        if self.max_l <= 0 or self.ep_size < 2 or self.ep_size > 8:
            return False, f"invalid_ep_or_l(ep={self.ep_size},max_l={self.max_l})"
        if not _is_power_of_two(self.num_global_experts):
            return False, f"non_pow2_experts({self.num_global_experts})"
        if (
            self.num_global_experts % self.ep_size != 0
            or self.num_global_experts // self.ep_size != self.num_local_experts
        ):
            return (
                False,
                f"uneven_ep_partition(E={self.num_global_experts},E_loc={self.num_local_experts},ep={self.ep_size})",
            )
        if self.top_k <= 0 or self.top_k > 16:
            return False, f"unsupported_topk({self.top_k})"
        if batch_invariant_or_deterministic():
            return False, "deterministic_mode"
        if _allocator_uses_expandable_segments():
            return False, "expandable_segments"

        # Verify runtime execution flags and group consensus invariants.
        from sglang.srt.runtime_context import get_exec, get_parallel

        try:
            exec_ctx = get_exec()
        except RuntimeError:
            exec_ctx = None
        if exec_ctx is not None:
            if exec_ctx.features.enable_memory_saver:
                return False, "enable_memory_saver"
            if exec_ctx.moe.enable_eplb:
                return False, "enable_eplb"
            if exec_ctx.moe.expert_distribution_recorder_mode is not None:
                return False, "expert_distribution_recorder"

        try:
            parallel = get_parallel()
        except RuntimeError:
            parallel = None
        if parallel is not None:
            tp_group = parallel.tp_group
            if tp_group is not None and list(tp_group.ranks) != list(
                self.ep_group.ranks
            ):
                return (
                    False,
                    f"tp_ep_group_mismatch(tp={tp_group.ranks},ep={self.ep_group.ranks})",
                )
        return True, ""

    def ensure_finalized(self) -> bool:
        if self._finalized:
            return self.enabled
        static_ok, disable_reason = self._check_static_eligibility()
        local_ok = 1 if static_ok and len(self._layers) > 0 else 0
        if static_ok and len(self._layers) == 0:
            disable_reason = "no_registered_layers"

        # Verify all EP ranks are on the same physical node (IPC handles are intra-node only).
        same_node = in_the_same_node_as(self.ep_group.cpu_group, source_rank=0)
        if local_ok and not all(same_node):
            local_ok = 0
            disable_reason = f"multi_node_ep(same_node={same_node})"

        # Gather CUDA device indices to verify full-mesh P2P access on this node.
        my_dev_idx = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        all_devs = [None] * self.ep_size
        dist.all_gather_object(all_devs, my_dev_idx, group=self.ep_group.cpu_group)
        if local_ok:
            for r, peer_dev in enumerate(all_devs):
                if r != self.ep_rank:
                    if int(
                        peer_dev
                    ) == my_dev_idx or not torch.cuda.can_device_access_peer(
                        my_dev_idx, int(peer_dev)
                    ):
                        local_ok = 0
                        disable_reason = (
                            f"no_p2p(my={my_dev_idx},peer={peer_dev},all={all_devs})"
                        )
                        break

        # Validate per-expert tensor layout consistency across all local layers.
        local_layout_sig: Optional[tuple[Any, ...]] = None
        if local_ok:
            for lid in sorted(self._layers):
                st = self._layers[lid]
                # Confirm Sm90Mxfp4XdecLayerState holds no unexpected per-expert CUDA tensors.
                for fname in _state_attr_names(st):
                    fval = getattr(st, fname, None)
                    if (
                        isinstance(fval, torch.Tensor)
                        and fname not in _PER_EXPERT_TENSOR_FIELDS
                    ):
                        local_ok = 0
                        disable_reason = f"unexpected_tensor_field({fname})"
                        break
                if not local_ok:
                    break
                sig = []
                for fname in _PER_EXPERT_TENSOR_FIELDS:
                    t = getattr(st, fname)
                    if (
                        not isinstance(t, torch.Tensor)
                        or not t.is_cuda
                        or not t.is_contiguous()
                        or t.shape[0] != self.num_local_experts
                    ):
                        local_ok = 0
                        disable_reason = f"bad_tensor({fname},shape={getattr(t, 'shape', None)},E={self.num_local_experts})"
                        break
                    sig.append(
                        (
                            fname,
                            tuple(t.shape[1:]),
                            str(t.dtype),
                            int(t.element_size() * t[0].numel()),
                        )
                    )
                if not local_ok:
                    break
                sig_t = tuple(sig)
                if local_layout_sig is None:
                    local_layout_sig = sig_t
                elif sig_t != local_layout_sig:
                    local_ok = 0
                    disable_reason = f"layer_layout_mismatch(layer={lid})"
                    break

        all_sigs: list[Any] = [None] * self.ep_size
        dist.all_gather_object(
            all_sigs,
            (sorted(self._layers.keys()), local_layout_sig),
            group=self.ep_group.cpu_group,
        )
        if local_ok:
            if any(s != all_sigs[0] for s in all_sigs[1:]):
                local_ok = 0
                disable_reason = "cross_rank_layout_or_layer_mismatch"

        ok_t = torch.tensor([local_ok], dtype=torch.int32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self.ep_group.cpu_group)
        if int(ok_t.item()) != 1:
            if disable_reason:
                logger.warning(
                    "EP chunk loan disabled on rank %d: %s.",
                    self.ep_rank,
                    disable_reason,
                )
            self.enabled = False
            self._finalized = True
            return False

        # Phase 1: export local IPC handles in an isolated try so every rank always
        # enters all_gather_object in lockstep even if one rank fails locally.
        my_exports: Optional[dict[int, dict[str, tuple[bytes, int, int]]]] = None
        try:
            self._cudart = CudaRTLibrary()
            libcuda = ctypes.CDLL("libcuda.so.1")
            cu_get_range = libcuda.cuMemGetAddressRange_v2
            cu_get_range.restype = ctypes.c_int
            cu_get_range.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
            ]
            self._cu_get_range = cu_get_range

            def _export(t: torch.Tensor) -> tuple[bytes, int, int]:
                ptr = t.data_ptr()
                base = ctypes.c_void_p()
                sz = ctypes.c_size_t()
                rc = cu_get_range(
                    ctypes.byref(base), ctypes.byref(sz), ctypes.c_void_p(ptr)
                )
                if rc != 0:
                    raise RuntimeError(f"cuMemGetAddressRange_v2 failed rc={rc}")
                offset = ptr - base.value
                h = self._cudart.cudaIpcGetMemHandle(base)
                stride_b = int(t.element_size() * t[0].numel())
                return (bytes(h.internal), int(offset), stride_b)

            exports_dict: dict[int, dict[str, tuple[bytes, int, int]]] = {}
            for lid in sorted(self._layers):
                st = self._layers[lid]
                exports_dict[lid] = {
                    "w13": _export(st.w13_packed),
                    "gs13": _export(st.gs13),
                    "w2": _export(st.w2_packed),
                    "gs2": _export(st.gs2),
                }
            my_exports = exports_dict
        except Exception as exc:
            logger.warning("EP chunk loan IPC export failed (%s); disabling.", exc)
            my_exports = None

        all_exports: list[Any] = [None] * self.ep_size
        dist.all_gather_object(all_exports, my_exports, group=self.ep_group.cpu_group)
        if any(exp is None for exp in all_exports):
            self.close()
            self.enabled = False
            self._finalized = True
            return False

        # Phase 2: open peer IPC handles and allocate double-buffered loan storage.
        local_init_ok = 0
        try:
            # Deduplicate identical IPC base handles per peer so each caching-allocator
            # block is opened once with LazyEnablePeerAccess.
            opened_by_handle: dict[tuple[int, bytes], int] = {}
            for lid in sorted(self._layers):
                self._peer_ptrs[lid] = {}
                for r in range(self.ep_size):
                    if r == self.ep_rank:
                        continue
                    self._peer_ptrs[lid][r] = {}
                    for key, (h_bytes, off, stride_b) in all_exports[r][lid].items():
                        hk = (r, h_bytes)
                        base_val = opened_by_handle.get(hk)
                        if base_val is None:
                            h = cudaIpcMemHandle_t()
                            ctypes.memmove(h.internal, h_bytes, 128)
                            base_ptr = self._cudart.cudaIpcOpenMemHandle(h)
                            self._opened_bases.append(base_ptr)
                            base_val = int(base_ptr.value)
                            opened_by_handle[hk] = base_val
                        self._peer_ptrs[lid][r][key] = (base_val + off, stride_b)

            # Allocate double-buffered loan weight storage directly from sample_st
            # shapes and dtypes, reusing sample_st's expert_cap and compiled modules.
            from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
                Sm90Mxfp4XdecLayerState,
            )

            sample_st = next(iter(self._layers.values()))
            self._loan_states = []
            for _ in range(2):
                lw13 = torch.empty(
                    (self.max_l, *sample_st.w13_packed.shape[1:]),
                    dtype=sample_st.w13_packed.dtype,
                    device=self.device,
                )
                lgs13 = torch.empty(
                    (self.max_l, *sample_st.gs13.shape[1:]),
                    dtype=sample_st.gs13.dtype,
                    device=self.device,
                )
                lw2 = torch.empty(
                    (self.max_l, *sample_st.w2_packed.shape[1:]),
                    dtype=sample_st.w2_packed.dtype,
                    device=self.device,
                )
                lgs2 = torch.empty(
                    (self.max_l, *sample_st.gs2.shape[1:]),
                    dtype=sample_st.gs2.dtype,
                    device=self.device,
                )
                # Confirm exact byte stride match between source and loan buffers.
                for dst_t, src_t in (
                    (lw13, sample_st.w13_packed),
                    (lgs13, sample_st.gs13),
                    (lw2, sample_st.w2_packed),
                    (lgs2, sample_st.gs2),
                ):
                    if (
                        dst_t.element_size() * dst_t[0].numel()
                        != src_t.element_size() * src_t[0].numel()
                    ):
                        raise RuntimeError("Loan buffer stride mismatch.")
                self._loan_states.append(
                    Sm90Mxfp4XdecLayerState(
                        w13_packed=lw13,
                        gs13=lgs13,
                        w2_packed=lw2,
                        gs2=lgs2,
                        num_local_experts=self.max_l,
                        num_global_experts=self.num_global_experts,
                        hidden_size=self.hidden_size,
                        intermediate_size=self.intermediate_size,
                        expert_cap=sample_st.expert_cap,
                        max_chunk_m=sample_st.max_chunk_m,
                        top_k=self.top_k,
                        decode_mod=sample_st.decode_mod,
                        prefill_mod=sample_st.prefill_mod,
                    )
                )

            self._copy_stream = torch.cuda.Stream(device=self.device)
            self._loan_done_events = [torch.cuda.Event() for _ in range(2)]
            self._copy_done_events = [torch.cuda.Event() for _ in range(2)]
            self._plan_ready_events = [torch.cuda.Event() for _ in range(2)]
            self._plan_consumed_events = [torch.cuda.Event() for _ in range(2)]
            local_init_ok = 1
        except Exception as exc:
            logger.warning("EP chunk loan IPC init failed (%s); disabling.", exc)
            self.close()
            local_init_ok = 0

        ok2 = torch.tensor([local_init_ok], dtype=torch.int32)
        dist.all_reduce(ok2, op=dist.ReduceOp.MIN, group=self.ep_group.cpu_group)
        if int(ok2.item()) != 1:
            self.close()
            self.enabled = False
        else:
            self.enabled = True
        self._finalized = True
        if self.enabled and self.ep_rank == 0:
            logger.info(
                "Enabled one-sided NVLink EP chunk loan (ep=%d, layers=%d, max_L=%d, opened_blocks=%d).",
                self.ep_size,
                len(self._layers),
                self.max_l,
                len(self._opened_bases),
            )
        return self.enabled

    def compute_plan_on_main_stream(
        self, global_phys_ids: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """Compute and broadcast the 64B EP loan plan on the main stream.

        Returns ``(plan_dev, parity)`` and initiates an async D2H copy into
        ``self._plan_pinned[parity]`` guarded by ``self._plan_ready_events[parity]``.
        """
        parity = self._parity
        self._parity ^= 1
        plan_dev = self._plan_dev[parity]
        cur_stream = torch.cuda.current_stream(self.device)

        # Wait until any prior alt-stream remap using this parity slot finished reading plan_dev.
        cur_stream.wait_event(self._plan_consumed_events[parity])

        if self.ep_rank == 0:
            self._hist_buf.zero_()
            n_elems = global_phys_ids.numel()
            if n_elems > 0:
                _hist_global_phys_ids_kernel[(triton.cdiv(n_elems, 1024),)](
                    global_phys_ids,
                    self._hist_buf,
                    n_elems,
                    NUM_EXPERTS=self.num_global_experts,
                    BLOCK=1024,
                    num_warps=4,
                )
            _plan_ep_chunk_loan_kernel[(1,)](
                self._hist_buf,
                plan_dev,
                EP_SIZE=self.ep_size,
                E_LOCAL=self.num_local_experts,
                NUM_EXPERTS=self.num_global_experts,
                MAX_L=self.max_l,
                SLOT_BUDGET=self._slot_budget,
                WAVE_FIXED_MS=_WAVE_FIXED_MS,
                ROUTE_US_PER_K=_ROUTE_US_PER_K,
                LOAN_FIXED_MS=_LOAN_FIXED_MS,
                LOAN_US_PER_K=_LOAN_US_PER_K,
                MIN_SAVE_MS=_MIN_SAVE_MS,
                num_warps=4,
            )

        # Broadcast from group rank 0 using its global rank id.
        dist.broadcast(
            plan_dev,
            src=self.ep_group.ranks[0],
            group=self.ep_group.device_group,
        )
        # Async D2H copy of 64B plan (synced only after main MoE is enqueued).
        self._plan_pinned[parity].copy_(plan_dev, non_blocking=True)
        self._plan_ready_events[parity].record(cur_stream)
        return plan_dev, parity

    def run_moe_with_loan(
        self,
        *,
        layer_id: int,
        xdec_state: Any,
        latent: torch.Tensor,
        global_phys_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        plan_dev: torch.Tensor,
        parity: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Remap routes, enqueue main MoE, overlap NVLink loan copies, and run loan MoE.

        Collective-free: safe to execute on an alternate compute stream.
        """
        from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
            run_sm90_mxfp4_xdec_moe,
        )

        compute_stream = torch.cuda.current_stream(self.device)
        M = global_phys_ids.shape[0]
        local_ids = torch.empty_like(global_phys_ids)
        loan_ids = torch.empty_like(global_phys_ids)

        _remap_ep_loan_kernel[(triton.cdiv(M, 64),)](
            global_phys_ids,
            plan_dev,
            local_ids,
            loan_ids,
            M,
            MY_RANK=self.ep_rank,
            EP_START=self.ep_rank * self.num_local_experts,
            E_LOCAL=self.num_local_experts,
            TOPK=self.top_k,
            MAX_L=self.max_l,
            BLOCK_T=64,
            num_warps=4,
        )
        # Mark plan_dev[parity] as consumed so main stream can safely reuse it on next cycle.
        self._plan_consumed_events[parity].record(compute_stream)

        # Enqueue main local MoE BEFORE syncing the 64B pinned plan on CPU.
        routed = run_sm90_mxfp4_xdec_moe(
            state=xdec_state,
            hidden_states=latent,
            topk_ids=local_ids,
            topk_weights=topk_weights,
            routed_scaling_factor=None,
            out=out,
        )

        # Sync the 64B plan event while main MoE executes on GPU.
        self._plan_ready_events[parity].synchronize()
        plan_host = self._plan_pinned[parity]
        n_loans = int(plan_host[0, 0].item())
        if n_loans <= 0:
            return routed

        my_loans: list[tuple[int, int]] = []
        for s in range(min(n_loans, self.max_l)):
            src_r = int(plan_host[s + 1, 0].item())
            dst_r = int(plan_host[s + 1, 1].item())
            eid = int(plan_host[s + 1, 2].item())
            if dst_r == self.ep_rank:
                my_loans.append((src_r, eid))

        if not my_loans:
            return routed

        # Copy loaned expert slices over NVLink copy engine overlapped with main MoE.
        copy_stream = self._copy_stream
        loan_st = self._loan_states[parity]
        peer_layer = self._peer_ptrs[int(layer_id)]

        copy_stream.wait_event(self._loan_done_events[parity])
        s_ptr = ctypes.c_void_p(copy_stream.cuda_stream)
        for slot, (src_r, eid) in enumerate(my_loans):
            local_e = eid - src_r * self.num_local_experts
            p_map = peer_layer[src_r]
            for dst_t, k in (
                (loan_st.w13_packed, "w13"),
                (loan_st.gs13, "gs13"),
                (loan_st.w2_packed, "w2"),
                (loan_st.gs2, "gs2"),
            ):
                src_base, stride_b = p_map[k]
                self._cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(dst_t.data_ptr() + slot * stride_b),
                    ctypes.c_void_p(src_base + local_e * stride_b),
                    stride_b,
                    s_ptr,
                )

        self._copy_done_events[parity].record(copy_stream)
        compute_stream.wait_event(self._copy_done_events[parity])

        loan_out = run_sm90_mxfp4_xdec_moe(
            state=loan_st,
            hidden_states=latent,
            topk_ids=loan_ids,
            topk_weights=topk_weights,
            routed_scaling_factor=None,
        )
        routed.add_(loan_out)
        self._loan_done_events[parity].record(compute_stream)
        return routed


_LOAN_MANAGERS: dict[tuple[int, int, int, int, int, int, int], EpChunkLoanManager] = {}


def get_ep_chunk_loan_manager(
    *,
    ep_group,
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    num_global_experts: int,
    top_k: int,
    create: bool = True,
) -> Optional[EpChunkLoanManager]:
    max_l = ep_chunk_loan_max_l()
    if max_l <= 0 or ep_group is None or int(ep_group.world_size) < 2:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        id(ep_group),
        dev_idx,
        int(hidden_size),
        int(intermediate_size),
        int(num_local_experts),
        int(num_global_experts),
        int(top_k),
    )
    mgr = _LOAN_MANAGERS.get(key)
    if mgr is None and create:
        mgr = EpChunkLoanManager(
            ep_group=ep_group,
            device=device,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_local_experts,
            num_global_experts=num_global_experts,
            top_k=top_k,
            max_l=max_l,
        )
        _LOAN_MANAGERS[key] = mgr
    return mgr


def finalize_ep_chunk_loan_managers() -> None:
    """Eagerly finalize all registered EP chunk loan managers in rank-consistent order."""
    if ep_chunk_loan_max_l() <= 0 or not _LOAN_MANAGERS:
        return
    ordered = sorted(
        _LOAN_MANAGERS.items(),
        key=lambda kv: (kv[0][2:], tuple(kv[1].ep_group.ranks)),
    )
    for _key, mgr in ordered:
        if not mgr._finalized:
            mgr.ensure_finalized()


def invalidate_ep_chunk_loan_managers(*, sync: bool = True) -> None:
    """Close all IPC peer handles and drop managers (called on weight updates / exit)."""
    for mgr in list(_LOAN_MANAGERS.values()):
        mgr.close(sync=sync)
    _LOAN_MANAGERS.clear()


atexit.register(lambda: invalidate_ep_chunk_loan_managers(sync=False))
