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
"""Sparse MQA attention of Mistral 5's NoPE attention layers.

Each query row attends to the ``index_topk`` cached tokens its DSA indexer
scores highest; with at most ``index_topk`` causal keys every key is kept, so
short contexts are exact. Per forward and layer:

1. Store the tokens' ``[K | V]`` rows (BF16, or 528-byte ``fp8_ds_mla``) and
   FP8 index keys; the current tokens are causal keys of their own rows.
2. Score each row's causal keys with DeepGEMM's ``fp8_paged_mqa_logits``.
3. ``flashinfer.top_k_page_table_transform``: top-k positions mapped through
   ``req_to_token`` to KV slots (-1 padded).
4. Attend to those slots with FlashMLA's SM100 sparse-MQA kernels, or their
   Triton port where the installed FlashMLA lacks them.

The Mistral 5 launch defaults pin ``--attention-backend sparse_mqa``.

Metadata comes from the forward batch at forward time and is free of host
syncs, so one program serves eager, CUDA-graph, target-verify and draft
forwards alike.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Callable

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.mem_cache.sparse_mqa_kv_pool import (
    INDEX_PAGE,
    SPARSE_MQA_HEAD_DIM,
    SparseMqaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_memory, get_platform

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def _should_use_verify_union(tp_q_head_num: int, bs: int) -> bool:
    """Whether union verify beats non-union attention for ``(tp_q_head_num, bs)``.

    At ``B=1`` building ``inv_page`` + bitplane costs more than non-union
    attention; for ``H in {8, 16}`` the portable CUDA union verify kernel wins
    from ``B >= 4`` upward, while wider Triton head counts require ``B >= 32``.
    """
    if tp_q_head_num in (8, 16):
        return bs >= 4
    return tp_q_head_num % 16 == 0 and bs >= 32


def _zigzag_row_ranges(
    num_rows: int, tp_rank: int, tp_size: int
) -> tuple[int, int, int, int, int]:
    """Return ``(half, a0, a1, b0, b1)`` for dual-chunk zig-zag TP row sharding."""
    n_chunks = 2 * tp_size
    half = (num_rows + n_chunks - 1) // n_chunks
    a0 = tp_rank * half
    a1 = min(num_rows, a0 + half)
    b0 = (n_chunks - 1 - tp_rank) * half
    b1 = min(num_rows, b0 + half)
    return half, a0, a1, b0, b1


def _zigzag_reassemble_rows(
    gathered: torch.Tensor, num_rows: int, tp_size: int
) -> torch.Tensor:
    """Reassemble ``[tp_size * 2 * half, k]`` zig-zag gathered rows into ``[num_rows, k]``."""
    n_chunks = 2 * tp_size
    k = gathered.shape[-1]
    half = gathered.shape[0] // n_chunks
    view = gathered.view(tp_size, 2, half, k)
    out = torch.empty((n_chunks, half, k), dtype=gathered.dtype, device=gathered.device)
    out[:tp_size] = view[:, 0]
    out[tp_size:] = view[:, 1].flip(0)
    return out.view(n_chunks * half, k)[:num_rows]


class SparseMqaRows(msgspec.Struct, frozen=True):
    """One query row per token: its request (row of the batch's page tables)
    and its number of causal keys."""

    requests: torch.Tensor  # int32 [rows]
    context_lens: torch.Tensor  # int32 [rows]


class SparseMqaForwardMetadata(msgspec.Struct, frozen=True):
    """Per-forward layer-independent Sparse-MQA metadata hoisted across layers."""

    rows: SparseMqaRows
    req_pool_i32: torch.Tensor  # int32 [bs]
    page_table: torch.Tensor  # int32 [bs, num_pages]
    score_width: int
    topk_lens: torch.Tensor | None = None  # int32 [rows]
    causal_slots: torch.Tensor | None = None
    mqa_schedules: tuple[torch.Tensor, ...] | None = None
    chunk_block_tables: tuple[torch.Tensor, ...] | None = None
    chunk_pair_block_tables: tuple[torch.Tensor, ...] | None = None
    chunk_row_to_batch: tuple[torch.Tensor, ...] | None = None
    topk_v2_plans: tuple[torch.Tensor, ...] | None = None
    mqa_group_n: int = 1
    tp_row_slice: tuple[int, int] | None = None
    ws_kv_slots: torch.Tensor | None = None  # int32 [total_kv]
    ws_ks: torch.Tensor | None = None  # int32 [rows]
    ws_ke: torch.Tensor | None = None  # int32 [rows]
    ws_causal_slots: torch.Tensor | None = None  # int32 [rows, index_topk]
    ws_union_plan: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None
    ) = None
    ws_union_fallback: tuple[tuple[int, int], ...] = ()
    verify_union_seq_lens: torch.Tensor | None = None  # int32 [bs]


def _fast_topk_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.get()
        and not batch_invariant_or_deterministic()
    )


def _prefill_contiguous_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.get()
        and not batch_invariant_or_deterministic()
    )


def _eager_extend_seq_lens_cpu(forward_batch: ForwardBatch) -> list[int] | None:
    """Return per-request total causal lengths on CPU for non-speculative EXTEND."""
    if not forward_batch.forward_mode.is_extend_without_speculative():
        return None
    seq_lens_cpu = forward_batch.seq_lens_cpu
    if seq_lens_cpu is not None and seq_lens_cpu.numel() == forward_batch.batch_size:
        return [int(x) for x in seq_lens_cpu.tolist()]
    extend_lens = forward_batch.extend_seq_lens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    if (
        extend_lens is not None
        and prefix_lens is not None
        and len(extend_lens) == len(prefix_lens) == forward_batch.batch_size
        and len(extend_lens) > 0
    ):
        return [int(p) + int(s) for p, s in zip(prefix_lens, extend_lens)]
    return None


def _eager_extend_max_ctx(forward_batch: ForwardBatch) -> int | None:
    """Return a true upper bound on causal context length for non-speculative
    EXTEND batches from CPU lengths, or None when no safe upper bound exists."""
    if not forward_batch.forward_mode.is_extend_without_speculative():
        return None
    seq_lens_cpu = forward_batch.seq_lens_cpu
    if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
        return int(seq_lens_cpu.max().item())
    extend_lens = forward_batch.extend_seq_lens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    if (
        extend_lens is not None
        and prefix_lens is not None
        and len(extend_lens) > 0
        and len(extend_lens) == len(prefix_lens) == forward_batch.batch_size
    ):
        return max(int(p) + int(s) for p, s in zip(prefix_lens, extend_lens))
    return None


def _select_kernels() -> str:
    """``flashmla`` or ``triton``: the kernels the sparse MQA backend attends with."""
    from sglang.kernels.ops.attention.flash_mla_interface import has_sparse_mqa

    if has_sparse_mqa():
        return "flashmla"
    _warn_triton_fallback()
    return "triton"


@functools.cache
def _warn_triton_fallback() -> None:
    logger.warning(
        "The installed FlashMLA has no SM100 sparse-MQA kernels; Mistral 5 "
        "attention falls back to Triton."
    )


def create_sparse_mqa_backend(runner: ModelRunner):
    _check_supported_deployment()
    return SparseMqaAttnBackend(runner)


def _check_supported_deployment() -> None:
    # Neither PD transfer nor HiCache offload carries the index-key cache.
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError(
            "Sparse MQA attention does not support PD disaggregation yet."
        )
    if get_memory().enable_hierarchical_cache:
        raise NotImplementedError(
            "Sparse MQA attention does not support --enable-hierarchical-cache."
        )


class SparseMqaAttnBackend(AttentionBackend):
    """Indexer-selected top-k sparse MQA over one ``[K | V]`` KV head."""

    needs_cpu_seq_lens = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        model_config = model_runner.model_config
        text_config = model_config.hf_text_config
        pool = model_runner.token_to_kv_pool
        if not isinstance(pool, SparseMqaTokenToKVPool):
            raise TypeError(
                f"Sparse MQA needs a SparseMqaTokenToKVPool, got {type(pool).__name__}"
            )
        if model_config.head_dim != SPARSE_MQA_HEAD_DIM:
            raise ValueError(
                f"Sparse MQA needs head_dim {SPARSE_MQA_HEAD_DIM}, "
                f"got {model_config.head_dim}."
            )
        self.token_to_kv_pool = pool
        self.data_type = model_runner.kv_cache_dtype
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.index_topk = text_config.index_topk
        # FlashMLA's sparse kernels tile top-k slots by 128.
        if self.index_topk % 128 != 0:
            raise ValueError(
                f"Sparse MQA index_topk must be a multiple of 128, got {self.index_topk}"
            )
        # Score columns covered by the 64-key page table of a req_to_token row.
        self.score_width = -(-self.req_to_token.shape[1] // INDEX_PAGE) * INDEX_PAGE
        from sglang.srt.layers.attention.dsa.utils import resolve_num_sms

        # SM100 DeepGEMM paged MQA logits take at most one row per SM.
        self.num_sms = resolve_num_sms()
        self.kernels = _select_kernels()
        self._attend = _attention_kernel(kernels=self.kernels, fp8=pool.is_fp8)
        self._use_fast_topk = _fast_topk_enabled()
        self._use_prefill_contiguous = (
            self._use_fast_topk
            and self.kernels == "triton"
            and pool.is_fp8
            and _prefill_contiguous_enabled()
        )
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

        pool_total_slots = int(pool.size) + int(pool.page_size)
        self._tp_q_head_num = model_config.get_num_attention_heads(
            get_attn_tp_group().world_size
        )
        self._use_verify_union = (
            self._use_fast_topk
            and self.kernels == "triton"
            and pool.is_fp8
            and pool.page_size == INDEX_PAGE
            and 0 < self.index_topk <= 2048
            and pool_total_slots < (1 << 27)
            and envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.get()
            and not batch_invariant_or_deterministic()
        )
        self._inv_page: torch.Tensor | None = None
        if self._use_verify_union:
            num_phys_pages = -(-pool_total_slots // INDEX_PAGE) + 2
            self._inv_page = torch.full(
                (num_phys_pages,),
                -1,
                dtype=torch.int32,
                device=self.req_to_token.device,
            )
        self._topk_ag_state = None
        self._topk_ag_max_rows = 1024
        attn_tp_group = get_attn_tp_group()
        if (
            self._use_fast_topk
            and attn_tp_group.world_size > 1
            and self.req_to_token.is_cuda
            and self.index_topk % 4 == 0
        ):
            self._topk_ag_state = self._init_topk_multimem_ag(attn_tp_group)
        self.forward_metadata: SparseMqaForwardMetadata | None = None
        self._eager_max_ctx: int | None = None
        self._eager_seq_lens_cpu: list[int] | None = None

    def _init_topk_multimem_ag(self, tp_group):
        """Pre-rendezvous an NVSwitch multimem buffer for tiny int32 top-k slot gathers."""
        import torch.distributed as dist

        if (
            not envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.get()
            or batch_invariant_or_deterministic()
            or getattr(tp_group, "cpu_group", None) is None
        ):
            return None

        local_ok = 0
        try:
            from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
                in_one_nvlink_domain,
            )

            if in_one_nvlink_domain(tp_group.cpu_group, self.req_to_token.device):
                local_ok = 1
        except Exception as e:
            logger.warning(
                "Sparse-MQA top-k multimem AG: NVLink domain check failed (%s); falling back to NCCL",
                e,
            )
            local_ok = 0

        flag = torch.tensor([local_ok], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
        if int(flag.item()) != 1:
            return None

        state = None
        ok = 1
        try:
            from sglang.srt.distributed.device_communicators import triton_symm_mem_ag

            state = triton_symm_mem_ag.create_state(
                tp_group.device_group,
                tp_group.rank_in_group,
                max_tokens=self._topk_ag_max_rows,
                hidden_size=self.index_topk,
                device=self.req_to_token.device,
                dtype=torch.int32,
            )
            if state.symm_mem_hdl.multicast_ptr == 0:
                ok = 0
        except Exception as e:
            logger.warning(
                "Sparse-MQA top-k multimem AG: symmetric memory init failed (%s); falling back to NCCL",
                e,
            )
            state = None
            ok = 0

        flag = torch.tensor([ok], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
        if int(flag.item()) != 1:
            return None
        logger.info(
            "Sparse-MQA top-k slot gather: NVSwitch multimem dim-0 AG enabled (world=%d, max_rows=%d, topk=%d)",
            tp_group.world_size,
            self._topk_ag_max_rows,
            self.index_topk,
        )
        return state

    # ------------------------------------------------------------------
    # Metadata: hoisted once per forward when fast top-k is active.
    # ------------------------------------------------------------------
    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        self.forward_metadata = None
        self._eager_max_ctx = None
        self._eager_seq_lens_cpu = None
        if not self._use_fast_topk or in_capture:
            return
        seq_lens_list = _eager_extend_seq_lens_cpu(forward_batch)
        self._eager_seq_lens_cpu = seq_lens_list
        self._eager_max_ctx = (
            max(seq_lens_list)
            if seq_lens_list
            else _eager_extend_max_ctx(forward_batch)
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        self.forward_metadata = None
        if not self._use_fast_topk:
            return
        positions = forward_batch.positions
        if positions is None or not positions.is_cuda:
            return
        num_rows = positions.shape[0]
        if num_rows == 0:
            return
        rows = query_rows(forward_batch, num_rows)
        req_pool_i32 = forward_batch.req_pool_indices.to(torch.int32)
        page_table = (
            self.req_to_token[:, ::INDEX_PAGE][forward_batch.req_pool_indices]
            // INDEX_PAGE
        )
        topk_lens = rows.context_lens.clamp(max=self.index_topk)
        capturing = torch.cuda.is_current_stream_capturing()
        max_ctx = None if capturing else self._eager_max_ctx
        seq_lens_cpu = None if capturing else self._eager_seq_lens_cpu
        if (
            self._use_prefill_contiguous
            and seq_lens_cpu is not None
            and len(seq_lens_cpu) == forward_batch.batch_size
            and num_rows >= 32
        ):
            total_kv = sum(seq_lens_cpu)
            if 0 < total_kv <= 262_144:
                from sglang.kernels.ops.attention.dsa.sparse_mqa_prefill_gather import (
                    build_ws_causal_slots_triton,
                    gather_req_kv_slots_triton,
                )
                from sglang.srt.utils.device import async_h2d

                ws_starts_list = []
                acc = 0
                for sl in seq_lens_cpu:
                    ws_starts_list.append(acc)
                    acc += sl
                ws_starts_t = async_h2d(
                    ws_starts_list, dtype=torch.int32, device=positions.device
                )
                seq_lens_t = async_h2d(
                    seq_lens_cpu, dtype=torch.int32, device=positions.device
                )
                ws_kv_slots = gather_req_kv_slots_triton(
                    self.req_to_token,
                    req_pool_i32,
                    ws_starts_t,
                    seq_lens_t,
                    total_kv,
                    max(seq_lens_cpu),
                )
                from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
                    build_sparse_mqa_union_groups,
                )

                extend_lens_cpu = forward_batch.extend_seq_lens_cpu
                union_plan = None
                union_fallback: tuple[tuple[int, int], ...] = ()
                if (
                    extend_lens_cpu is not None
                    and len(extend_lens_cpu) == len(seq_lens_cpu)
                    and sum(extend_lens_cpu) == num_rows
                ):
                    union_plan, fb_list = build_sparse_mqa_union_groups(
                        [int(x) for x in extend_lens_cpu],
                        seq_lens_cpu,
                        positions.device,
                    )
                    union_fallback = tuple(fb_list)
                if max_ctx is not None and max_ctx <= self.index_topk:
                    ws_causal = build_ws_causal_slots_triton(
                        ws_starts_t, rows.requests, rows.context_lens, self.index_topk
                    )
                    self.forward_metadata = SparseMqaForwardMetadata(
                        rows=rows,
                        req_pool_i32=req_pool_i32,
                        page_table=page_table,
                        score_width=self.score_width,
                        topk_lens=topk_lens,
                        causal_slots=ws_causal,
                        ws_kv_slots=ws_kv_slots,
                        ws_causal_slots=ws_causal,
                        ws_union_plan=union_plan,
                        ws_union_fallback=union_fallback,
                    )
                    return
                ws_ks = ws_starts_t.index_select(0, rows.requests.to(torch.int64))
                ws_ke = ws_ks + rows.context_lens
                self.forward_metadata = SparseMqaForwardMetadata(
                    rows=rows,
                    req_pool_i32=req_pool_i32,
                    page_table=page_table,
                    score_width=self.score_width,
                    topk_lens=topk_lens,
                    ws_kv_slots=ws_kv_slots,
                    ws_ks=ws_ks,
                    ws_ke=ws_ke,
                    ws_union_plan=union_plan,
                    ws_union_fallback=union_fallback,
                )
                return
        if max_ctx is not None and max_ctx <= self.index_topk:
            from sglang.kernels.ops.attention.dsa.sparse_mqa_causal_slots import (
                sparse_mqa_causal_slots_triton,
            )

            causal_slots = sparse_mqa_causal_slots_triton(
                self.req_to_token,
                req_pool_i32,
                rows.requests,
                rows.context_lens,
                self.index_topk,
            )
            self.forward_metadata = SparseMqaForwardMetadata(
                rows=rows,
                req_pool_i32=req_pool_i32,
                page_table=page_table,
                score_width=self.score_width,
                topk_lens=topk_lens,
                causal_slots=causal_slots,
            )
            return
        score_width = self.score_width
        if max_ctx is not None:
            cropped = max(INDEX_PAGE, -(-max_ctx // INDEX_PAGE) * INDEX_PAGE)
            score_width = min(score_width, cropped)
        from sglang.srt.distributed.parallel_state import get_attn_tp_group
        from sglang.srt.layers.attention.dsa.utils import (
            _use_torch_mqa_logits,
            resolve_paged_mqa_logits_metadata_fn,
        )

        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        metadata_fn = resolve_paged_mqa_logits_metadata_fn()
        schedules = []
        chunk_block_tables = []
        chunk_pair_block_tables = []
        chunk_row_to_batch = []
        topk_v2_plans = []
        use_v2_paged = (
            self.token_to_kv_pool.page_size == INDEX_PAGE
            and 0 < self.index_topk <= 2048
            and score_width % 4 == 0
        )
        draft_n = (
            int(forward_batch.spec_info.draft_token_num)
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.spec_info is not None
            and getattr(forward_batch.spec_info, "draft_token_num", 0) > 1
            else 1
        )
        can_pair = (
            (not _use_torch_mqa_logits()) and (draft_n >= 2) and (draft_n % 2 == 0)
        )
        tp_group = get_attn_tp_group()
        tp_size = tp_group.world_size
        tp_row_slice: tuple[int, int] | None = None
        if tp_size > 1 and num_rows >= tp_size * 4 and num_rows % tp_size == 0:
            local_rows = num_rows // tp_size
            r0 = tp_group.rank_in_group * local_rows
            r1 = r0 + local_rows
            tp_row_slice = (r0, r1)
        else:
            r0, r1 = 0, num_rows
        active_rows = r1 - r0
        # Target-verify lays out each request's `draft_n` rows contiguously; when
        # `draft_n`, `r0`, and `active_rows` are all even, every (2p, 2p+1) pair
        # shares one request page_table row so DeepGEMM next_n=2 halves KV reads.
        mqa_group_n = (
            2 if (can_pair and (r0 % 2 == 0) and (active_rows % 2 == 0)) else 1
        )
        chunk_step = self.num_sms * mqa_group_n
        requests_i64 = rows.requests.to(torch.int64)
        for start in range(r0, r1, chunk_step):
            end = min(r1, start + chunk_step)
            chunk_req = requests_i64[start:end]
            chunk_lens = rows.context_lens[start:end]
            if mqa_group_n == 2:
                schedules.append(
                    metadata_fn(
                        chunk_lens.view(-1, 2),
                        INDEX_PAGE,
                        self.num_sms,
                    )
                )
                chunk_pair_block_tables.append(
                    page_table.index_select(0, chunk_req[0::2])
                )
            else:
                schedules.append(
                    metadata_fn(
                        chunk_lens.view(-1, 1),
                        INDEX_PAGE,
                        self.num_sms,
                    )
                )
            chunk_block_tables.append(page_table.index_select(0, chunk_req))
            chunk_row_to_batch.append(req_pool_i32.index_select(0, chunk_req))
            if use_v2_paged:
                topk_v2_plans.append(plan_topk_v2(chunk_lens.clamp(min=0)))
        verify_union_seq_lens = None
        if (
            self._use_verify_union
            and self._inv_page is not None
            and forward_batch.forward_mode.is_target_verify()
            and draft_n == 4
            and num_rows == page_table.shape[0] * 4
            and forward_batch.out_cache_loc is not None
            and forward_batch.out_cache_loc.shape[0] >= num_rows
        ):
            from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
                build_sparse_mqa_inv_page,
            )

            bs_u = page_table.shape[0]
            if _should_use_verify_union(self._tp_q_head_num, bs_u):
                # Padded CUDA-graph rows have out_cache_loc == 0; zeroing their
                # seq_lens keeps build_inv_page from touching inv_page and yields
                # U=0 (output 0, lse +inf) in the union attention kernel.
                valid_req = (
                    forward_batch.out_cache_loc[:num_rows].view(bs_u, 4)[:, 0] > 0
                )
                verify_union_seq_lens = torch.where(
                    valid_req,
                    rows.context_lens.view(bs_u, 4).amax(dim=1),
                    0,
                ).to(torch.int32)
                build_sparse_mqa_inv_page(
                    page_table, verify_union_seq_lens, self._inv_page
                )
        self.forward_metadata = SparseMqaForwardMetadata(
            rows=rows,
            req_pool_i32=req_pool_i32,
            page_table=page_table,
            score_width=score_width,
            topk_lens=topk_lens,
            mqa_schedules=tuple(schedules),
            chunk_block_tables=tuple(chunk_block_tables),
            chunk_pair_block_tables=(
                tuple(chunk_pair_block_tables) if mqa_group_n == 2 else None
            ),
            chunk_row_to_batch=tuple(chunk_row_to_batch),
            topk_v2_plans=tuple(topk_v2_plans) if use_v2_paged else None,
            mqa_group_n=mqa_group_n,
            tp_row_slice=tp_row_slice,
            verify_union_seq_lens=verify_union_seq_lens,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self.init_forward_metadata_out_graph(forward_batch, in_capture=False)
        self.init_forward_metadata_in_graph(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self.forward_metadata = None
        self._eager_max_ctx = None

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def glue_draft_metadata(self) -> str:
        return ""

    def update_verify_buffers_to_fill_after_draft(self, spec_info, cuda_graph_bs):
        pass

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        mqa_index_q: torch.Tensor,
        mqa_index_k: torch.Tensor,
        mqa_index_weights: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            index_q=mqa_index_q,
            index_k=mqa_index_k,
            index_weights=mqa_index_weights,
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        mqa_index_q: torch.Tensor,
        mqa_index_k: torch.Tensor,
        mqa_index_weights: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            index_q=mqa_index_q,
            index_k=mqa_index_k,
            index_weights=mqa_index_weights,
        )

    def _forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool,
        *,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_rows = q.shape[0]
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, index_k)
        if num_rows == 0:
            return q.new_empty(0, layer.tp_q_head_num * SPARSE_MQA_HEAD_DIM)
        meta = self.forward_metadata
        if meta is not None and meta.rows.requests.shape[0] == num_rows:
            rows = meta.rows
        else:
            meta = None
            rows = query_rows(forward_batch, num_rows)
        if meta is not None and meta.ws_kv_slots is not None:
            from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
                can_use_sparse_mqa_union_prefill,
                triton_sparse_mqa_fp8_gather_bf16,
                triton_sparse_mqa_fwd,
                triton_sparse_mqa_union_bf16_fwd,
            )

            if meta.ws_causal_slots is not None:
                ws_slots = meta.ws_causal_slots
            else:
                ws_slots = self._topk_slots_contiguous(
                    layer,
                    rows,
                    index_q=index_q,
                    index_weights=index_weights,
                    metadata=meta,
                )
            kv_bf16 = triton_sparse_mqa_fp8_gather_bf16(
                self.token_to_kv_pool.get_kv_rows(layer.layer_id),
                meta.ws_kv_slots,
            )
            q = q.reshape(
                num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM
            ).contiguous()
            out = q.new_empty(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)
            topk_lens = (
                meta.topk_lens
                if meta.topk_lens is not None
                else rows.context_lens.clamp(max=self.index_topk)
            )
            if meta.ws_union_plan is not None and can_use_sparse_mqa_union_prefill(
                q, kv_bf16, ws_slots, allow_large_total_kv=True
            ):
                triton_sparse_mqa_union_bf16_fwd(
                    q,
                    kv_bf16,
                    ws_slots,
                    layer.scaling,
                    topk_lens,
                    out,
                    group_plan=meta.ws_union_plan,
                )
                for fb_s, fb_e in meta.ws_union_fallback:
                    triton_sparse_mqa_fwd(
                        q[fb_s:fb_e],
                        kv_bf16,
                        ws_slots[fb_s:fb_e].unsqueeze(1),
                        layer.scaling,
                        None,
                        topk_lens[fb_s:fb_e],
                        out[fb_s:fb_e],
                    )
            elif (
                meta.ws_union_plan is None
                and not meta.ws_union_fallback
                and can_use_sparse_mqa_union_prefill(q, kv_bf16, ws_slots)
            ):
                triton_sparse_mqa_union_bf16_fwd(
                    q,
                    kv_bf16,
                    ws_slots,
                    layer.scaling,
                    topk_lens,
                    out,
                )
            else:
                triton_sparse_mqa_fwd(
                    q,
                    kv_bf16,
                    ws_slots.unsqueeze(1),
                    layer.scaling,
                    None,
                    topk_lens,
                    out,
                )
            return out.view(num_rows, -1)
        slots = self._topk_slots(
            layer,
            forward_batch,
            rows,
            index_q=index_q,
            index_weights=index_weights,
            metadata=meta,
        )
        q = q.reshape(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)
        out = q.new_empty(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)
        topk_lens = (
            meta.topk_lens
            if meta is not None and meta.topk_lens is not None
            else rows.context_lens.clamp(max=self.index_topk)
        )
        if (
            meta is not None
            and meta.verify_union_seq_lens is not None
            and meta.causal_slots is None
            and self._inv_page is not None
            and num_rows == meta.page_table.shape[0] * 4
            and _should_use_verify_union(layer.tp_q_head_num, meta.page_table.shape[0])
        ):
            from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
                triton_sparse_mqa_fp8_union_verify_fwd,
            )

            triton_sparse_mqa_fp8_union_verify_fwd(
                q.contiguous(),
                self.token_to_kv_pool.get_kv_rows(layer.layer_id),
                slots,
                self._inv_page,
                meta.page_table,
                meta.verify_union_seq_lens,
                layer.scaling,
                topk_lens,
                out,
            )
            return out.view(num_rows, -1)
        self._attend(
            q.contiguous(),
            self.token_to_kv_pool.get_kv_rows(layer.layer_id),
            slots.unsqueeze(1),
            layer.scaling,
            None,
            topk_lens,
            out,
        )
        return out.view(num_rows, -1)

    def _store(self, layer, forward_batch, k, v, index_k) -> None:
        loc = forward_batch.out_cache_loc
        self.token_to_kv_pool.set_kv_rows(layer.layer_id, loc, k, v)
        self.token_to_kv_pool.set_index_k_buffer(layer.layer_id, loc, index_k)

    def _topk_slots_contiguous(
        self,
        layer: RadixAttention,
        rows: SparseMqaRows,
        *,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
        metadata: SparseMqaForwardMetadata,
    ) -> torch.Tensor:
        """Contiguous prefill FP8 MQA logits + ragged top-k in workspace coordinates.

        When ``attn_tp_size > 1`` and ``num_rows >= 256``, shards the query rows
        across the attention TP group so each rank scores only ``1/TP`` of the
        replicated indexer queries, then all-gathers the int32 top-k indices.
        """
        import deep_gemm
        from sgl_kernel import fast_topk_transform_ragged_fused

        from sglang.kernels.ops.attention.dsa.sparse_mqa_prefill_gather import (
            gather_paged_index_k_fp8_triton,
        )
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

        assert metadata.ws_kv_slots is not None
        assert metadata.ws_ks is not None
        assert metadata.ws_ke is not None
        num_rows = rows.requests.shape[0]
        total_kv = metadata.ws_kv_slots.shape[0]
        index_keys = self.token_to_kv_pool.get_index_k_buffer(layer.layer_id)
        k_fp8, k_scale = gather_paged_index_k_fp8_triton(
            index_keys, metadata.ws_kv_slots
        )

        def _score_and_topk(
            q_slice: torch.Tensor,
            w_slice: torch.Tensor,
            ks_slice: torch.Tensor,
            ke_slice: torch.Tensor,
            lens_slice: torch.Tensor,
        ) -> torch.Tensor:
            n_r = q_slice.shape[0]
            if n_r == 0:
                return torch.empty(
                    (0, self.index_topk), dtype=torch.int32, device=q_slice.device
                )
            from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

            det_mode = batch_invariant_or_deterministic()
            # Keep each logits tensor <= 512 MB (128M fp32 elements).
            q_chunk = max(128, min(n_r, 128_000_000 // max(total_kv, 1)))
            if n_r <= q_chunk:
                ks_c = ks_slice.contiguous()
                lens_c = lens_slice.contiguous()
                logits = deep_gemm.fp8_mqa_logits(
                    q_slice.contiguous(),
                    (k_fp8, k_scale),
                    w_slice.contiguous(),
                    ks_c,
                    ke_slice.contiguous(),
                    clean_logits=False,
                )
                if (
                    self.index_topk <= 2048
                    and logits.dtype == torch.float32
                    and logits.stride(1) == 1
                    and logits.stride(0) % 4 == 0
                ):
                    out_v2 = logits.new_empty((n_r, self.index_topk), dtype=torch.int32)
                    topk_transform_ragged_v2(
                        logits,
                        lens_c.clamp(min=0),
                        out_offsets=ks_c,
                        out_indices=out_v2,
                        row_starts=ks_c,
                        deterministic=det_mode,
                    )
                    return out_v2
                return fast_topk_transform_ragged_fused(
                    score=logits,
                    lengths=lens_c,
                    topk_indices_offset=ks_c,
                    topk=self.index_topk,
                    row_starts=ks_c,
                )
            out_slots = torch.empty(
                (n_r, self.index_topk), dtype=torch.int32, device=q_slice.device
            )
            for start in range(0, n_r, q_chunk):
                end = min(n_r, start + q_chunk)
                ks_c = ks_slice[start:end].contiguous()
                ke_c = ke_slice[start:end].contiguous()
                lens_c = lens_slice[start:end].contiguous()
                logits = deep_gemm.fp8_mqa_logits(
                    q_slice[start:end].contiguous(),
                    (k_fp8, k_scale),
                    w_slice[start:end].contiguous(),
                    ks_c,
                    ke_c,
                    clean_logits=False,
                )
                if (
                    self.index_topk <= 2048
                    and logits.dtype == torch.float32
                    and logits.stride(1) == 1
                    and logits.stride(0) % 4 == 0
                ):
                    topk_transform_ragged_v2(
                        logits,
                        lens_c.clamp(min=0),
                        out_offsets=ks_c,
                        out_indices=out_slots[start:end],
                        row_starts=ks_c,
                        deterministic=det_mode,
                    )
                else:
                    out_slots[start:end] = fast_topk_transform_ragged_fused(
                        score=logits,
                        lengths=lens_c,
                        topk_indices_offset=ks_c,
                        topk=self.index_topk,
                        row_starts=ks_c,
                    )
                del logits
            return out_slots

        tp_group = get_attn_tp_group()
        tp_size = tp_group.world_size
        # Sharding indexer scoring across TP saves ~3/4 of fp8_mqa_logits + topk
        # compute at the cost of AllGathering [num_rows, index_topk] int32.
        # Use dual-chunk zig-zag sharding (2*TP blocks, rank r takes {r, 2*TP-1-r})
        # so every rank scores equal causal prefix lengths, eliminating ~62 ms of
        # cross-rank causal skew on 72K Turn-1 prefills.
        if tp_size > 1 and num_rows >= tp_size * 64 and total_kv >= 24576:
            tp_rank = tp_group.rank_in_group
            half, a0, a1, b0, b1 = _zigzag_row_ranges(num_rows, tp_rank, tp_size)
            local_slots = torch.full(
                (2, half, self.index_topk),
                -1,
                dtype=torch.int32,
                device=index_q.device,
            )
            for idx, (s0, s1) in enumerate(((a0, a1), (b0, b1))):
                if s0 < s1:
                    local_slots[idx, : s1 - s0] = _score_and_topk(
                        index_q[s0:s1],
                        index_weights[s0:s1],
                        metadata.ws_ks[s0:s1],
                        metadata.ws_ke[s0:s1],
                        rows.context_lens[s0:s1],
                    )
            gathered = tp_group.all_gather(
                local_slots.view(2 * half, self.index_topk), dim=0
            )
            return _zigzag_reassemble_rows(gathered, num_rows, tp_size)

        return _score_and_topk(
            index_q,
            index_weights,
            metadata.ws_ks,
            metadata.ws_ke,
            rows.context_lens,
        )

    def _topk_slots(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        rows: SparseMqaRows,
        *,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
        metadata: SparseMqaForwardMetadata | None = None,
    ) -> torch.Tensor:
        """int32 [rows, index_topk] KV slots of each row's top-k keys, -1 padded."""
        from flashinfer import top_k_page_table_transform

        if metadata is not None and metadata.causal_slots is not None:
            return metadata.causal_slots
        num_rows = rows.requests.shape[0]
        if num_rows == 0:
            return torch.empty(
                (0, self.index_topk), dtype=torch.int32, device=index_q.device
            )
        index_keys = self.token_to_kv_pool.get_index_k_buffer(layer.layer_id)
        if metadata is not None:
            page_table = metadata.page_table
            req_pool_i32 = metadata.req_pool_i32
            score_width = metadata.score_width
            mqa_schedules = metadata.mqa_schedules
            chunk_block_tables = metadata.chunk_block_tables
            chunk_pair_block_tables = metadata.chunk_pair_block_tables
            chunk_row_to_batch = metadata.chunk_row_to_batch
            topk_v2_plans = metadata.topk_v2_plans
            mqa_group_n = metadata.mqa_group_n
            tp_row_slice = metadata.tp_row_slice
        else:
            # Only the page column is gathered; top-k maps positions through the
            # pool's req_to_token rows in place.
            page_table = (
                self.req_to_token[:, ::INDEX_PAGE][forward_batch.req_pool_indices]
                // INDEX_PAGE
            )
            req_pool_i32 = forward_batch.req_pool_indices.to(torch.int32)
            score_width = self.score_width
            mqa_schedules = None
            chunk_block_tables = None
            chunk_pair_block_tables = None
            chunk_row_to_batch = None
            topk_v2_plans = None
            mqa_group_n = 1
            tp_row_slice = None

        if tp_row_slice is not None:
            r0, r1 = tp_row_slice
            q_act = index_q[r0:r1]
            w_act = index_weights[r0:r1]
            reqs_act = rows.requests[r0:r1]
            lens_act = rows.context_lens[r0:r1]
        else:
            q_act = index_q
            w_act = index_weights
            reqs_act = rows.requests
            lens_act = rows.context_lens
        active_rows = q_act.shape[0]
        chunk_step = self.num_sms * mqa_group_n

        def _maybe_all_gather(local_slots: torch.Tensor) -> torch.Tensor:
            if tp_row_slice is None:
                return local_slots
            local_c = local_slots.contiguous()
            st = self._topk_ag_state
            if (
                st is not None
                and envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.get()
                and not batch_invariant_or_deterministic()
                and local_c.dtype == torch.int32
                and local_c.ndim == 2
                and local_c.shape[1] == self.index_topk
                and local_c.shape[0] * st.world_size <= self._topk_ag_max_rows
            ):
                from sglang.srt.distributed.device_communicators import (
                    triton_symm_mem_ag,
                )

                # Never branch collectives on per-rank pointer alignment (deadlock risk);
                # clone into a 512B-aligned CUDA allocation if a slice is unaligned.
                if local_c.data_ptr() % 16 != 0:
                    local_c = local_c.clone()
                return triton_symm_mem_ag.all_gather_dim0(
                    st, local_c, skip_entry_sync=False, safe=True
                )
            from sglang.srt.distributed.parallel_state import get_attn_tp_group

            return get_attn_tp_group().all_gather(local_c, dim=0)

        if active_rows <= chunk_step:
            block_table = (
                chunk_block_tables[0]
                if chunk_block_tables is not None
                else page_table[reqs_act]
            )
            score_bt = (
                chunk_pair_block_tables[0]
                if mqa_group_n == 2 and chunk_pair_block_tables is not None
                else (
                    block_table[0::2].contiguous() if mqa_group_n == 2 else block_table
                )
            )
            row_to_batch = (
                chunk_row_to_batch[0]
                if chunk_row_to_batch is not None
                else req_pool_i32[reqs_act]
            )
            schedule = mqa_schedules[0] if mqa_schedules is not None else None
            scores = fp8_mqa_scores(
                q_act,
                w_act,
                index_keys,
                block_table=score_bt,
                context_lens=lens_act,
                score_width=score_width,
                num_sms=self.num_sms,
                schedule=schedule,
                group_n=mqa_group_n,
            )
            if (
                self._use_fast_topk
                and self.token_to_kv_pool.page_size == INDEX_PAGE
                and 0 < self.index_topk <= 2048
                and scores.dtype == torch.float32
                and scores.stride(1) == 1
                and scores.stride(0) % 4 == 0
            ):
                from sglang.kernels.ops.attention.dsv4.topk import (
                    plan_topk_v2,
                    topk_transform_paged_v2,
                )

                lens_nn = lens_act.clamp(min=0)
                plan = (
                    topk_v2_plans[0]
                    if topk_v2_plans is not None
                    else plan_topk_v2(lens_nn)
                )
                out = scores.new_empty(
                    (active_rows, self.index_topk), dtype=torch.int32
                )
                topk_transform_paged_v2(
                    scores,
                    lens_nn,
                    block_table,
                    out,
                    INDEX_PAGE,
                    plan,
                    deterministic=batch_invariant_or_deterministic(),
                )
                return _maybe_all_gather(out)
            return _maybe_all_gather(
                top_k_page_table_transform(
                    scores,
                    self.req_to_token,
                    lens_act,
                    self.index_topk,
                    row_to_batch=row_to_batch,
                    dsa_graph_safe=True,
                )
            )
        slots = torch.empty(
            (active_rows, self.index_topk), dtype=torch.int32, device=index_q.device
        )
        # Multi-chunk fallback when active_rows > num_sms * mqa_group_n.
        use_v2_multi = (
            self._use_fast_topk
            and self.token_to_kv_pool.page_size == INDEX_PAGE
            and 0 < self.index_topk <= 2048
            and score_width % 4 == 0
        )
        for chunk_idx, start in enumerate(range(0, active_rows, chunk_step)):
            end = min(active_rows, start + chunk_step)
            context_lens = lens_act[start:end]
            schedule = mqa_schedules[chunk_idx] if mqa_schedules is not None else None
            block_table = (
                chunk_block_tables[chunk_idx]
                if chunk_block_tables is not None
                else page_table[reqs_act[start:end]]
            )
            score_bt = (
                chunk_pair_block_tables[chunk_idx]
                if mqa_group_n == 2 and chunk_pair_block_tables is not None
                else (
                    block_table[0::2].contiguous() if mqa_group_n == 2 else block_table
                )
            )
            row_to_batch = (
                chunk_row_to_batch[chunk_idx]
                if chunk_row_to_batch is not None
                else req_pool_i32[reqs_act[start:end]]
            )
            scores = fp8_mqa_scores(
                q_act[start:end],
                w_act[start:end],
                index_keys,
                block_table=score_bt,
                context_lens=context_lens,
                score_width=score_width,
                num_sms=self.num_sms,
                schedule=schedule,
                group_n=mqa_group_n,
            )
            if (
                use_v2_multi
                and scores.dtype == torch.float32
                and scores.stride(1) == 1
                and scores.stride(0) % 4 == 0
            ):
                from sglang.kernels.ops.attention.dsv4.topk import (
                    plan_topk_v2,
                    topk_transform_paged_v2,
                )

                lens_nn = context_lens.clamp(min=0)
                plan = (
                    topk_v2_plans[chunk_idx]
                    if topk_v2_plans is not None
                    else plan_topk_v2(lens_nn)
                )
                topk_transform_paged_v2(
                    scores,
                    lens_nn,
                    block_table,
                    slots[start:end],
                    INDEX_PAGE,
                    plan,
                    deterministic=batch_invariant_or_deterministic(),
                )
            else:
                slots[start:end] = top_k_page_table_transform(
                    scores,
                    self.req_to_token,
                    context_lens,
                    self.index_topk,
                    row_to_batch=row_to_batch,
                    dsa_graph_safe=True,
                )
        return _maybe_all_gather(slots)


class SparseMqaMultiStepDraftBackend:
    """Per-step sparse MQA backends of a chain MTP draft. The steps need no
    metadata: each reads its rows off the forward batch the draft worker
    advances."""

    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        if topk != 1:
            raise NotImplementedError(
                "Mistral 5 MTP supports chain drafts only (--speculative-eagle-topk 1)."
            )
        _check_supported_deployment()
        self.attn_backends = [
            SparseMqaAttnBackend(model_runner) for _ in range(speculative_num_steps - 1)
        ]
        self.token_to_kv_pool = model_runner.token_to_kv_pool

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        pass

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        pass

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1


def query_rows(forward_batch: ForwardBatch, num_rows: int) -> SparseMqaRows:
    """Rows of a decode, target-verify or (draft) extend forward. Positions are
    token indices (NoPE), so a row has position + 1 causal keys; draft decode
    steps advance the positions, not seq_lens."""
    device = forward_batch.positions.device
    mode = forward_batch.forward_mode
    row_ids = torch.arange(num_rows, dtype=torch.int32, device=device)
    if mode.is_decode():
        requests = row_ids
    elif mode.is_target_verify():
        # Chain drafts: each request's draft_token_num rows are contiguous.
        requests = row_ids // forward_batch.spec_info.draft_token_num
    else:
        # searchsorted needs no host sync, and rows past the batch's tokens
        # (graph padding) clamp to its last request.
        ends = torch.cumsum(forward_batch.extend_seq_lens, dim=0).to(torch.int32)
        requests = torch.searchsorted(ends, row_ids, right=True).clamp_(
            max=forward_batch.batch_size - 1
        )
        requests = requests.to(torch.int32)
    context_lens = (forward_batch.positions[:num_rows] + 1).to(torch.int32)
    return SparseMqaRows(requests=requests, context_lens=context_lens)


def _attention_kernel(*, kernels: str, fp8: bool) -> Callable:
    """``(q, kv, indices, sm_scale, attn_sink, topk_length, out)`` sparse MQA."""
    if kernels == "flashmla":
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_mqa_fp8_fwd,
            flash_mla_sparse_mqa_fwd,
        )

        return flash_mla_sparse_mqa_fp8_fwd if fp8 else flash_mla_sparse_mqa_fwd
    from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
        triton_sparse_mqa_fp8_fwd,
        triton_sparse_mqa_fwd,
    )

    return triton_sparse_mqa_fp8_fwd if fp8 else triton_sparse_mqa_fwd


def fp8_mqa_scores(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    index_keys: torch.Tensor,
    *,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    score_width: int,
    num_sms: int,
    schedule: torch.Tensor | None = None,
    group_n: int = 1,
) -> torch.Tensor:
    """[rows, score_width] sum_h w_h relu(q_h . k) of E4M3 queries
    [rows, 32 or 64, 128] over the paged FP8 keys of each row's block_table;
    entries past a row's length are not meaningful. DeepGEMM schedules the
    groups over num_sms SMs and takes at most one group per SM; ``group_n=2``
    pairs two consecutive draft tokens of the same request to halve index-KV
    HBM traffic with bitwise-identical scores."""
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_fp8_paged_mqa_logits_fn,
        resolve_paged_mqa_logits_metadata_fn,
    )

    num_rows = index_q.shape[0]
    if group_n == 2:
        num_groups = num_rows // 2
        lens = context_lens.contiguous().view(num_groups, 2)
        q_arg = index_q.contiguous().view(
            num_groups, 2, index_q.shape[1], index_q.shape[2]
        )
    else:
        lens = context_lens.view(num_rows, 1)
        q_arg = index_q.unsqueeze(1)
    if schedule is None:
        schedule = resolve_paged_mqa_logits_metadata_fn()(lens, INDEX_PAGE, num_sms)
    return resolve_fp8_paged_mqa_logits_fn()(
        q_arg,
        index_keys.view(-1, INDEX_PAGE, 1, 132),
        index_weights.contiguous(),
        lens,
        block_table,
        schedule,
        score_width,
        clean_logits=False,
    )
