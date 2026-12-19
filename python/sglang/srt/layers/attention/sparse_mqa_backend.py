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
    chunk_row_to_batch: tuple[torch.Tensor, ...] | None = None


def _fast_topk_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_OPT_SPARSE_MQA_FAST_TOPK.get()
        and not batch_invariant_or_deterministic()
    )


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
        self.forward_metadata: SparseMqaForwardMetadata | None = None
        self._eager_max_ctx: int | None = None

    # ------------------------------------------------------------------
    # Metadata: hoisted once per forward when fast top-k is active.
    # ------------------------------------------------------------------
    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        self.forward_metadata = None
        self._eager_max_ctx = None
        if not self._use_fast_topk or in_capture:
            return
        self._eager_max_ctx = _eager_extend_max_ctx(forward_batch)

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
        from sglang.srt.layers.attention.dsa.utils import (
            resolve_paged_mqa_logits_metadata_fn,
        )

        metadata_fn = resolve_paged_mqa_logits_metadata_fn()
        schedules = []
        chunk_block_tables = []
        chunk_row_to_batch = []
        requests_i64 = rows.requests.to(torch.int64)
        for start in range(0, num_rows, self.num_sms):
            end = min(num_rows, start + self.num_sms)
            chunk_req = requests_i64[start:end]
            schedules.append(
                metadata_fn(
                    rows.context_lens[start:end].view(-1, 1),
                    INDEX_PAGE,
                    self.num_sms,
                )
            )
            chunk_block_tables.append(page_table.index_select(0, chunk_req))
            chunk_row_to_batch.append(req_pool_i32.index_select(0, chunk_req))
        self.forward_metadata = SparseMqaForwardMetadata(
            rows=rows,
            req_pool_i32=req_pool_i32,
            page_table=page_table,
            score_width=score_width,
            topk_lens=topk_lens,
            mqa_schedules=tuple(schedules),
            chunk_block_tables=tuple(chunk_block_tables),
            chunk_row_to_batch=tuple(chunk_row_to_batch),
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
            chunk_row_to_batch = metadata.chunk_row_to_batch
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
            chunk_row_to_batch = None
        if num_rows <= self.num_sms:
            block_table = (
                chunk_block_tables[0]
                if chunk_block_tables is not None
                else page_table[rows.requests]
            )
            row_to_batch = (
                chunk_row_to_batch[0]
                if chunk_row_to_batch is not None
                else req_pool_i32[rows.requests]
            )
            schedule = mqa_schedules[0] if mqa_schedules is not None else None
            scores = fp8_mqa_scores(
                index_q,
                index_weights,
                index_keys,
                block_table=block_table,
                context_lens=rows.context_lens,
                score_width=score_width,
                num_sms=self.num_sms,
                schedule=schedule,
            )
            return top_k_page_table_transform(
                scores,
                self.req_to_token,
                rows.context_lens,
                self.index_topk,
                row_to_batch=row_to_batch,
                dsa_graph_safe=True,
            )
        slots = torch.empty(
            (num_rows, self.index_topk), dtype=torch.int32, device=index_q.device
        )
        for chunk_idx, start in enumerate(range(0, num_rows, self.num_sms)):
            end = min(num_rows, start + self.num_sms)
            context_lens = rows.context_lens[start:end]
            schedule = mqa_schedules[chunk_idx] if mqa_schedules is not None else None
            block_table = (
                chunk_block_tables[chunk_idx]
                if chunk_block_tables is not None
                else page_table[rows.requests[start:end]]
            )
            row_to_batch = (
                chunk_row_to_batch[chunk_idx]
                if chunk_row_to_batch is not None
                else req_pool_i32[rows.requests[start:end]]
            )
            scores = fp8_mqa_scores(
                index_q[start:end],
                index_weights[start:end],
                index_keys,
                block_table=block_table,
                context_lens=context_lens,
                score_width=score_width,
                num_sms=self.num_sms,
                schedule=schedule,
            )
            slots[start:end] = top_k_page_table_transform(
                scores,
                self.req_to_token,
                context_lens,
                self.index_topk,
                row_to_batch=row_to_batch,
                dsa_graph_safe=True,
            )
        return slots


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
) -> torch.Tensor:
    """[rows, score_width] sum_h w_h relu(q_h . k) of E4M3 queries
    [rows, 32 or 64, 128] over the paged FP8 keys of each row's block_table;
    entries past a row's length are not meaningful. DeepGEMM schedules the
    rows over num_sms SMs and takes at most one row per SM."""
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_fp8_paged_mqa_logits_fn,
        resolve_paged_mqa_logits_metadata_fn,
    )

    num_rows = index_q.shape[0]
    lens = context_lens.view(num_rows, 1)
    if schedule is None:
        schedule = resolve_paged_mqa_logits_metadata_fn()(lens, INDEX_PAGE, num_sms)
    return resolve_fp8_paged_mqa_logits_fn()(
        index_q.unsqueeze(1),
        index_keys.view(-1, INDEX_PAGE, 1, 132),
        index_weights,
        lens,
        block_table,
        schedule,
        score_width,
        clean_logits=False,
    )
