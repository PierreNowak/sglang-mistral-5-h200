"""Unit tests for SM90 Sparse-MQA FP8 index-key store and index-query quant+pad."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.dsa.sparse_mqa_causal_slots import (
    sparse_mqa_causal_slots_triton,
)
from sglang.kernels.ops.attention.dsa.sparse_mqa_store import (
    quant_and_pad_index_q_triton,
    store_fp8_index_k_triton,
)
from sglang.srt.layers.attention.sparse_mqa_backend import (
    _eager_extend_max_ctx,
    _fast_topk_enabled,
)
from sglang.srt.mem_cache.sparse_mqa_kv_pool import (
    _fused_index_store_enabled,
    _store_fp8_index_k,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.mistral_large_5_indexer import MistralLarge5Indexer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestSparseMqaStoreOps(CustomTestCase):
    def test_store_fp8_index_k_bit_exact(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(0)
        device = torch.device("cuda")
        num_pages = 8
        page_bytes = 64 * 132
        for n in (0, 1, 7, 65, 192):
            buf_ref = torch.zeros(
                (num_pages, page_bytes), dtype=torch.uint8, device=device
            )
            buf_tri = torch.zeros_like(buf_ref)
            loc = torch.randperm(num_pages * 64, device=device, dtype=torch.int32)[:n]
            index_k = torch.randn((n, 128), dtype=torch.bfloat16, device=device)
            _store_fp8_index_k(buf_ref, loc, index_k)
            store_fp8_index_k_triton(buf_tri, loc, index_k)
            self.assertTrue(torch.equal(buf_ref, buf_tri), f"Mismatch for n={n}")

    def test_quant_and_pad_index_q_bit_exact(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        torch.manual_seed(1)
        device = torch.device("cuda")
        for n_heads, padded_heads in ((32, 32), (48, 64)):
            for num_tokens in (0, 1, 4, 64):
                q = torch.randn(
                    (num_tokens, n_heads, 128), dtype=torch.bfloat16, device=device
                )
                w = torch.randn(
                    (num_tokens, n_heads), dtype=torch.bfloat16, device=device
                )
                weights_scale = 0.125
                if num_tokens == 0:
                    ref_q = q.to(torch.float8_e4m3fn)
                    ref_s = q.new_empty(num_tokens, n_heads, dtype=torch.float32)
                else:
                    ref_q, ref_s = act_quant(q.contiguous(), 128, "ue8m0")
                    ref_s = ref_s.view(num_tokens, n_heads)
                ref_w = w.float() * ref_s * weights_scale
                pad = padded_heads - n_heads
                if pad:
                    ref_q = F.pad(ref_q.view(torch.uint8), (0, 0, 0, pad)).view(
                        torch.float8_e4m3fn
                    )
                    ref_w = F.pad(ref_w, (0, pad))

                tri_q, tri_w = quant_and_pad_index_q_triton(
                    q, w, weights_scale=weights_scale, padded_heads=padded_heads
                )
                self.assertTrue(
                    torch.equal(ref_q.view(torch.uint8), tri_q.view(torch.uint8)),
                    f"q mismatch for H={n_heads}, T={num_tokens}",
                )
                self.assertTrue(
                    torch.equal(ref_w, tri_w),
                    f"w mismatch for H={n_heads}, T={num_tokens}",
                )

    def test_sm90_and_deterministic_gates(self):
        cfg = PretrainedConfig(
            hidden_size=256,
            index_n_heads=32,
            index_head_dim=128,
            index_norm_eps=1e-6,
            rms_norm_eps=1e-6,
            head_dim=256,
        )
        with (
            patch(
                "sglang.srt.mem_cache.sparse_mqa_kv_pool.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.models.mistral_large_5_indexer.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.mem_cache.sparse_mqa_kv_pool.batch_invariant_or_deterministic",
                return_value=True,
            ),
            patch(
                "sglang.srt.models.mistral_large_5_indexer.batch_invariant_or_deterministic",
                return_value=True,
            ),
        ):
            self.assertFalse(_fused_index_store_enabled())
            self.assertFalse(
                MistralLarge5Indexer(
                    cfg, quant_config=None, prefix=""
                )._use_fused_index_q
            )

        with (
            patch(
                "sglang.srt.mem_cache.sparse_mqa_kv_pool.get_platform",
                return_value=SimpleNamespace(is_sm90=False),
            ),
            patch(
                "sglang.srt.models.mistral_large_5_indexer.get_platform",
                return_value=SimpleNamespace(is_sm90=False),
            ),
            patch(
                "sglang.srt.mem_cache.sparse_mqa_kv_pool.batch_invariant_or_deterministic",
                return_value=False,
            ),
            patch(
                "sglang.srt.models.mistral_large_5_indexer.batch_invariant_or_deterministic",
                return_value=False,
            ),
        ):
            self.assertFalse(_fused_index_store_enabled())
            self.assertFalse(
                MistralLarge5Indexer(
                    cfg, quant_config=None, prefix=""
                )._use_fused_index_q
            )

        with (
            patch(
                "sglang.srt.mem_cache.sparse_mqa_kv_pool.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.models.mistral_large_5_indexer.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.mem_cache.sparse_mqa_kv_pool.batch_invariant_or_deterministic",
                return_value=False,
            ),
            patch(
                "sglang.srt.models.mistral_large_5_indexer.batch_invariant_or_deterministic",
                return_value=False,
            ),
        ):
            self.assertTrue(_fused_index_store_enabled())
            self.assertTrue(
                MistralLarge5Indexer(
                    cfg, quant_config=None, prefix=""
                )._use_fused_index_q
            )

    def test_causal_slots_exact_and_idle(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(2)
        device = torch.device("cuda")
        req_to_token = torch.arange(8 * 2048, device=device, dtype=torch.int32).view(
            8, 2048
        )
        req_pool_indices = torch.tensor([5, 1, 7], device=device, dtype=torch.int32)
        requests = torch.tensor([0, 0, 1, 2, 2], device=device, dtype=torch.int32)
        context_lens = torch.tensor(
            [1, 17, 128, 512, 2048], device=device, dtype=torch.int32
        )
        slots = sparse_mqa_causal_slots_triton(
            req_to_token, req_pool_indices, requests, context_lens, 2048
        )
        self.assertEqual(slots.shape, (5, 2048))
        for r in range(5):
            ctx = int(context_lens[r].item())
            pool_row = int(req_pool_indices[int(requests[r].item())].item())
            expected = torch.full((2048,), -1, device=device, dtype=torch.int32)
            expected[:ctx] = req_to_token[pool_row, :ctx]
            self.assertTrue(torch.equal(slots[r], expected), f"row {r} mismatch")

        empty = sparse_mqa_causal_slots_triton(
            req_to_token,
            req_pool_indices,
            torch.empty((0,), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int32),
            2048,
        )
        self.assertEqual(empty.shape, (0, 2048))

    def test_eager_extend_max_ctx_upper_bounds_and_gates(self):
        # Decode / target verify / draft extend must never crop score_width.
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            fb = SimpleNamespace(
                forward_mode=mode,
                batch_size=2,
                seq_lens_cpu=torch.tensor([127, 127]),
                extend_seq_lens_cpu=[4, 4],
                extend_prefix_lens_cpu=[123, 123],
            )
            self.assertIsNone(_eager_extend_max_ctx(fb))

        # Non-speculative EXTEND uses seq_lens_cpu or prefix + extend.
        fb_seq = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            seq_lens_cpu=torch.tensor([256, 1024]),
            extend_seq_lens_cpu=None,
            extend_prefix_lens_cpu=None,
        )
        self.assertEqual(_eager_extend_max_ctx(fb_seq), 1024)

        fb_pref = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            seq_lens_cpu=None,
            extend_seq_lens_cpu=[128, 512],
            extend_prefix_lens_cpu=[1024, 256],
        )
        self.assertEqual(_eager_extend_max_ctx(fb_pref), 1152)

        # Missing prefix_lens must NOT fall back to extend_seq_lens_cpu alone.
        fb_missing_prefix = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            seq_lens_cpu=None,
            extend_seq_lens_cpu=[128, 512],
            extend_prefix_lens_cpu=None,
        )
        self.assertIsNone(_eager_extend_max_ctx(fb_missing_prefix))

        with (
            patch(
                "sglang.srt.layers.attention.sparse_mqa_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.layers.attention.sparse_mqa_backend.batch_invariant_or_deterministic",
                return_value=True,
            ),
        ):
            self.assertFalse(_fast_topk_enabled())

        with (
            patch(
                "sglang.srt.layers.attention.sparse_mqa_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.layers.attention.sparse_mqa_backend.batch_invariant_or_deterministic",
                return_value=False,
            ),
        ):
            self.assertTrue(_fast_topk_enabled())


if __name__ == "__main__":
    unittest.main()
