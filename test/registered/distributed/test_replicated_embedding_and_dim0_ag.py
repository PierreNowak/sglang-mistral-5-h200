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
"""Unit and 2-GPU distributed tests for collectives, replicated embedding, and spec chunks."""

from __future__ import annotations

import os
import socket
import types
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=60, stage="base-b", runner_config="2-gpu-large")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dist_worker_dim0_ag_and_embed(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    from sglang.srt.distributed import init_distributed_environment
    from sglang.srt.distributed.device_communicators import triton_symm_mem_ag
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        initialize_model_parallel,
    )
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
    )
    publish_build_topology(tp_size=world_size, world_rank=rank)
    initialize_model_parallel()
    try:
        # 1. Verify triton_symm_mem_ag.all_gather_dim0 vs NCCL all_gather across
        #    int32, bfloat16, float32, safe=True/False, repeated calls, and CUDA graphs.
        for dtype, local_rows, cols in (
            (torch.int32, 32, 2048),
            (torch.bfloat16, 16, 512),
            (torch.float32, 8, 256),
        ):
            state = triton_symm_mem_ag.create_state(
                dist.group.WORLD,
                rank,
                max_tokens=local_rows * world_size * 2,
                hidden_size=cols,
                device=device,
                dtype=dtype,
            )
            if state.symm_mem_hdl.multicast_ptr == 0:
                continue

            for rep in range(3):
                g = torch.Generator(device=device).manual_seed(1000 + rep * 10 + rank)
                if dtype == torch.int32:
                    x = torch.randint(
                        0,
                        100000,
                        (local_rows, cols),
                        dtype=dtype,
                        device=device,
                        generator=g,
                    )
                else:
                    x = torch.randn(
                        (local_rows, cols), dtype=dtype, device=device, generator=g
                    )

                ref_list = [torch.empty_like(x) for _ in range(world_size)]
                dist.all_gather(ref_list, x, group=dist.group.WORLD)
                ref = torch.cat(ref_list, dim=0)

                out_safe = triton_symm_mem_ag.all_gather_dim0(
                    state, x, skip_entry_sync=False, safe=True
                )
                assert out_safe.shape == ref.shape and out_safe.dtype == ref.dtype
                assert torch.equal(out_safe, ref), (
                    f"dim0 AG safe=True mismatch {dtype} rep={rep}"
                )

                out_unsafe = triton_symm_mem_ag.all_gather_dim0(
                    state, x, skip_entry_sync=False, safe=False
                )
                assert torch.equal(out_unsafe, ref), (
                    f"dim0 AG safe=False mismatch {dtype} rep={rep}"
                )

            # CUDA graph capture + in-place mutation replay on int32 top-k shape
            if dtype == torch.int32:
                x_buf = torch.full(
                    (local_rows, cols), rank + 1, dtype=torch.int32, device=device
                )
                # Warmup before capture
                _ = triton_symm_mem_ag.all_gather_dim0(
                    state, x_buf, skip_entry_sync=False, safe=True
                )
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_g = triton_symm_mem_ag.all_gather_dim0(
                        state, x_buf, skip_entry_sync=False, safe=True
                    )
                for step in range(4):
                    g = torch.Generator(device=device).manual_seed(
                        5000 + step * 10 + rank
                    )
                    x_new = torch.randint(
                        0,
                        50000,
                        (local_rows, cols),
                        dtype=torch.int32,
                        device=device,
                        generator=g,
                    )
                    x_buf.copy_(x_new)
                    graph.replay()
                    ref_list = [torch.empty_like(x_new) for _ in range(world_size)]
                    dist.all_gather(ref_list, x_new, group=dist.group.WORLD)
                    ref = torch.cat(ref_list, dim=0)
                    assert torch.equal(out_g, ref), (
                        f"dim0 AG CUDA graph mismatch step={step}"
                    )

        # 2. Verify real VocabParallelEmbedding(enable_tp=False) vs enable_tp=True
        #    after real weight_loader() calls on TP=2.
        vocab, hidden = 1024, 256
        full_w = torch.randn(
            (vocab, hidden),
            dtype=torch.bfloat16,
            device=device,
            generator=torch.Generator(device=device).manual_seed(77),
        )
        dist.broadcast(full_w, src=0)
        toks = torch.randint(
            0,
            vocab,
            (64,),
            dtype=torch.long,
            device=device,
            generator=torch.Generator(device=device).manual_seed(88),
        )
        dist.broadcast(toks, src=0)

        with torch.device(device):
            emb_sharded = VocabParallelEmbedding(
                vocab, hidden, params_dtype=torch.bfloat16, enable_tp=True
            )
            emb_rep = VocabParallelEmbedding(
                vocab, hidden, params_dtype=torch.bfloat16, enable_tp=False
            )
        emb_sharded.weight_loader(emb_sharded.weight, full_w)
        emb_rep.weight_loader(emb_rep.weight, full_w)

        assert emb_sharded.weight.shape == (vocab // world_size, hidden)
        assert emb_rep.weight.shape == (vocab, hidden)

        out_sharded = emb_sharded(toks)
        out_rep = emb_rep(toks)
        assert torch.equal(out_sharded, out_rep), (
            "VocabParallelEmbedding(enable_tp=False) must be bitwise equal to enable_tp=True"
        )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


class TestCollectivesAndSpecVerify(CustomTestCase):
    def test_use_replicated_embedding_gate_and_mtp_shape_guard(self):
        """Exercise real use_replicated_embedding() helper and MistralLarge5MTP shape guard."""
        from sglang.srt.models.mistral_large_5 import MistralLarge5MTP
        from sglang.srt.models.nemotron_shortcut import use_replicated_embedding

        m5_cfg = types.SimpleNamespace(
            architectures=["MistralLarge5ForConditionalGeneration"],
            model_type="mistral_large_5_text",
            tie_word_embeddings=False,
        )
        m5_tied = types.SimpleNamespace(
            architectures=["MistralLarge5ForConditionalGeneration"],
            model_type="mistral_large_5_text",
            tie_word_embeddings=True,
        )
        nem4_cfg = types.SimpleNamespace(
            architectures=["Nemotron4ForConditionalGeneration"],
            model_type="nemotron_shortcut",
            tie_word_embeddings=False,
        )

        with (
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch.dict(os.environ, {"SGLANG_OPT_REPLICATED_EMBEDDING": "0"}),
        ):
            self.assertFalse(use_replicated_embedding(m5_cfg))

        with (
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_MISTRAL5_OPT_DIST": "1",
                    "SGLANG_OPT_REPLICATED_EMBEDDING": "1",
                },
            ),
        ):
            self.assertTrue(use_replicated_embedding(m5_cfg))
            self.assertFalse(use_replicated_embedding(m5_tied))
            self.assertFalse(use_replicated_embedding(nem4_cfg))

        with (
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_MISTRAL5_OPT_DIST": "0",
                    "SGLANG_OPT_REPLICATED_EMBEDDING": "1",
                },
            ),
        ):
            self.assertFalse(use_replicated_embedding(m5_cfg))

        with (
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.is_dp_attention_enabled",
                return_value=True,
            ),
            mock.patch.dict(os.environ, {"SGLANG_OPT_REPLICATED_EMBEDDING": "1"}),
        ):
            self.assertFalse(use_replicated_embedding(m5_cfg))

        # Verify MistralLarge5MTP.set_embed_and_head rejects mismatched target/draft shapes.
        class _StubMistralLarge5MTP(MistralLarge5MTP):
            def __init__(self):
                self.embed_tokens = types.SimpleNamespace(
                    weight=torch.empty((256, 64), dtype=torch.bfloat16)
                )

        dummy_mtp = _StubMistralLarge5MTP()
        with self.assertRaises(ValueError):
            dummy_mtp.set_embed_and_head(
                torch.empty((1024, 64), dtype=torch.bfloat16), None
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_spec_workspace_chunk_counts_fit_multimem_slots(self):
        """Instantiate real SpecTinyGatherWorkspace and check chunk bounds vs slot capacity."""
        from sglang.srt.speculative.vocab_parallel_spec_sampling import (
            SpecTinyGatherWorkspace,
        )

        dummy_tp = types.SimpleNamespace(
            world_size=1, cpu_group=None, device_group=None
        )
        for max_bs in (1, 4, 16, 32, 64, 128):
            ws = SpecTinyGatherWorkspace(
                tp_group=dummy_tp,
                device=torch.device("cuda"),
                max_bs=max_bs,
                num_draft_tokens=4,
            )
            # _init_multimem allocates slots sized for max_c = (8, 8, 16, 16).
            self.assertGreaterEqual(ws.verify_c1, 4)
            self.assertLessEqual(ws.verify_c1, 8)
            self.assertGreaterEqual(ws.verify_c2, 4)
            self.assertLessEqual(ws.verify_c2, 8)
            self.assertEqual(ws.verify_c2 % 4, 0)
            self.assertGreaterEqual(ws.verify_c3, 16)
            self.assertLessEqual(ws.verify_c3, 16)
            self.assertGreaterEqual(ws.draft_c, 16)
            self.assertLessEqual(ws.draft_c, 16)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.device_count() >= 2,
        "Requires >= 2 CUDA GPUs",
    )
    def test_dim0_ag_and_replicated_embedding_tp2(self):
        """2-GPU test for all_gather_dim0 (eager + CUDA graph) and VocabParallelEmbedding."""
        port = _find_free_port()
        mp.spawn(
            _dist_worker_dim0_ag_and_embed,
            args=(2, port),
            nprocs=2,
            join=True,
        )


if __name__ == "__main__":
    unittest.main()
