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
"""GPU unit tests for SM90 GDP shared SSM arena and fused conv1d (V, K, Q) split."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.attention.gdp_conv_split import (
    causal_conv1d_update_gdp_split,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    PAD_SLOT_ID,
    causal_conv1d_update,
)
from sglang.srt.layers.attention.linear.gdp_backend import gdp_split_conv_output
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    arena_state_pool,
    arena_verify_indices,
)
from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestSM90GDPArenaAndConvSplit(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_fused_conv_split_bitwise_and_zero_copy(self) -> None:
        torch.manual_seed(0)
        for num_heads in (24, 10, 5):  # Nano, Flash TP=4, Flash TP=8
            for dedup in (True, False):
                batch = 4
                num_draft_tokens = 4
                n = 3
                head_k_dim = 128
                head_v_dim = 64
                conv_dim = (
                    n * num_heads * head_v_dim
                    + n * num_heads * head_k_dim
                    + num_heads * head_k_dim
                )
                num_slots = 12
                mixed_qkv = torch.randn(
                    batch * num_draft_tokens,
                    conv_dim,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                weight = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device="cuda")
                conv_state_ref = torch.randn(
                    num_slots, conv_dim, 3, dtype=torch.bfloat16, device="cuda"
                )
                conv_state_init = conv_state_ref.clone()
                conv_state_fused = conv_state_ref.clone()
                cache_indices = torch.tensor(
                    [2, 5, PAD_SLOT_ID, 9], dtype=torch.int32, device="cuda"
                )
                scratch_rows = torch.tensor(
                    [1, 3, 0, 4], dtype=torch.int32, device="cuda"
                )
                if dedup:
                    phys_ref = torch.zeros(
                        num_slots,
                        conv_dim,
                        num_draft_tokens + 2,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    phys_fused = phys_ref.clone()
                    inter_ref = phys_ref.as_strided(
                        (num_slots, num_draft_tokens, conv_dim, 3),
                        (
                            phys_ref.stride(0),
                            phys_ref.stride(2),
                            phys_ref.stride(1),
                            phys_ref.stride(2),
                        ),
                    )
                    inter_fused = phys_fused.as_strided(
                        (num_slots, num_draft_tokens, conv_dim, 3),
                        (
                            phys_fused.stride(0),
                            phys_fused.stride(2),
                            phys_fused.stride(1),
                            phys_fused.stride(2),
                        ),
                    )
                else:
                    inter_ref = torch.zeros(
                        num_slots,
                        num_draft_tokens,
                        conv_dim,
                        3,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    inter_fused = inter_ref.clone()

                mixed_ref = causal_conv1d_update(
                    mixed_qkv.view(batch, num_draft_tokens, -1).transpose(1, 2),
                    conv_state_ref,
                    weight,
                    None,
                    "silu",
                    conv_state_indices=cache_indices,
                    intermediate_conv_window=inter_ref,
                    intermediate_state_indices=scratch_rows,
                )
                mixed_ref = mixed_ref.transpose(1, 2).reshape(mixed_qkv.shape[0], -1)
                q_ref, k_ref, v_ref = gdp_split_conv_output(
                    mixed_ref,
                    num_householder=n,
                    num_heads=num_heads,
                    head_k_dim=head_k_dim,
                    head_v_dim=head_v_dim,
                )

                q_fused, k_fused, v_fused = causal_conv1d_update_gdp_split(
                    mixed_qkv,
                    conv_state_fused,
                    weight,
                    conv_state_indices=cache_indices,
                    intermediate_conv_window=inter_fused,
                    intermediate_state_indices=scratch_rows,
                    batch=batch,
                    num_draft_tokens=num_draft_tokens,
                    num_householder=n,
                    num_heads=num_heads,
                    head_k_dim=head_k_dim,
                    head_v_dim=head_v_dim,
                )

                # Non-padded rows: CUDA sm90_gdp_conv_split (dedup=True with
                # 128-aligned value_dim/key_dim) matches Triton within 1 BF16 ULP
                # (FMA/silu rounding) and keeps conv_state read-only (commit
                # scatters the accepted window from phys_fused). Triton fallback
                # (dedup=False or non-128-aligned shapes like TP=8 num_heads=5)
                # is bitwise equal on outputs and updates conv_state in place.
                live_mask = (cache_indices != PAD_SLOT_ID).repeat_interleave(
                    num_draft_tokens
                )
                value_dim = n * num_heads * head_v_dim
                key_dim = n * num_heads * head_k_dim
                uses_cuda_fast_path = (
                    dedup
                    and value_dim % 128 == 0
                    and key_dim % 128 == 0
                    and conv_dim % 128 == 0
                )
                if uses_cuda_fast_path:
                    torch.testing.assert_close(
                        q_fused[live_mask], q_ref[live_mask], atol=2e-2, rtol=2e-2
                    )
                    torch.testing.assert_close(
                        k_fused[live_mask], k_ref[live_mask], atol=2e-2, rtol=2e-2
                    )
                    torch.testing.assert_close(
                        v_fused[live_mask], v_ref[live_mask], atol=2e-2, rtol=2e-2
                    )
                    self.assertTrue(torch.equal(conv_state_fused, conv_state_init))
                    self.assertTrue(torch.equal(phys_fused, phys_ref))
                else:
                    self.assertTrue(torch.equal(q_fused[live_mask], q_ref[live_mask]))
                    self.assertTrue(torch.equal(k_fused[live_mask], k_ref[live_mask]))
                    self.assertTrue(torch.equal(v_fused[live_mask], v_ref[live_mask]))
                    self.assertTrue(torch.equal(conv_state_fused, conv_state_ref))
                    self.assertTrue(
                        torch.equal(phys_fused, phys_ref)
                        if dedup
                        else torch.equal(inter_fused, inter_ref)
                    )

                # Zero-copy proof for FlashInfer cake_gated_delta_product_mtp flatten(1, 2).
                k_5d = k_fused.view(batch, num_draft_tokens, n, num_heads, head_k_dim)
                v_5d = v_fused.view(batch, num_draft_tokens, n, num_heads, head_v_dim)
                self.assertEqual(k_5d.flatten(1, 2).data_ptr(), k_fused.data_ptr())
                self.assertEqual(v_5d.flatten(1, 2).data_ptr(), v_fused.data_ptr())

    def test_mamba_pool_shared_ssm_arena_granule_alignment(self) -> None:
        # Simulate MambaPool's shared arena slice for Flash TP=4 (10, 64, 128) fp32.
        num_layers, max_slots, spec_slots, num_draft = 2, 8, 4, 4
        state_shape = (10, 64, 128)
        temp_shape = (num_layers, max_slots + 1, *state_shape)
        inter_shape = (num_layers, spec_slots + 1, num_draft, *state_shape)
        temp_numel = 1
        for d in temp_shape:
            temp_numel *= d
        inter_numel = 1
        for d in inter_shape:
            inter_numel *= d
        arena = torch.zeros(
            temp_numel + inter_numel, dtype=torch.float32, device="cuda"
        )
        temporal = arena[:temp_numel].view(temp_shape)
        inter = arena[temp_numel:].view(inter_shape)
        self.assertEqual(
            temporal.untyped_storage().data_ptr(), inter.untyped_storage().data_ptr()
        )
        slots = torch.tensor([1, 3, -1], dtype=torch.int32, device="cuda")
        srows = torch.tensor([1, 2, 0], dtype=torch.int32, device="cuda")
        idx = arena_verify_indices(
            temporal, inter, slots, srows, num_draft, ADDRESS_GRANULE_BYTES
        )
        pool = arena_state_pool(temporal[0], ADDRESS_GRANULE_BYTES)
        self.assertEqual(idx.layer(0).committed[2].item(), -1)
        self.assertGreater(pool.shape[0], int(idx.layer(1).scratch.max().item()))


if __name__ == "__main__":
    unittest.main()
