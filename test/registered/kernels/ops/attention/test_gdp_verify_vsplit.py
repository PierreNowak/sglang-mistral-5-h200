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
"""Unit tests for SM90 V-split Triton GDP target verify kernel."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.attention.gdp_verify_vsplit import (
    can_use_gdp_verify_vsplit,
    gdp_verify_vsplit_triton,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import arena_state_pool
from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestGdpVerifyVsplit(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_vsplit_matches_cake_across_heads_and_padding(self) -> None:
        from flashinfer import cake_gated_delta_product_mtp

        torch.manual_seed(7)
        device = torch.device("cuda")
        t_steps, n_hh, head_k, head_v = 4, 3, 128, 64
        for num_heads in (5, 10, 24):
            for batch in (1, 4):
                q = torch.randn(
                    batch,
                    t_steps,
                    num_heads,
                    head_k,
                    dtype=torch.bfloat16,
                    device=device,
                )
                k = torch.randn(
                    batch,
                    t_steps,
                    n_hh,
                    num_heads,
                    head_k,
                    dtype=torch.bfloat16,
                    device=device,
                )
                v = torch.randn(
                    batch,
                    t_steps,
                    n_hh,
                    num_heads,
                    head_v,
                    dtype=torch.bfloat16,
                    device=device,
                )
                a = torch.randn(
                    batch, t_steps, num_heads, dtype=torch.bfloat16, device=device
                )
                b = torch.randn(
                    batch, t_steps, n_hh, num_heads, dtype=torch.bfloat16, device=device
                )
                a_log = torch.randn(num_heads, dtype=torch.float32, device=device) * 0.5
                dt_bias = (
                    torch.randn(num_heads, dtype=torch.float32, device=device) * 0.5
                )

                # Exercise a granule-strided arena pool matching MambaPool's shared arena.
                num_slots = batch * (t_steps + 2)
                raw = (
                    torch.randn(
                        num_slots,
                        num_heads,
                        head_v,
                        head_k,
                        dtype=torch.float32,
                        device=device,
                    )
                    * 0.1
                )
                raw_ref = raw.clone()
                raw_tri = raw.clone()
                pool_ref = arena_state_pool(raw_ref, ADDRESS_GRANULE_BYTES)
                pool_tri = arena_state_pool(raw_tri, ADDRESS_GRANULE_BYTES)

                granules_per_state = (
                    num_heads * head_v * head_k * 4
                ) // ADDRESS_GRANULE_BYTES
                init_idx = (
                    torch.arange(batch, dtype=torch.int32, device=device)
                    * granules_per_state
                )
                if batch > 1:
                    init_idx[
                        1
                    ] = -1  # padded CUDA-graph row: zero output, skip state update
                ssm_idx = (
                    (
                        batch
                        + torch.arange(
                            batch * t_steps, dtype=torch.int32, device=device
                        )
                    )
                    * granules_per_state
                ).view(batch, t_steps)

                self.assertTrue(
                    can_use_gdp_verify_vsplit(
                        batch=batch,
                        num_heads=num_heads,
                        head_k_dim=head_k,
                        head_v_dim=head_v,
                        num_draft_tokens=t_steps,
                        pool=pool_tri,
                        query=q,
                        key=k,
                        value=v,
                    )
                )

                out_ref, _ = cake_gated_delta_product_mtp(
                    q=q,
                    k=k,
                    v=v,
                    initial_state=pool_ref,
                    initial_state_indices=init_idx,
                    A_log=a_log,
                    a=a,
                    dt_bias=dt_bias,
                    b=b,
                    ssm_state_indices=ssm_idx,
                    disable_state_update=False,
                    use_qk_l2norm=True,
                )
                out_tri = gdp_verify_vsplit_triton(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    pool=pool_tri,
                    initial_state_indices=init_idx,
                    ssm_state_indices=ssm_idx,
                )
                torch.testing.assert_close(out_tri, out_ref, atol=1e-3, rtol=1e-3)
                torch.testing.assert_close(raw_tri, raw_ref, atol=1e-5, rtol=1e-5)

    def test_vsplit_zero_batch_and_padded_ssm_idx(self) -> None:
        device = torch.device("cuda")
        q = torch.empty(0, 4, 10, 128, dtype=torch.bfloat16, device=device)
        k = torch.empty(0, 4, 3, 10, 128, dtype=torch.bfloat16, device=device)
        v = torch.empty(0, 4, 3, 10, 64, dtype=torch.bfloat16, device=device)
        a = torch.empty(0, 4, 10, dtype=torch.bfloat16, device=device)
        b = torch.empty(0, 4, 3, 10, dtype=torch.bfloat16, device=device)
        a_log = torch.zeros(10, dtype=torch.float32, device=device)
        dt_bias = torch.zeros(10, dtype=torch.float32, device=device)
        pool = torch.zeros(2, 10, 64, 128, dtype=torch.float32, device=device)
        out = gdp_verify_vsplit_triton(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            a_log=a_log,
            dt_bias=dt_bias,
            pool=pool,
            initial_state_indices=torch.empty(0, dtype=torch.int32, device=device),
            ssm_state_indices=torch.empty(0, 4, dtype=torch.int32, device=device),
        )
        self.assertEqual(tuple(out.shape), (0, 4, 10, 64))

        # Padded row with ssm_state_indices = -1 must leave pool untouched.
        pool_before = pool.clone()
        q1 = torch.randn(1, 4, 10, 128, dtype=torch.bfloat16, device=device)
        k1 = torch.randn(1, 4, 3, 10, 128, dtype=torch.bfloat16, device=device)
        v1 = torch.randn(1, 4, 3, 10, 64, dtype=torch.bfloat16, device=device)
        a1 = torch.randn(1, 4, 10, dtype=torch.bfloat16, device=device)
        b1 = torch.randn(1, 4, 3, 10, dtype=torch.bfloat16, device=device)
        gdp_verify_vsplit_triton(
            q=q1,
            k=k1,
            v=v1,
            a=a1,
            b=b1,
            a_log=a_log,
            dt_bias=dt_bias,
            pool=pool,
            initial_state_indices=torch.tensor([0], dtype=torch.int32, device=device),
            ssm_state_indices=torch.full((1, 4), -1, dtype=torch.int32, device=device),
        )
        self.assertTrue(torch.equal(pool, pool_before))


if __name__ == "__main__":
    unittest.main()
