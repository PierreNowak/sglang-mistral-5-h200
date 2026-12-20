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
"""Unit tests for GDP out_proj input-side SP All-to-All linear math and reload safety."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.layers.layernorm_sp import reduce_scatter_token_rows
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.models.nemotron_shortcut import (
    NemotronShortcutGDPMixer,
    _sp_a2a_full_k_linear,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="stage-b", runner_config="1-gpu-large")


class _MockTPGroup:
    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = self
        self.pynccl_comm = None


class TestNemotronShortcutSpA2A(CustomTestCase):
    def test_sp_a2a_full_k_linear_matches_reduce_scatter_token_rows(self) -> None:
        torch.manual_seed(7)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_size = 4
        h_dim = 256
        k_local = 32
        k_full = world_size * k_local
        w_full = torch.randn((h_dim, k_full), dtype=torch.bfloat16, device=dev) * 0.05

        for t_rows in (64, 65, 67, 128):
            padded = ((t_rows + world_size - 1) // world_size) * world_size
            t_local = padded // world_size
            xs = [
                torch.randn((t_rows, k_local), dtype=torch.bfloat16, device=dev)
                for _ in range(world_size)
            ]
            # Per-rank RowParallelLinear partial outputs, fed into the real
            # reduce_scatter_token_rows helper so padding semantics are verified directly.
            partials_unpadded = [
                F.linear(xs[r], w_full[:, r * k_local : (r + 1) * k_local])
                for r in range(world_size)
            ]
            partials_padded = [
                (
                    F.pad(y, (0, 0, 0, padded - t_rows)).float()
                    if padded != t_rows
                    else y.float()
                )
                for y in partials_unpadded
            ]
            summed_f32 = sum(partials_padded)

            xs_padded = [
                (
                    F.pad(x, (0, 0, 0, padded - t_rows)).contiguous()
                    if padded != t_rows
                    else x.contiguous()
                )
                for x in xs
            ]

            for r in range(world_size):
                grp = _MockTPGroup(world_size, rank=r)

                def _fake_rs(output, input, _r=r, _tl=t_local, _s=summed_f32):
                    output.copy_(_s[_r * _tl : (_r + 1) * _tl].to(output.dtype))

                grp.reduce_scatter_tensor = _fake_rs
                ref_r = reduce_scatter_token_rows(partials_unpadded[r], group=grp)

                def _fake_a2a(
                    output,
                    input,
                    group=None,
                    _r=r,
                    _tl=t_local,
                    _xp=xs_padded,
                ):
                    chunks = [xp[_r * _tl : (_r + 1) * _tl] for xp in _xp]
                    output.copy_(torch.stack(chunks, dim=0).reshape(-1))

                with mock.patch(
                    "torch.distributed.all_to_all_single", side_effect=_fake_a2a
                ):
                    got = _sp_a2a_full_k_linear(xs[r], w_full, group=grp)
                self.assertEqual(tuple(got.shape), tuple(ref_r.shape))
                rel_l2 = (got.float() - ref_r.float()).norm().item() / max(
                    ref_r.float().norm().item(), 1e-6
                )
                self.assertLess(
                    rel_l2,
                    5e-3,
                    f"t_rows={t_rows} rank={r} rel_l2={rel_l2:.4e}",
                )

    def test_sp_a2a_full_k_linear_rejects_k_mismatch(self) -> None:
        grp = _MockTPGroup(world_size=4)
        x = torch.zeros((8, 32), dtype=torch.bfloat16)
        w_bad = torch.zeros((256, 64), dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            _sp_a2a_full_k_linear(x, w_bad, group=grp)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_finalize_reloads_weight_and_rejects_bias(self) -> None:
        dev = torch.device("cuda")
        world_size = 2
        h_dim, k_local = 128, 32

        class _StubGDPMixer(NemotronShortcutGDPMixer):
            def __init__(self):
                torch.nn.Module.__init__(self)

        class _StubRowParallelLinear(RowParallelLinear):
            def __init__(self):
                torch.nn.Module.__init__(self)

        mixer = _StubGDPMixer()
        mixer._is_mistral_large_5 = True
        mixer._out_tp_size = world_size
        mixer._out_proj_full_weight = None
        mixer._out_proj_tp_group = None

        out_proj = _StubRowParallelLinear()
        w_r0 = torch.ones((h_dim, k_local), dtype=torch.bfloat16, device=dev)
        w_r1 = torch.full((h_dim, k_local), 2.0, dtype=torch.bfloat16, device=dev)
        out_proj.weight = torch.nn.Parameter(w_r0.clone(), requires_grad=False)
        out_proj.bias = None
        mixer.out_proj = out_proj

        grp = _MockTPGroup(world_size)
        shards = [w_r0, w_r1]

        def _fake_ag(out_flat, in_flat):
            out_flat.copy_(torch.stack(shards, dim=0).reshape(-1))

        grp.all_gather_into_tensor = _fake_ag
        parallel = SimpleNamespace(attn_tp_group=grp)

        with (
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.batch_invariant_or_deterministic",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.models.nemotron_shortcut.get_parallel",
                return_value=parallel,
            ),
            mock.patch("torch.distributed.all_to_all_single"),
        ):
            # When OPT_DIST or OPT_GDP is disabled (or OPT_DIST absent), finalize() must not allocate.
            from sglang.srt.environ import envs

            if hasattr(envs, "SGLANG_MISTRAL5_OPT_DIST"):
                with mock.patch.dict(os.environ, {"SGLANG_MISTRAL5_OPT_DIST": "0"}):
                    mixer.finalize()
                    self.assertIsNone(mixer._out_proj_full_weight)
                    self.assertIsNone(mixer._out_proj_tp_group)
            else:
                mixer.finalize()
                self.assertIsNone(mixer._out_proj_full_weight)
                self.assertIsNone(mixer._out_proj_tp_group)

            with mock.patch.dict(os.environ, {"SGLANG_MISTRAL5_OPT_GDP": "0"}):
                mixer.finalize()
                self.assertIsNone(mixer._out_proj_full_weight)
                self.assertIsNone(mixer._out_proj_tp_group)

            # Non-Mistral-5 (Nemotron4) must not allocate even with both flags ON.
            mixer._is_mistral_large_5 = False
            mixer.finalize()
            self.assertIsNone(mixer._out_proj_full_weight)
            mixer._is_mistral_large_5 = True

            opt_dist_cm = (
                mock.patch.dict(
                    os.environ,
                    {"SGLANG_MISTRAL5_OPT_DIST": "1", "SGLANG_MISTRAL5_OPT_GDP": "1"},
                )
                if hasattr(envs, "SGLANG_MISTRAL5_OPT_DIST")
                else mock.patch.object(
                    envs,
                    "SGLANG_MISTRAL5_OPT_DIST",
                    SimpleNamespace(get=lambda: True),
                    create=True,
                )
            )
            with (
                mock.patch.dict(os.environ, {"SGLANG_MISTRAL5_OPT_GDP": "1"}),
                opt_dist_cm,
            ):
                mixer.finalize()
                self.assertIsNotNone(mixer._out_proj_full_weight)
                self.assertIs(mixer._out_proj_tp_group, grp)
                orig_ptr = mixer._out_proj_full_weight.data_ptr()
                self.assertTrue(
                    torch.equal(mixer._out_proj_full_weight[:, :k_local], w_r0)
                )
                self.assertTrue(
                    torch.equal(mixer._out_proj_full_weight[:, k_local:], w_r1)
                )

                # Weight reload updates gathered full-K weight in-place (pointer-stable for graphs)
                w_r0_new = torch.full(
                    (h_dim, k_local), 3.0, dtype=torch.bfloat16, device=dev
                )
                w_r1_new = torch.full(
                    (h_dim, k_local), 4.0, dtype=torch.bfloat16, device=dev
                )
                out_proj.weight.data.copy_(w_r0_new)
                shards[:] = [w_r0_new, w_r1_new]
                mixer.finalize()
                self.assertEqual(mixer._out_proj_full_weight.data_ptr(), orig_ptr)
                self.assertTrue(
                    torch.equal(mixer._out_proj_full_weight[:, :k_local], w_r0_new)
                )
                self.assertTrue(
                    torch.equal(mixer._out_proj_full_weight[:, k_local:], w_r1_new)
                )

                # Non-None bias disables the A2A weight cache and clears tp_group
                out_proj.bias = torch.nn.Parameter(
                    torch.zeros(h_dim, dtype=torch.bfloat16, device=dev),
                    requires_grad=False,
                )
                mixer.finalize()
                self.assertIsNone(mixer._out_proj_full_weight)
                self.assertIsNone(mixer._out_proj_tp_group)


if __name__ == "__main__":
    unittest.main()
