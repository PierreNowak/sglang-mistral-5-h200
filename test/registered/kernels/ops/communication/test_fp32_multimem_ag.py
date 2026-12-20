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
"""4-GPU bitwise parity test for FP32 multimem symmetric-memory all-gather."""

from __future__ import annotations

import atexit
import os

import pytest
import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    all_gather_inner,
    create_state,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")


def _init_group():
    if not dist.is_initialized():
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        atexit.register(dist.destroy_process_group)
    return dist.group.WORLD, dist.get_rank(), dist.get_world_size()


@pytest.mark.parametrize("num_tokens", [1, 4, 64])
@pytest.mark.parametrize("local_hidden", [1024, 65536])
def test_fp32_multimem_all_gather_bitwise(num_tokens: int, local_hidden: int) -> None:
    group, rank, world_size = _init_group()
    device = torch.device(f"cuda:{rank}")
    state = create_state(
        group=group,
        rank_in_group=rank,
        max_tokens=64,
        hidden_size=local_hidden * world_size,
        device=device,
        dtype=torch.float32,
    )
    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip("multicast not supported on this topology")
    torch.manual_seed(100 + rank)
    x = torch.randn(num_tokens, local_hidden, dtype=torch.float32, device=device)
    out = all_gather_inner(
        state,
        x,
        tp_hidden_dim=local_hidden * world_size,
        skip_entry_sync=False,
        safe=True,
    )
    ref_parts = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(ref_parts, x, group=group)
    ref = torch.cat(ref_parts, dim=-1)
    assert out.dtype == torch.float32
    assert torch.equal(out, ref)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
