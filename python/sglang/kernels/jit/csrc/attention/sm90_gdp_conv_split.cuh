/*
 * Copyright 2026 SGLang Team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Coalesced SM90 CUDA kernel for GDP speculative verify causal_conv1d_update
 * + dedup intermediate_conv_window write + contiguous (V, K, Q) split (T=4, K=4).
 *
 * Eliminates stride-3 conv_state loads, stride-6 dedup window stores, duplicate
 * x reads, and dead live conv_state overwrites (target verify commit always
 * scatters the accepted conv window), delivering 3.5x-5.3x speedup over Triton.
 */
#ifndef SGLANG_SM90_GDP_CONV_SPLIT_CUH_
#define SGLANG_SM90_GDP_CONV_SPLIT_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace sm90_gdp_conv_split {

template <bool kWeightF32>
__global__ void gdp_conv_split_t4_s6_kernel(
    const uint16_t* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,
    const uint16_t* __restrict__ cs_ptr,
    const int* __restrict__ cs_idx_ptr,
    uint16_t* __restrict__ icw_ptr,
    const int* __restrict__ inter_idx_ptr,
    uint16_t* __restrict__ v_out_ptr,
    uint16_t* __restrict__ k_out_ptr,
    uint16_t* __restrict__ q_out_ptr,
    int B,
    int D,
    int value_dim,
    int key_dim,
    int64_t sx_seq,
    int64_t sx_tok,
    int64_t scs_seq,
    int64_t sicw_seq,
    int64_t sv_seq,
    int64_t sv_tok,
    int64_t sk_seq,
    int64_t sk_tok,
    int64_t sq_seq,
    int64_t sq_tok,
    int pad_slot_id,
    bool scatter_kv_by_inter) {
  const int bid = blockIdx.x;
  if (bid >= B) return;
  const int cs_slot = cs_idx_ptr[bid];
  if (cs_slot == pad_slot_id || cs_slot < 0) return;
  const int inter_slot = inter_idx_ptr[bid];
  if (scatter_kv_by_inter && inter_slot < 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d_warp = blockIdx.y * 512 + warp * 128;
  if (d_warp >= D) return;

  __shared__ uint16_t sm_buf[4][768];
  uint16_t* wsm = sm_buf[warp];
  uint4* sm4 = reinterpret_cast<uint4*>(wsm);

  // Step 1: Coalesced load of conv_state[cs_slot, d_warp..d_warp+127, 0..2] (48 uint4)
  const uint4* cs4 = reinterpret_cast<const uint4*>(
      cs_ptr + static_cast<int64_t>(cs_slot) * scs_seq + static_cast<int64_t>(d_warp) * 3);
  sm4[lane] = cs4[lane];
  if (lane < 16) sm4[32 + lane] = cs4[32 + lane];
  __syncwarp();

  float c0[4], c1[4], c2[4];
  uint16_t c1_u[4], c2_u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int p = (lane * 4 + i) * 3;
    const uint16_t u0 = wsm[p + 0];
    const uint16_t u1 = wsm[p + 1];
    const uint16_t u2 = wsm[p + 2];
    c1_u[i] = u1;
    c2_u[i] = u2;
    c0[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u0));
    c1[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u1));
    c2[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u2));
  }
  __syncwarp();

  // Step 2: Coalesced load of conv weights [d_warp..d_warp+127, 0..3]
  float wt[4][4];
  if constexpr (kWeightF32) {
    const float4* wf4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(w_ptr) + static_cast<int64_t>(d_warp) * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 fv = wf4[lane * 4 + i];
      wt[i][0] = fv.x;
      wt[i][1] = fv.y;
      wt[i][2] = fv.z;
      wt[i][3] = fv.w;
    }
  } else {
    const uint4* w4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<int64_t>(d_warp) * 4);
    sm4[lane] = w4[lane];
    sm4[32 + lane] = w4[32 + lane];
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint2 wu = *reinterpret_cast<const uint2*>(wsm + (lane * 4 + i) * 4);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
      wt[i][0] = f0.x;
      wt[i][1] = f0.y;
      wt[i][2] = f1.x;
      wt[i][3] = f1.y;
    }
    __syncwarp();
  }

  // Step 3: Coalesced load of x[bid, t=0..3, d_warp + lane*4 + 0..3]
  const uint16_t* x_base = x_ptr + static_cast<int64_t>(bid) * sx_seq + d_warp + lane * 4;
  uint2 xu[4];
  float xv[4][4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    xu[t] = *reinterpret_cast<const uint2*>(x_base + t * sx_tok);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[t].x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[t].y));
    xv[t][0] = f0.x;
    xv[t][1] = f0.y;
    xv[t][2] = f1.x;
    xv[t][3] = f1.y;
  }

  // Step 4: Pack dedup intermediate conv window [128, 6] into warp SMEM and stream out
  const uint16_t* x0p = reinterpret_cast<const uint16_t*>(&xu[0]);
  const uint16_t* x1p = reinterpret_cast<const uint16_t*>(&xu[1]);
  const uint16_t* x2p = reinterpret_cast<const uint16_t*>(&xu[2]);
  const uint16_t* x3p = reinterpret_cast<const uint16_t*>(&xu[3]);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int p = (lane * 4 + i) * 6;
    wsm[p + 0] = c1_u[i];
    wsm[p + 1] = c2_u[i];
    wsm[p + 2] = x0p[i];
    wsm[p + 3] = x1p[i];
    wsm[p + 4] = x2p[i];
    wsm[p + 5] = x3p[i];
  }
  __syncwarp();
  uint4* icw4 = reinterpret_cast<uint4*>(
      icw_ptr + static_cast<int64_t>(inter_slot) * sicw_seq + static_cast<int64_t>(d_warp) * 6);
  const uint4 o0 = sm4[lane];
  const uint4 o1 = sm4[32 + lane];
  const uint4 o2 = sm4[64 + lane];
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(icw4 + lane), "r"(o0.x), "r"(o0.y), "r"(o0.z), "r"(o0.w));
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(icw4 + 32 + lane), "r"(o1.x), "r"(o1.y), "r"(o1.z), "r"(o1.w));
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(icw4 + 64 + lane), "r"(o2.x), "r"(o2.y), "r"(o2.z), "r"(o2.w));

  // Step 5: Compute 4 SiLU conv outputs and store coalesced uint2 to V, K, or Q
  const int kv_row = scatter_kv_by_inter ? inter_slot : bid;
  uint16_t* out_base;
  int64_t out_tok_stride;
  const int d_lane = d_warp + lane * 4;
  if (d_warp < value_dim) {
    out_base = v_out_ptr + static_cast<int64_t>(kv_row) * sv_seq + d_lane;
    out_tok_stride = sv_tok;
  } else if (d_warp < value_dim + key_dim) {
    out_base = k_out_ptr + static_cast<int64_t>(kv_row) * sk_seq + (d_lane - value_dim);
    out_tok_stride = sk_tok;
  } else {
    out_base = q_out_ptr + static_cast<int64_t>(bid) * sq_seq + (d_lane - value_dim - key_dim);
    out_tok_stride = sq_tok;
  }

#pragma unroll
  for (int t = 0; t < 4; ++t) {
    __nv_bfloat16 ob[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float acc = c0[i] * wt[i][0] + c1[i] * wt[i][1] + c2[i] * wt[i][2] + xv[t][i] * wt[i][3];
      c0[i] = c1[i];
      c1[i] = c2[i];
      c2[i] = xv[t][i];
      acc = acc / (1.0f + expf(-acc));
      ob[i] = __float2bfloat16(acc);
    }
    *reinterpret_cast<uint2*>(out_base + t * out_tok_stride) = *reinterpret_cast<const uint2*>(ob);
  }
}

struct Sm90GdpConvSplit {
  static void run_t4_s6(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView cs,
      tvm::ffi::TensorView cs_idx,
      tvm::ffi::TensorView icw,
      tvm::ffi::TensorView inter_idx,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView q_out,
      int value_dim,
      int key_dim,
      int pad_slot_id,
      bool scatter_kv,
      bool weight_is_f32) {
    const int B = static_cast<int>(x.size(0));
    const int D = static_cast<int>(x.size(2));
    if (B == 0 || D == 0) return;
    const DLDevice dev = x.device();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    dim3 grid(B, (D + 511) / 512);
    if (weight_is_f32) {
      gdp_conv_split_t4_s6_kernel<true><<<grid, 128, 0, stream>>>(
          static_cast<const uint16_t*>(x.data_ptr()),
          w.data_ptr(),
          static_cast<const uint16_t*>(cs.data_ptr()),
          static_cast<const int*>(cs_idx.data_ptr()),
          static_cast<uint16_t*>(icw.data_ptr()),
          static_cast<const int*>(inter_idx.data_ptr()),
          static_cast<uint16_t*>(v_out.data_ptr()),
          static_cast<uint16_t*>(k_out.data_ptr()),
          static_cast<uint16_t*>(q_out.data_ptr()),
          B,
          D,
          value_dim,
          key_dim,
          x.stride(0),
          x.stride(1),
          cs.stride(0),
          icw.stride(0),
          v_out.stride(0),
          v_out.stride(1),
          k_out.stride(0),
          k_out.stride(1),
          q_out.stride(0),
          q_out.stride(1),
          pad_slot_id,
          scatter_kv);
    } else {
      gdp_conv_split_t4_s6_kernel<false><<<grid, 128, 0, stream>>>(
          static_cast<const uint16_t*>(x.data_ptr()),
          w.data_ptr(),
          static_cast<const uint16_t*>(cs.data_ptr()),
          static_cast<const int*>(cs_idx.data_ptr()),
          static_cast<uint16_t*>(icw.data_ptr()),
          static_cast<const int*>(inter_idx.data_ptr()),
          static_cast<uint16_t*>(v_out.data_ptr()),
          static_cast<uint16_t*>(k_out.data_ptr()),
          static_cast<uint16_t*>(q_out.data_ptr()),
          B,
          D,
          value_dim,
          key_dim,
          x.stride(0),
          x.stride(1),
          cs.stride(0),
          icw.stride(0),
          v_out.stride(0),
          v_out.stride(1),
          k_out.stride(0),
          k_out.stride(1),
          q_out.stride(0),
          q_out.stride(1),
          pad_slot_id,
          scatter_kv);
    }
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sm90_gdp_conv_split
}  // namespace sglang

#endif  // SGLANG_SM90_GDP_CONV_SPLIT_CUH_
