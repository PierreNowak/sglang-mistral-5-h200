/*
 * Copyright 2026 SGLang Team.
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
 * SM90 1-warp-per-token register-resident FP32 sigmoid + bias + Top-K router
 * for Nemotron Shortcut / Mistral 5 (E=512, K=12).
 *
 * Vectorized 128-bit float4 loads (16 experts/lane), 64-bit sortable key
 * (ordered_f32 << 32 | (511 - eid)) for exact deterministic lower-id tie-break
 * matching Triton tl.argmax, zero shared memory, zero global reload on renorm,
 * and strided weights_out/ids_out support for zero-copy SP packing.
 */
#ifndef SGLANG_SM90_SIGMOID_TOPK_CUH_
#define SGLANG_SM90_SIGMOID_TOPK_CUH_

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <cuda_runtime.h>
#include <math.h>
#include <type_traits>

namespace sglang::sm90_sigmoid_topk {

__device__ __forceinline__ unsigned int float_to_ordered_u32(float f) {
  unsigned int u = __float_as_uint(f);
  unsigned int mask = -static_cast<int>(u >> 31) | 0x80000000u;
  return u ^ mask;
}

template <int kBlockWarps, int kTopK, bool kHasBias, bool kBiasLogit, bool kRenorm>
__global__ void sigmoid_topk_e512_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ weights_out,
    int* __restrict__ ids_out,
    const int* __restrict__ num_non_padded,
    const int* __restrict__ l2p,
    int64_t num_tokens,
    int64_t stride_l,
    int64_t stride_w,
    int64_t stride_i,
    float scale,
    bool apply_scale,
    bool has_l2p,
    bool map_ep,
    int ep_start,
    int ep_end,
    bool has_non_padded) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kBlockWarps + warp_id;
  if (row >= num_tokens) return;

  const bool is_pad = has_non_padded && (row >= static_cast<int64_t>(*num_non_padded));
  const float* lrow = logits + row * stride_l;

  float scores[16];
  unsigned long long keys[16];

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    int base = g * 128 + lane * 4;
    float4 lv = *reinterpret_cast<const float4*>(lrow + base);
    float4 bv = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (kHasBias) {
      bv = *reinterpret_cast<const float4*>(bias + base);
    }
    float lf[4] = {lv.x, lv.y, lv.z, lv.w};
    float bf[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int idx = g * 4 + j;
      float l = lf[j];
      float s = 1.0f / (1.0f + expf(-l));
      scores[idx] = s;
      float key_f = kHasBias ? ((kBiasLogit ? l : s) + bf[j]) : s;
      unsigned int eid = static_cast<unsigned int>(base + j);
      keys[idx] = (static_cast<unsigned long long>(float_to_ordered_u32(key_f)) << 32) |
                  static_cast<unsigned long long>(511u - eid);
    }
  }

  float w_sum = 0.0f;
  float my_w = 0.0f;
  int my_e = -1;

#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    unsigned long long best_ku = keys[0];
    int best_slot = 0;
#pragma unroll
    for (int j = 1; j < 16; ++j) {
      if (keys[j] > best_ku) {
        best_ku = keys[j];
        best_slot = j;
      }
    }
    unsigned long long wk = best_ku;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      unsigned long long ok = __shfl_xor_sync(0xffffffffu, wk, offset);
      wk = (ok > wk) ? ok : wk;
    }
    int win_e = 511 - static_cast<int>(wk & 0xFFFFFFFFu);
    int win_lane = (win_e & 127) >> 2;
    float win_s = 0.0f;
    if (lane == win_lane) {
      win_s = scores[best_slot];
      keys[best_slot] = 0ULL;
    }
    win_s = __shfl_sync(0xffffffffu, win_s, win_lane);
    w_sum += win_s;
    if (lane == k) {
      my_w = win_s;
      my_e = win_e;
    }
  }

  if (lane < kTopK) {
    if constexpr (kRenorm) {
      my_w = my_w * (1.0f / (w_sum + 1e-20f));
    }
    if (apply_scale) {
      my_w = my_w * scale;
    }
    if (has_l2p && my_e >= 0) {
      my_e = l2p[my_e];
    }
    if (map_ep) {
      my_e = (my_e >= ep_start && my_e < ep_end) ? (my_e - ep_start) : -1;
    }
    if (is_pad) {
      my_e = -1;
    }
    weights_out[row * stride_w + lane] = my_w;
    ids_out[row * stride_i + lane] = my_e;
  }
}

void run_e512_k12(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView w_out,
    tvm::ffi::TensorView i_out,
    tvm::ffi::TensorView num_non_padded,
    tvm::ffi::TensorView l2p,
    double scale,
    bool apply_scale,
    bool has_bias,
    bool bias_in_logit_space,
    bool renormalize,
    bool has_l2p,
    bool map_ep,
    int ep_start,
    int ep_end,
    bool has_non_padded) {
  int64_t M = logits.size(0);
  if (M <= 0) return;
  cudaStream_t st =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(logits.device().device_type, logits.device().device_id));
  constexpr int kW = 8;
  int grid = static_cast<int>((M + kW - 1) / kW);
  const float* l_ptr = reinterpret_cast<const float*>(logits.data_ptr());
  const float* b_ptr = has_bias ? reinterpret_cast<const float*>(bias.data_ptr()) : nullptr;
  float* w_ptr = reinterpret_cast<float*>(w_out.data_ptr());
  int* i_ptr = reinterpret_cast<int*>(i_out.data_ptr());
  const int* np_ptr = has_non_padded ? reinterpret_cast<const int*>(num_non_padded.data_ptr()) : nullptr;
  const int* l2p_ptr = has_l2p ? reinterpret_cast<const int*>(l2p.data_ptr()) : nullptr;
  int64_t sl = logits.stride(0), sw = w_out.stride(0), si = i_out.stride(0);
  float sf = static_cast<float>(scale);

  auto launch = [&](auto hb, auto bl, auto rn) {
    sigmoid_topk_e512_kernel<kW, 12, hb.value, bl.value, rn.value><<<grid, kW * 32, 0, st>>>(
        l_ptr,
        b_ptr,
        w_ptr,
        i_ptr,
        np_ptr,
        l2p_ptr,
        M,
        sl,
        sw,
        si,
        sf,
        apply_scale,
        has_l2p,
        map_ep,
        ep_start,
        ep_end,
        has_non_padded);
  };

  if (has_bias) {
    if (bias_in_logit_space) {
      if (renormalize)
        launch(std::true_type{}, std::true_type{}, std::true_type{});
      else
        launch(std::true_type{}, std::true_type{}, std::false_type{});
    } else {
      if (renormalize)
        launch(std::true_type{}, std::false_type{}, std::true_type{});
      else
        launch(std::true_type{}, std::false_type{}, std::false_type{});
    }
  } else {
    if (renormalize)
      launch(std::false_type{}, std::false_type{}, std::true_type{});
    else
      launch(std::false_type{}, std::false_type{}, std::false_type{});
  }
}

}  // namespace sglang::sm90_sigmoid_topk

#endif  // SGLANG_SM90_SIGMOID_TOPK_CUH_
