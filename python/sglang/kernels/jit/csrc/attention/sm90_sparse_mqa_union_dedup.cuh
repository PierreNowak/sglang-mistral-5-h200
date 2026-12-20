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
 * SM90 SMEM-bitmap union deduplication for grouped Sparse-MQA prefill (G=16).
 *
 * Groups up to G=16 consecutive query tokens belonging to the SAME request
 * (no cross-request straddling) and merges their top-k key index lists into a
 * single deduplicated union list `uidx[g, :ulen[g]]` (ascending workspace key
 * order for L2/DRAM row locality) plus a 16-bit per-key query membership mask
 * `ubits[g, :ulen[g]]`.
 *
 * Indexing the SMEM bitmap by relative key `(key - group_kv_start[g])` bounds
 * SMEM to `max_req_seq_len * 2 B` (up to 114,688 keys per request) even when
 * a multi-request batch's total workspace `total_kv` reaches 262,144 tokens.
 */
#ifndef SGLANG_SM90_SPARSE_MQA_UNION_DEDUP_CUH_
#define SGLANG_SM90_SPARSE_MQA_UNION_DEDUP_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_runtime.h>

namespace sglang {
namespace sm90_sparse_mqa_union {

static constexpr int kGroupSize = 16;
static constexpr int kMaxBitmapSeqKv = 114688;  // 114688 * 2 B = 229,376 B <= 232,448 B SM90 SMEM

__global__ void union_bitmap_g16_kernel(
    const int32_t* __restrict__ idx_ptr,          // [T, K]
    const int32_t* __restrict__ topk_lens,        // [T] or nullptr
    const int32_t* __restrict__ group_tok_start,  // [NG]
    const int32_t* __restrict__ group_tok_cnt,    // [NG] (1..16)
    const int32_t* __restrict__ group_kv_start,   // [NG]
    const int32_t* __restrict__ group_kv_len,     // [NG] (<= max_span <= 114688)
    int32_t* __restrict__ uidx_ptr,               // [NG, u_stride]
    int32_t* __restrict__ ubits_ptr,              // [NG, u_stride]
    int32_t* __restrict__ ulen_ptr,               // [NG]
    int64_t idx_stride_t,
    int32_t K,
    int32_t u_stride) {
  extern __shared__ uint32_t bm[];
  const int tid = threadIdx.x;
  const int g = blockIdx.x;
  const int t0 = group_tok_start[g];
  const int n_q = group_tok_cnt[g];
  const int kv_s = group_kv_start[g];
  const int kv_l = group_kv_len[g];
  if (n_q <= 0 || kv_l <= 0) {
    if (tid == 0) ulen_ptr[g] = 0;
    return;
  }

  const int n_words = (kv_l + 1) >> 1;
  const int n_u4 = (n_words + 3) >> 2;

  uint4* bm4 = reinterpret_cast<uint4*>(bm);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (int i = tid; i < n_u4; i += blockDim.x) {
    bm4[i] = z4;
  }
  __syncthreads();

  if (idx_stride_t == K && (K & 3) == 0) {
    const int K4 = K >> 2;
    const int total_in4 = n_q * K4;
    const int4* base4 = reinterpret_cast<const int4*>(idx_ptr + static_cast<int64_t>(t0) * K);
    for (int i4 = tid; i4 < total_in4; i4 += blockDim.x) {
      const int q = i4 / K4;
      const int k_base = (i4 - q * K4) << 2;
      const int k_lim = topk_lens ? min(K, topk_lens[t0 + q]) : K;
      if (k_base >= k_lim) continue;
      const int4 keys = base4[i4];
      const uint32_t qbit = 1u << q;
      const int32_t ks[4] = {keys.x, keys.y, keys.z, keys.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (k_base + j < k_lim) {
          const int32_t rel = ks[j] - kv_s;
          if (static_cast<uint32_t>(rel) < static_cast<uint32_t>(kv_l)) {
            const uint32_t bit = qbit << ((rel & 1) ? 16 : 0);
            atomicOr(&bm[rel >> 1], bit);
          }
        }
      }
    }
  } else {
    const int total_in = n_q * K;
    for (int i = tid; i < total_in; i += blockDim.x) {
      const int q = i / K;
      const int ki = i - q * K;
      const int k_lim = topk_lens ? min(K, topk_lens[t0 + q]) : K;
      if (ki >= k_lim) continue;
      const int32_t rel = idx_ptr[static_cast<int64_t>(t0 + q) * idx_stride_t + ki] - kv_s;
      if (static_cast<uint32_t>(rel) < static_cast<uint32_t>(kv_l)) {
        const uint32_t bit = (1u << q) << ((rel & 1) ? 16 : 0);
        atomicOr(&bm[rel >> 1], bit);
      }
    }
  }
  __syncthreads();

  __shared__ int32_t s_cnt;
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  int32_t* out_k = uidx_ptr + static_cast<int64_t>(g) * u_stride;
  int32_t* out_m = ubits_ptr + static_cast<int64_t>(g) * u_stride;
  const int lane = tid & 31;
  const int n_u4_pad = (n_u4 + 31) & ~31;

  for (int i4 = tid; i4 < n_u4_pad; i4 += blockDim.x) {
    const uint4 v = (i4 < n_u4) ? bm4[i4] : z4;
    const uint32_t any = v.x | v.y | v.z | v.w;
    if (__all_sync(0xffffffffu, any == 0u)) continue;

    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    int cnt_t = 0;
    if (any != 0u) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        cnt_t += static_cast<int>((ws[j] & 0xFFFFu) != 0u) + static_cast<int>((ws[j] >> 16) != 0u);
      }
    }
    int inc = cnt_t;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, inc, off);
      if (lane >= off) inc += n;
    }
    const int w_tot = __shfl_sync(0xffffffffu, inc, 31);
    int w_base = 0;
    if (lane == 0) w_base = atomicAdd(&s_cnt, w_tot);
    w_base = __shfl_sync(0xffffffffu, w_base, 0);
    if (cnt_t > 0) {
      int pos = w_base + inc - cnt_t;
      const int key_base = kv_s + (i4 << 3);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wv = ws[j];
        if (wv != 0u) {
          const uint32_t lo = wv & 0xFFFFu;
          const uint32_t hi = wv >> 16;
          if (lo != 0u && pos < u_stride) {
            out_k[pos] = key_base + (j << 1);
            out_m[pos] = static_cast<int32_t>(lo);
            ++pos;
          }
          if (hi != 0u && pos < u_stride) {
            out_k[pos] = key_base + (j << 1) + 1;
            out_m[pos] = static_cast<int32_t>(hi);
            ++pos;
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) ulen_ptr[g] = min(s_cnt, u_stride);
}

inline void run_union_bitmap_g16(
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView topk_lens,
    tvm::ffi::TensorView group_tok_start,
    tvm::ffi::TensorView group_tok_cnt,
    tvm::ffi::TensorView group_kv_start,
    tvm::ffi::TensorView group_kv_len,
    tvm::ffi::TensorView uidx,
    tvm::ffi::TensorView ubits,
    tvm::ffi::TensorView ulen,
    int64_t max_kv_span,
    bool has_topk_lens) {
  const int32_t K = static_cast<int32_t>(indices.size(1));
  const int32_t NG = static_cast<int32_t>(uidx.size(0));
  const int32_t u_stride = static_cast<int32_t>(uidx.size(1));
  if (NG <= 0 || K <= 0 || max_kv_span <= 0) return;

  const int n_words = (static_cast<int>(max_kv_span) + 1) >> 1;
  const int n_u4 = (n_words + 3) >> 2;
  const int smem_bytes = n_u4 * 16;

  cudaStream_t stream = static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(indices.device().device_type, indices.device().device_id));
  static int s_configured_smem = 0;
  if (smem_bytes > s_configured_smem) {
    cudaFuncSetAttribute(
        union_bitmap_g16_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes);
    s_configured_smem = smem_bytes;
  }

  const int32_t* tl_ptr =
      has_topk_lens ? static_cast<const int32_t*>(topk_lens.data_ptr()) : nullptr;
  union_bitmap_g16_kernel<<<NG, 1024, smem_bytes, stream>>>(
      static_cast<const int32_t*>(indices.data_ptr()),
      tl_ptr,
      static_cast<const int32_t*>(group_tok_start.data_ptr()),
      static_cast<const int32_t*>(group_tok_cnt.data_ptr()),
      static_cast<const int32_t*>(group_kv_start.data_ptr()),
      static_cast<const int32_t*>(group_kv_len.data_ptr()),
      static_cast<int32_t*>(uidx.data_ptr()),
      static_cast<int32_t*>(ubits.data_ptr()),
      static_cast<int32_t*>(ulen.data_ptr()),
      indices.stride(0),
      K,
      u_stride);
}

}  // namespace sm90_sparse_mqa_union
}  // namespace sglang

#endif  // SGLANG_SM90_SPARSE_MQA_UNION_DEDUP_CUH_
