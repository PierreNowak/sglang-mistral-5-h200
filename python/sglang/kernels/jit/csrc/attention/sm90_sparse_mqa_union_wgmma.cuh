// Copyright 2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
// SM90 (Hopper) 2-warpgroup WGMMA BF16 grouped-union Sparse-MQA prefill kernel.
//
// Operates on G=16 union groups produced by sm90_sparse_mqa_union_dedup.cuh
// (H_BLK=8 heads per block -> GH=128 query rows, HEAD_DIM=256, BN=128).
// Uses m64n128k16 (SS) for Q@K^T and m64n256k16 (RS, transB=1) for P@V with
// early cp.async.cg prefetch of K[tile+1] overlapped across Softmax + P@V and
// V[tile] overlapped with Q@K^T. Zero local-memory register spills on SM90.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

namespace sglang::sm90_sparse_mqa_wgmma {

using u32 = unsigned int;
using u64 = unsigned long long;
using i64 = long long;

static constexpr int kBN = 128;
static constexpr int kD = 256;
static constexpr int kDTiles = 4;
static constexpr int kG = 16;
static constexpr int kHBlk = 8;
static constexpr int kGH = kG * kHBlk;  // 128

__device__ __forceinline__ u32 smem_u32(const void* p) {
  return static_cast<u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int sw128_off(int r, int c8) {
  return (r * 8 + (c8 ^ (r & 7))) * 8;
}
__device__ __forceinline__ u64 desc_sw128(u32 smem_addr) {
  return (u64)((smem_addr & 0x3FFFFu) >> 4) | ((u64)1u << 16) | ((u64)64u << 32) | ((u64)1u << 62);
}
__device__ __forceinline__ u64 desc_sw128_n256_bn128_mn(u32 smem_addr) {
  return (u64)((smem_addr & 0x3FFFFu) >> 4) | ((u64)(16384u >> 4) << 16) | ((u64)(1024u >> 4) << 32) | ((u64)1u << 62);
}
__device__ __forceinline__ void cp_async_cg_z(u32 dst, const void* src, bool pred) {
  int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

#define SM90_MQA_R4(c, a, i) c(a[i]), c(a[i + 1]), c(a[i + 2]), c(a[i + 3])
#define SM90_MQA_R16(c, a, i) \
  SM90_MQA_R4(c, a, i), SM90_MQA_R4(c, a, i + 4), SM90_MQA_R4(c, a, i + 8), SM90_MQA_R4(c, a, i + 12)
#define SM90_MQA_OPS32                                                                                                 \
  "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30," \
  "%31"
#define SM90_MQA_OPS64                                                                                                 \
  SM90_MQA_OPS32                                                                                                       \
  ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%" \
  "60,%61,%62,%63"
#define SM90_MQA_OPS128                                                                                               \
  SM90_MQA_OPS64                                                                                                      \
  ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91," \
  "%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,"  \
  "%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"

__device__ __forceinline__ void wgmma_ss_m64n128k16_bf16(float (&d)[64], u64 da, u64 db, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %64, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" SM90_MQA_OPS64 "}, %65, %66, p, 1, 1, 0, 0;\n}\n"
      : SM90_MQA_R16("+f", d, 0),
        SM90_MQA_R16("+f", d, 16),
        SM90_MQA_R16("+f", d, 32),
        SM90_MQA_R16("+f", d, 48)
      : "r"(acc), "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_rs_m64n256k16_bf16_tn(float (&d)[128], const u32 (&a)[4], u64 db, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %128, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" SM90_MQA_OPS128
      "}, {%129,%130,%131,%132}, %133, p, 1, 1, 1;\n}\n"
      : SM90_MQA_R16("+f", d, 0),
        SM90_MQA_R16("+f", d, 16),
        SM90_MQA_R16("+f", d, 32),
        SM90_MQA_R16("+f", d, 48),
        SM90_MQA_R16("+f", d, 64),
        SM90_MQA_R16("+f", d, 80),
        SM90_MQA_R16("+f", d, 96),
        SM90_MQA_R16("+f", d, 112)
      : "r"(acc), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

#undef SM90_MQA_R4
#undef SM90_MQA_R16
#undef SM90_MQA_OPS32
#undef SM90_MQA_OPS64
#undef SM90_MQA_OPS128

struct SmemLayout {
  __align__(128) __nv_bfloat16 sQ[2][kDTiles][64 * 64];  // 64 KB
  __align__(128) __nv_bfloat16 sK[kDTiles][128 * 64];    // 64 KB
  __align__(128) __nv_bfloat16 sV[kDTiles][128 * 64];    // 64 KB
  __align__(16) int sBits[kBN];                          // 512 B
};

__global__ __launch_bounds__(256, 1) void sparse_mqa_union_wgmma_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ kv_ptr,
    const int* __restrict__ gtok_s,
    const int* __restrict__ gtok_c,
    const int* __restrict__ uidx_ptr,
    const int* __restrict__ ubits_ptr,
    const int* __restrict__ ulen_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float sm_scale_log2,
    i64 sq_t,
    i64 sq_h,
    i64 skv_t,
    i64 so_t,
    i64 so_h,
    i64 u_stride) {
  extern __shared__ char smem_raw[];
  SmemLayout& sm = *reinterpret_cast<SmemLayout*>(smem_raw);

  const int g = blockIdx.x;
  const int h_base = blockIdx.y * kHBlk;
  const int tid = threadIdx.x;
  const int wgc = tid >> 7;
  const int ltid = tid & 127;

  const int t0 = gtok_s[g];
  const int nq = gtok_c[g];
  const int ulen = ulen_ptr[g];
  const int n_tiles = (ulen + kBN - 1) / kBN;

  const int w = ltid >> 5;
  const int l = ltid & 31;
  const int lr0 = w * 16 + (l >> 2);
  const int lr1 = lr0 + 8;
  const int c0 = (l & 3) * 2;
  const int gr0 = wgc * 64 + lr0;
  const int gr1 = wgc * 64 + lr1;
  const int tok0 = gr0 >> 3;
  const int tok1 = gr1 >> 3;

  if (n_tiles <= 0) {
    // Zero-length union group: write zeros for all valid query rows.
    __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
    if (tok0 < nq) {
      int h0 = h_base + (gr0 & 7);
      __nv_bfloat16* dst0 = o_ptr + (i64)(t0 + tok0) * so_t + (i64)h0 * so_h;
      #pragma unroll
      for (int j = 0; j < 32; ++j) {
        *reinterpret_cast<__nv_bfloat162*>(dst0 + j * 8 + c0) = zero2;
      }
    }
    if (tok1 < nq) {
      int h1 = h_base + (gr1 & 7);
      __nv_bfloat16* dst1 = o_ptr + (i64)(t0 + tok1) * so_t + (i64)h1 * so_h;
      #pragma unroll
      for (int j = 0; j < 32; ++j) {
        *reinterpret_cast<__nv_bfloat162*>(dst1 + j * 8 + c0) = zero2;
      }
    }
    return;
  }

  #pragma unroll 4
  for (int idx = tid; idx < kGH * 32; idx += 256) {
    int row = idx >> 5;
    int c16 = idx & 31;
    int tok_in_g = row >> 3;
    int h = h_base + (row & 7);
    uint4 val = {0, 0, 0, 0};
    if (tok_in_g < nq) {
      i64 q_off = (i64)(t0 + tok_in_g) * sq_t + (i64)h * sq_h + (i64)c16 * 8;
      val = *reinterpret_cast<const uint4*>(q_ptr + q_off);
    }
    *reinterpret_cast<uint4*>(&sm.sQ[row >> 6][c16 >> 3][sw128_off(row & 63, c16 & 7)]) = val;
  }
  // Make generic st.shared writes to sQ visible to the Hopper WGMMA async proxy.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

  const i64 ub = (i64)g * u_stride;
  const int warp_all = tid >> 5;
  const int lane = tid & 31;
  const int dt_ld = lane >> 3;
  const int c8_ld = lane & 7;

  auto issue_k = [&](int tile, int (&r_idx)[16]) {
    const int k0 = tile * kBN;
    if (tid < kBN) {
      int pos = k0 + tid;
      int idx_val = (pos < ulen) ? uidx_ptr[ub + pos] : -1;
      sm.sBits[tid] = (idx_val >= 0) ? ubits_ptr[ub + pos] : 0;
    }
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
      int r = warp_all + it * 8;
      int pos = k0 + r;
      int idx_val = (pos < ulen) ? uidx_ptr[ub + pos] : -1;
      r_idx[it] = idx_val;
      bool valid = (idx_val >= 0);
      const __nv_bfloat16* row_ptr = kv_ptr + (valid ? ((i64)idx_val * skv_t) : 0);
      cp_async_cg_z(smem_u32(&sm.sK[dt_ld][sw128_off(r, c8_ld)]), row_ptr + lane * 8, valid);
    }
    cp_async_commit();
  };

  auto issue_v = [&](const int (&r_idx)[16]) {
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
      int r = warp_all + it * 8;
      int idx_val = r_idx[it];
      bool valid = (idx_val >= 0);
      const __nv_bfloat16* row_ptr = kv_ptr + (valid ? ((i64)idx_val * skv_t) : 0);
      cp_async_cg_z(smem_u32(&sm.sV[dt_ld][sw128_off(r, c8_ld)]), row_ptr + kD + lane * 8, valid);
    }
    cp_async_commit();
  };

  int cur_ridx[16];
  issue_k(0, cur_ridx);

  const int bit0 = (tok0 < nq) ? (1 << tok0) : 0;
  const int bit1 = (tok1 < nq) ? (1 << tok1) : 0;

  float m0 = -1e38f, m1 = -1e38f;
  float l0 = 0.0f, l1 = 0.0f;
  float o[128] = {};

  const u32 baseQ[4] = {
      smem_u32(sm.sQ[wgc][0]),
      smem_u32(sm.sQ[wgc][1]),
      smem_u32(sm.sQ[wgc][2]),
      smem_u32(sm.sQ[wgc][3]),
  };
  const u32 baseV = smem_u32(sm.sV[0]);

  for (int tile = 0; tile < n_tiles; ++tile) {
    cp_async_wait<0>();
    __syncthreads();

    issue_v(cur_ridx);

    float s[64];
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      u32 bK = smem_u32(sm.sK[dt]);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        wgmma_ss_m64n128k16_bf16(
            s, desc_sw128(baseQ[dt] + k * 32), desc_sw128(bK + k * 32), (dt == 0 && k == 0) ? 0 : 1);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

    float rm0 = -1e38f, rm1 = -1e38f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      int colA = j * 8 + c0;
      int bA = sm.sBits[colA];
      int bB = sm.sBits[colA + 1];
      s[j * 4 + 0] = (bA & bit0) ? (s[j * 4 + 0] * sm_scale_log2) : -1e38f;
      s[j * 4 + 1] = (bB & bit0) ? (s[j * 4 + 1] * sm_scale_log2) : -1e38f;
      s[j * 4 + 2] = (bA & bit1) ? (s[j * 4 + 2] * sm_scale_log2) : -1e38f;
      s[j * 4 + 3] = (bB & bit1) ? (s[j * 4 + 3] * sm_scale_log2) : -1e38f;
      rm0 = fmaxf(rm0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
      rm1 = fmaxf(rm1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }

    cp_async_wait<0>();
    __syncthreads();

    if (tile + 1 < n_tiles) {
      issue_k(tile + 1, cur_ridx);
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    float m0_new = fmaxf(m0, rm0);
    float m1_new = fmaxf(m1, rm1);
    float m0_safe = (m0_new < -1e30f) ? 0.0f : m0_new;
    float m1_safe = (m1_new < -1e30f) ? 0.0f : m1_new;

    if (m0_new != m0) {
      float re0 = (m0 < -1e30f) ? 0.0f : fast_exp2f(m0 - m0_safe);
      l0 *= re0;
      #pragma unroll
      for (int j = 0; j < 32; ++j) {
        o[j * 4 + 0] *= re0;
        o[j * 4 + 1] *= re0;
      }
      m0 = m0_new;
    }
    if (m1_new != m1) {
      float re1 = (m1 < -1e30f) ? 0.0f : fast_exp2f(m1 - m1_safe);
      l1 *= re1;
      #pragma unroll
      for (int j = 0; j < 32; ++j) {
        o[j * 4 + 2] *= re1;
        o[j * 4 + 3] *= re1;
      }
      m1 = m1_new;
    }

    float psum0 = 0.0f, psum1 = 0.0f;
    u32* p_u32 = reinterpret_cast<u32*>(s);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j0 = k * 2, j1 = k * 2 + 1;
      float f00 = (s[j0 * 4 + 0] < -1e30f) ? 0.0f : fast_exp2f(s[j0 * 4 + 0] - m0_safe);
      float f01 = (s[j0 * 4 + 1] < -1e30f) ? 0.0f : fast_exp2f(s[j0 * 4 + 1] - m0_safe);
      float f02 = (s[j0 * 4 + 2] < -1e30f) ? 0.0f : fast_exp2f(s[j0 * 4 + 2] - m1_safe);
      float f03 = (s[j0 * 4 + 3] < -1e30f) ? 0.0f : fast_exp2f(s[j0 * 4 + 3] - m1_safe);
      float f10 = (s[j1 * 4 + 0] < -1e30f) ? 0.0f : fast_exp2f(s[j1 * 4 + 0] - m0_safe);
      float f11 = (s[j1 * 4 + 1] < -1e30f) ? 0.0f : fast_exp2f(s[j1 * 4 + 1] - m0_safe);
      float f12 = (s[j1 * 4 + 2] < -1e30f) ? 0.0f : fast_exp2f(s[j1 * 4 + 2] - m1_safe);
      float f13 = (s[j1 * 4 + 3] < -1e30f) ? 0.0f : fast_exp2f(s[j1 * 4 + 3] - m1_safe);
      psum0 += (f00 + f01 + f10 + f11);
      psum1 += (f02 + f03 + f12 + f13);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(f00, f01);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(f02, f03);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(f10, f11);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(f12, f13);
      p_u32[k * 4 + 0] = *reinterpret_cast<u32*>(&b0);
      p_u32[k * 4 + 1] = *reinterpret_cast<u32*>(&b1);
      p_u32[k * 4 + 2] = *reinterpret_cast<u32*>(&b2);
      p_u32[k * 4 + 3] = *reinterpret_cast<u32*>(&b3);
    }
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
    l0 += psum0;
    l1 += psum1;

    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      u32 a[4] = {p_u32[k * 4 + 0], p_u32[k * 4 + 1], p_u32[k * 4 + 2], p_u32[k * 4 + 3]};
      wgmma_rs_m64n256k16_bf16_tn(o, a, desc_sw128_n256_bn128_mn(baseV + k * 2048), 1);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }

  float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (tok0 < nq) {
    int h0 = h_base + (gr0 & 7);
    __nv_bfloat16* dst0 = o_ptr + (i64)(t0 + tok0) * so_t + (i64)h0 * so_h;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      __nv_bfloat162 v = __floats2bfloat162_rn(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
      *reinterpret_cast<__nv_bfloat162*>(dst0 + j * 8 + c0) = v;
    }
  }
  if (tok1 < nq) {
    int h1 = h_base + (gr1 & 7);
    __nv_bfloat16* dst1 = o_ptr + (i64)(t0 + tok1) * so_t + (i64)h1 * so_h;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      __nv_bfloat162 v = __floats2bfloat162_rn(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
      *reinterpret_cast<__nv_bfloat162*>(dst1 + j * 8 + c0) = v;
    }
  }
}

void run_union_wgmma(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView gtok_s,
    tvm::ffi::TensorView gtok_c,
    tvm::ffi::TensorView uidx,
    tvm::ffi::TensorView ubits,
    tvm::ffi::TensorView ulen,
    tvm::ffi::TensorView o,
    double sm_scale_log2) {
  int ng = gtok_s.size(0);
  int h_q = q.size(1);
  if (ng <= 0 || h_q <= 0) return;
  cudaStream_t st = static_cast<cudaStream_t>(TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));
  static bool smem_set = false;
  size_t smem_bytes = sizeof(SmemLayout);
  if (!smem_set) {
    cudaFuncSetAttribute(sparse_mqa_union_wgmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
    smem_set = true;
  }
  dim3 grid(ng, h_q / kHBlk);
  sparse_mqa_union_wgmma_kernel<<<grid, 256, smem_bytes, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
      reinterpret_cast<const int*>(gtok_s.data_ptr()),
      reinterpret_cast<const int*>(gtok_c.data_ptr()),
      reinterpret_cast<const int*>(uidx.data_ptr()),
      reinterpret_cast<const int*>(ubits.data_ptr()),
      reinterpret_cast<const int*>(ulen.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
      static_cast<float>(sm_scale_log2),
      q.stride(0),
      q.stride(1),
      kv.stride(0),
      o.stride(0),
      o.stride(1),
      uidx.stride(0));
}

}  // namespace sglang::sm90_sparse_mqa_wgmma
