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
 * SM90 Hopper fused Gated Delta Product (n=3, K=128, V=64, BT=64) intra-chunk
 * prefill kernel.
 *
 * Fuses three Triton launches into one 0-spill 4-CTA/SM Hopper kernel:
 *   1. Exact monotone log-decay cumsum over slot-0 alpha (single-warp scan).
 *   2. Lower-triangular WY system (I + A)^{-1}: WGMMA K@K^T + 4-warp register
 *      diagonal 16x16 inversion + 4-warp Tensor-Core TF32 m16n8k8 block merge.
 *   3. W = A^{-1} (K * beta * exp(g)) and U = A^{-1} (V * beta) via WGMMA
 *      with cp.async V prefetch and bank-conflict-free coalesced uint4 stores.
 */
#ifndef SGLANG_SM90_GDP_INTRA_CUH_
#define SGLANG_SM90_GDP_INTRA_CUH_

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

namespace sglang {
namespace sm90_gdp_intra {

using u32 = unsigned int;
using u64 = unsigned long long;
using i64 = long long;

static constexpr int kBT = 64;
static constexpr int kK = 128;
static constexpr int kV = 64;
static constexpr int kLDA = 68;
static constexpr int kLDT = 20;

__device__ __forceinline__ u32 smem_u32(const void* p) {
  return static_cast<u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int sw128_off(int r, int c8) {
  return (r * 8 + (c8 ^ (r & 7))) * 8;
}
__device__ __forceinline__ u64 desc_sw128(u32 smem_addr) {
  return static_cast<u64>((smem_addr & 0x3FFFFu) >> 4) | (static_cast<u64>(1u) << 16) |
         (static_cast<u64>(64u) << 32) | (static_cast<u64>(1u) << 62);
}
__device__ __forceinline__ void cp_async_cg_16(u32 smem_dst, const void* gmem_src, bool pred) {
  if (pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_dst), "l"(gmem_src) : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(smem_dst), "l"(gmem_src) : "memory");
  }
}

#define SGLANG_GDP_R4(c, a, i) c(a[i]), c(a[i + 1]), c(a[i + 2]), c(a[i + 3])
#define SGLANG_GDP_R16(c, a, i) \
  SGLANG_GDP_R4(c, a, i), SGLANG_GDP_R4(c, a, i + 4), SGLANG_GDP_R4(c, a, i + 8), SGLANG_GDP_R4(c, a, i + 12)
#define SGLANG_GDP_OPS32 \
  "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"

template <int TA, int TB>
__device__ __forceinline__ void wgmma_ss_m64n64k16_bf16(float (&d)[32], u64 da, u64 db, int acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %32, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" SGLANG_GDP_OPS32 "}, %33, %34, p, 1, 1, %35, %36;\n}\n"
      : SGLANG_GDP_R16("+f", d, 0), SGLANG_GDP_R16("+f", d, 16)
      : "r"(acc), "l"(da), "l"(db), "n"(TA), "n"(TB));
#endif
}

__device__ __forceinline__ u32 f2tf32(float x) {
  u32 r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float (&d)[4], const u32 (&a)[4], const u32 (&b)[2], const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]),
        "r"(a[1]),
        "r"(a[2]),
        "r"(a[3]),
        "r"(b[0]),
        "r"(b[1]),
        "f"(c[0]),
        "f"(c[1]),
        "f"(c[2]),
        "f"(c[3]));
}

__device__ __forceinline__ void warp_mm16_tc(
    const float* __restrict__ A,
    int ldA,
    const float* __restrict__ B,
    int ldB,
    float* __restrict__ C,
    int ldC,
    int lane,
    bool negate,
    bool accum) {
  const int g = lane >> 2;
  const int t = lane & 3;
  float d0[4] = {}, d1[4] = {};
#pragma unroll
  for (int k0 = 0; k0 < 16; k0 += 8) {
    u32 a[4];
    a[0] = f2tf32(A[g * ldA + k0 + t]);
    a[1] = f2tf32(A[(g + 8) * ldA + k0 + t]);
    a[2] = f2tf32(A[g * ldA + k0 + t + 4]);
    a[3] = f2tf32(A[(g + 8) * ldA + k0 + t + 4]);
    u32 b0[2], b1[2];
    b0[0] = f2tf32(B[(k0 + t) * ldB + g]);
    b0[1] = f2tf32(B[(k0 + t + 4) * ldB + g]);
    b1[0] = f2tf32(B[(k0 + t) * ldB + 8 + g]);
    b1[1] = f2tf32(B[(k0 + t + 4) * ldB + 8 + g]);
    mma_m16n8k8_tf32(d0, a, b0, d0);
    mma_m16n8k8_tf32(d1, a, b1, d1);
  }
  const float sgn = negate ? -1.0f : 1.0f;
  if (accum) {
    C[g * ldC + 2 * t] += sgn * d0[0];
    C[g * ldC + 2 * t + 1] += sgn * d0[1];
    C[(g + 8) * ldC + 2 * t] += sgn * d0[2];
    C[(g + 8) * ldC + 2 * t + 1] += sgn * d0[3];
    C[g * ldC + 8 + 2 * t] += sgn * d1[0];
    C[g * ldC + 8 + 2 * t + 1] += sgn * d1[1];
    C[(g + 8) * ldC + 8 + 2 * t] += sgn * d1[2];
    C[(g + 8) * ldC + 8 + 2 * t + 1] += sgn * d1[3];
  } else {
    C[g * ldC + 2 * t] = sgn * d0[0];
    C[g * ldC + 2 * t + 1] = sgn * d0[1];
    C[(g + 8) * ldC + 2 * t] = sgn * d0[2];
    C[(g + 8) * ldC + 2 * t + 1] = sgn * d0[3];
    C[g * ldC + 8 + 2 * t] = sgn * d1[0];
    C[g * ldC + 8 + 2 * t + 1] = sgn * d1[1];
    C[(g + 8) * ldC + 8 + 2 * t] = sgn * d1[2];
    C[(g + 8) * ldC + 8 + 2 * t + 1] = sgn * d1[3];
  }
}

struct SmemLayout {
  __align__(128) __nv_bfloat16 sK[2][64 * 64];  // 16 KB
  __align__(128) __nv_bfloat16 sV[64 * 64];     //  8 KB
  __align__(128) __nv_bfloat16 sAi[64 * 64];    //  8 KB
  union {
    struct {
      __align__(16) float sA[64 * kLDA];        // 17,408 B
      __align__(16) float sTmp[4][16 * kLDT];   //  5,120 B
    } solve;
    __align__(128) __nv_bfloat16 sOut[2][64 * 72];
  } u;
  __align__(16) float sG[64];
  __align__(16) float sB[64];
  __align__(16) float sBG[64];
};

__global__ __launch_bounds__(128, 4) void sm90_gdp_intra_n3_kernel(
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ alpha_ptr,
    const float* __restrict__ b_ptr,
    float* __restrict__ g_out_ptr,
    __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ u_ptr,
    const i64* __restrict__ cu_seqlens,
    const i64* __restrict__ chunk_indices,
    int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ char smem_raw[];
  SmemLayout& sm = *reinterpret_cast<SmemLayout*>(smem_raw);

  const int i_t = blockIdx.x;
  const int i_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const i64 i_n = chunk_indices[i_t * 2];
  const i64 i_c = chunk_indices[i_t * 2 + 1];
  const i64 bos = cu_seqlens[i_n];
  const i64 eos = cu_seqlens[i_n + 1];
  const int T_seq = static_cast<int>(eos - bos);
  const int c0 = static_cast<int>(i_c * kBT);
  const int L = ((c0 + kBT) < T_seq) ? kBT : (T_seq - c0);
  if (L <= 0) return;

  const i64 stride_k = static_cast<i64>(H) * kK;
  const i64 stride_v = static_cast<i64>(H) * kV;
  const __nv_bfloat16* kb = k_ptr + ((bos + c0) * H + i_h) * kK;
  const __nv_bfloat16* vb = v_ptr + ((bos + c0) * H + i_h) * kV;
  const float* bb = b_ptr + (bos + c0) * H + i_h;
  float* gob = g_out_ptr + (bos + c0) * H + i_h;

  // Group 0: async load K into sK
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 4;
    const int c16 = idx & 15;
    const u32 dst = smem_u32(&sm.sK[c16 >> 3][sw128_off(r, c16 & 7)]);
    cp_async_cg_16(dst, kb + static_cast<i64>(r) * stride_k + c16 * 8, r < L);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  // Group 1: async load V into sV (overlapped with Steps 1-3)
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3;
    const int c8 = idx & 7;
    const u32 dst = smem_u32(&sm.sV[sw128_off(r, c8)]);
    cp_async_cg_16(dst, vb + static_cast<i64>(r) * stride_v + c8 * 8, r < L);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  // Single-warp exact monotone log-decay cumsum over BT=64 (zero extra CTA barriers).
  if (warp == 0) {
    const int i0 = lane * 2;
    const int i1 = i0 + 1;
    auto load_la = [&](int idx) -> float {
      if (idx >= L) return 0.0f;
      const i64 ep = bos + c0 + idx;
      if ((ep % 3) != 0) return 0.0f;
      float a = alpha_ptr[(ep / 3) * static_cast<i64>(H) + i_h];
      a = fminf(fmaxf(a, 1e-38f), 1.0f);
      return logf(a);
    };
    const float la0 = load_la(i0);
    const float la1 = load_la(i1);
    const float pair_sum = la0 + la1;
    float p_inc = pair_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, p_inc, off);
      if (lane >= off) p_inc += prev;
    }
    const float p_exc = p_inc - pair_sum;
    float g0 = p_exc + la0;
    float g1 = fminf(p_inc, g0);
    float m_inc = g1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, m_inc, off);
      if (lane >= off) m_inc = fminf(m_inc, prev);
    }
    const float prev_m = __shfl_up_sync(0xffffffffu, m_inc, 1);
    if (lane > 0) g0 = fminf(g0, prev_m);
    g1 = fminf(g1, g0);

    const float b0 = (i0 < L) ? bb[static_cast<i64>(i0) * H] : 0.0f;
    const float b1 = (i1 < L) ? bb[static_cast<i64>(i1) * H] : 0.0f;
    sm.sG[i0] = g0;
    sm.sG[i1] = g1;
    sm.sB[i0] = b0;
    sm.sB[i1] = b1;
    sm.sBG[i0] = b0 * __expf(g0);
    sm.sBG[i1] = b1 * __expf(g1);
    if (i0 < L) gob[static_cast<i64>(i0) * H] = g0;
    if (i1 < L) gob[static_cast<i64>(i1) * H] = g1;
  }

  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncthreads();

  const int r0 = warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;
  const int col0 = (lane & 3) * 2;
  const u32 bK0 = smem_u32(sm.sK[0]);
  const u32 bK1 = smem_u32(sm.sK[1]);

  // 1) K @ K^T via WGMMA
  {
    float s[32] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wgmma_ss_m64n64k16_bf16<0, 0>(s, desc_sw128(bK0 + k * 32), desc_sw128(bK0 + k * 32), k == 0 ? 0 : 1);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wgmma_ss_m64n64k16_bf16<0, 0>(s, desc_sw128(bK1 + k * 32), desc_sw128(bK1 + k * 32), 1);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

    const float b_r0 = sm.sB[r0], g_r0 = sm.sG[r0];
    const float b_r1 = sm.sB[r1], g_r1 = sm.sG[r1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int cA = j * 8 + col0;
      const int cB = cA + 1;
      const float gA = sm.sG[cA], gB = sm.sG[cB];
      const float d0A = g_r0 - gA, d0B = g_r0 - gB, d1A = g_r1 - gA, d1B = g_r1 - gB;
      sm.u.solve.sA[r0 * kLDA + cA] = (r0 > cA && r0 < L && d0A <= 0.0f) ? (s[j * 4 + 0] * b_r0 * __expf(d0A)) : 0.0f;
      sm.u.solve.sA[r0 * kLDA + cB] = (r0 > cB && r0 < L && d0B <= 0.0f) ? (s[j * 4 + 1] * b_r0 * __expf(d0B)) : 0.0f;
      sm.u.solve.sA[r1 * kLDA + cA] = (r1 > cA && r1 < L && d1A <= 0.0f) ? (s[j * 4 + 2] * b_r1 * __expf(d1A)) : 0.0f;
      sm.u.solve.sA[r1 * kLDA + cB] = (r1 > cB && r1 < L && d1B <= 0.0f) ? (s[j * 4 + 3] * b_r1 * __expf(d1B)) : 0.0f;
    }
  }
  __syncthreads();

  // 2) 4 warps solve 4 diagonal 16x16 blocks in parallel (100% registers, 0 spills).
  {
    const int blk0 = warp * 16;
    if (lane < 16) {
      float ai_col[16];
#pragma unroll
      for (int k_init = 0; k_init < 16; ++k_init) {
        ai_col[k_init] = (k_init == lane) ? 1.0f : 0.0f;
      }
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        const float a_ij = sm.u.solve.sA[(blk0 + i) * kLDA + (blk0 + lane)];
        float acc = (lane < i) ? -a_ij : 0.0f;
#pragma unroll
        for (int m = 0; m < i; ++m) {
          const float a_im = __shfl_sync(0x0000ffffu, a_ij, m);
          if (lane < m) acc = fmaf(-a_im, ai_col[m], acc);
        }
        if (lane < i) ai_col[i] = acc;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        sm.u.solve.sA[(blk0 + i) * kLDA + (blk0 + lane)] = ai_col[i];
      }
    }
  }
  __syncthreads();

  // 3) Parallel 4-warp Tensor-Core TF32 block merge.
  if (warp < 3) {
    const int b = warp + 1;
    warp_mm16_tc(
        &sm.u.solve.sA[b * 16 * kLDA + b * 16],
        kLDA,
        &sm.u.solve.sA[b * 16 * kLDA + (b - 1) * 16],
        kLDA,
        sm.u.solve.sTmp[warp],
        kLDT,
        lane,
        true,
        false);
  } else {
    warp_mm16_tc(
        &sm.u.solve.sA[32 * kLDA + 32],
        kLDA,
        &sm.u.solve.sA[32 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[0 * kLDA + 16],
        kLDA,
        lane,
        true,
        false);
  }
  __syncthreads();

  if (warp < 3) {
    const int b = warp + 1;
    warp_mm16_tc(
        sm.u.solve.sTmp[warp],
        kLDT,
        &sm.u.solve.sA[(b - 1) * 16 * kLDA + (b - 1) * 16],
        kLDA,
        &sm.u.solve.sA[b * 16 * kLDA + (b - 1) * 16],
        kLDA,
        lane,
        false,
        false);
  } else {
    warp_mm16_tc(
        &sm.u.solve.sA[48 * kLDA + 48],
        kLDA,
        &sm.u.solve.sA[48 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[0 * kLDA + 32],
        kLDA,
        lane,
        true,
        false);
  }
  __syncthreads();

  if (warp == 0) {
    warp_mm16_tc(
        &sm.u.solve.sA[48 * kLDA + 48],
        kLDA,
        &sm.u.solve.sA[48 * kLDA + 16],
        kLDA,
        sm.u.solve.sTmp[0],
        kLDT,
        lane,
        true,
        false);
  } else if (warp == 1) {
    warp_mm16_tc(
        &sm.u.solve.sA[0 * kLDA + 16],
        kLDA,
        &sm.u.solve.sA[0 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[32 * kLDA + 0],
        kLDA,
        lane,
        false,
        false);
    warp_mm16_tc(
        sm.u.solve.sTmp[1],
        kLDT,
        &sm.u.solve.sA[16 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[32 * kLDA + 0],
        kLDA,
        lane,
        false,
        true);
  } else if (warp == 2) {
    warp_mm16_tc(
        sm.u.solve.sTmp[2],
        kLDT,
        &sm.u.solve.sA[32 * kLDA + 16],
        kLDA,
        sm.u.solve.sTmp[3],
        kLDT,
        lane,
        false,
        false);
  } else {
    warp_mm16_tc(
        &sm.u.solve.sA[0 * kLDA + 32],
        kLDA,
        &sm.u.solve.sA[0 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[48 * kLDA + 0],
        kLDA,
        lane,
        false,
        false);
  }
  __syncthreads();

  if (warp == 0) {
    warp_mm16_tc(
        sm.u.solve.sTmp[0],
        kLDT,
        &sm.u.solve.sA[16 * kLDA + 16],
        kLDA,
        &sm.u.solve.sA[48 * kLDA + 16],
        kLDA,
        lane,
        false,
        false);
    const int g = lane >> 2, t = lane & 3;
    sm.u.solve.sA[(48 + g) * kLDA + 16 + 2 * t] += sm.u.solve.sTmp[3][g * kLDT + 2 * t];
    sm.u.solve.sA[(48 + g) * kLDA + 16 + 2 * t + 1] += sm.u.solve.sTmp[3][g * kLDT + 2 * t + 1];
    sm.u.solve.sA[(48 + g + 8) * kLDA + 16 + 2 * t] += sm.u.solve.sTmp[3][(g + 8) * kLDT + 2 * t];
    sm.u.solve.sA[(48 + g + 8) * kLDA + 16 + 2 * t + 1] += sm.u.solve.sTmp[3][(g + 8) * kLDT + 2 * t + 1];
    sm.u.solve.sA[(48 + g) * kLDA + 24 + 2 * t] += sm.u.solve.sTmp[3][g * kLDT + 8 + 2 * t];
    sm.u.solve.sA[(48 + g) * kLDA + 24 + 2 * t + 1] += sm.u.solve.sTmp[3][g * kLDT + 8 + 2 * t + 1];
    sm.u.solve.sA[(48 + g + 8) * kLDA + 24 + 2 * t] += sm.u.solve.sTmp[3][(g + 8) * kLDT + 8 + 2 * t];
    sm.u.solve.sA[(48 + g + 8) * kLDA + 24 + 2 * t + 1] += sm.u.solve.sTmp[3][(g + 8) * kLDT + 8 + 2 * t + 1];
  } else if (warp == 1) {
    warp_mm16_tc(
        sm.u.solve.sTmp[0],
        kLDT,
        &sm.u.solve.sA[16 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[48 * kLDA + 0],
        kLDA,
        lane,
        false,
        true);
    warp_mm16_tc(
        sm.u.solve.sTmp[2],
        kLDT,
        &sm.u.solve.sA[32 * kLDA + 0],
        kLDA,
        &sm.u.solve.sA[48 * kLDA + 0],
        kLDA,
        lane,
        false,
        true);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  // 4) Pack sAi, scale sV*beta, scale sK*b*exp(g).
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3;
    const int c8 = idx & 7;
    const int sw = sw128_off(r, c8);

    const float4 a0 = *reinterpret_cast<const float4*>(&sm.u.solve.sA[r * kLDA + c8 * 8]);
    const float4 a1 = *reinterpret_cast<const float4*>(&sm.u.solve.sA[r * kLDA + c8 * 8 + 4]);
    const int c = c8 * 8;
    __nv_bfloat162 ai_b[4];
    ai_b[0] = __floats2bfloat162_rn((r >= c && r < L) ? a0.x : 0.0f, (r >= c + 1 && r < L) ? a0.y : 0.0f);
    ai_b[1] = __floats2bfloat162_rn((r >= c + 2 && r < L) ? a0.z : 0.0f, (r >= c + 3 && r < L) ? a0.w : 0.0f);
    ai_b[2] = __floats2bfloat162_rn((r >= c + 4 && r < L) ? a1.x : 0.0f, (r >= c + 5 && r < L) ? a1.y : 0.0f);
    ai_b[3] = __floats2bfloat162_rn((r >= c + 6 && r < L) ? a1.z : 0.0f, (r >= c + 7 && r < L) ? a1.w : 0.0f);
    *reinterpret_cast<uint4*>(&sm.sAi[sw]) = *reinterpret_cast<uint4*>(ai_b);

    const float br = sm.sB[r];
    const float bgr = sm.sBG[r];
    {
      uint4 vraw = *reinterpret_cast<const uint4*>(&sm.sV[sw]);
      __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&vraw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(vp[j]);
        vp[j] = __floats2bfloat162_rn(f.x * br, f.y * br);
      }
      *reinterpret_cast<uint4*>(&sm.sV[sw]) = vraw;
    }
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      uint4 kraw = *reinterpret_cast<const uint4*>(&sm.sK[dt][sw]);
      __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(&kraw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(kp[j]);
        kp[j] = __floats2bfloat162_rn(f.x * bgr, f.y * bgr);
      }
      *reinterpret_cast<uint4*>(&sm.sK[dt][sw]) = kraw;
    }
  }
  __syncthreads();

  const u32 bAi = smem_u32(sm.sAi);
  const u32 bV = smem_u32(sm.sV);
  __nv_bfloat16* wb = w_ptr + ((bos + c0) * H + i_h) * kK;
  __nv_bfloat16* ub = u_ptr + ((bos + c0) * H + i_h) * kV;

  // 5a) W = sAi @ sK_scaled -> bank-free staging -> coalesced uint4 store.
  {
    float w0[32] = {}, w1[32] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const u64 dA = desc_sw128(bAi + k * 32);
      wgmma_ss_m64n64k16_bf16<0, 1>(w0, dA, desc_sw128(bK0 + k * 2048), k == 0 ? 0 : 1);
      wgmma_ss_m64n64k16_bf16<0, 1>(w1, dA, desc_sw128(bK1 + k * 2048), k == 0 ? 0 : 1);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = j * 8 + col0;
      *reinterpret_cast<__nv_bfloat162*>(&sm.u.sOut[0][r0 * 72 + c]) =
          __floats2bfloat162_rn(w0[j * 4 + 0], w0[j * 4 + 1]);
      *reinterpret_cast<__nv_bfloat162*>(&sm.u.sOut[0][r1 * 72 + c]) =
          __floats2bfloat162_rn(w0[j * 4 + 2], w0[j * 4 + 3]);
      *reinterpret_cast<__nv_bfloat162*>(&sm.u.sOut[1][r0 * 72 + c]) =
          __floats2bfloat162_rn(w1[j * 4 + 0], w1[j * 4 + 1]);
      *reinterpret_cast<__nv_bfloat162*>(&sm.u.sOut[1][r1 * 72 + c]) =
          __floats2bfloat162_rn(w1[j * 4 + 2], w1[j * 4 + 3]);
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3;
    const int c8 = idx & 7;
    if (r < L) {
      *reinterpret_cast<uint4*>(wb + static_cast<i64>(r) * stride_k + c8 * 8) =
          *reinterpret_cast<const uint4*>(&sm.u.sOut[0][r * 72 + c8 * 8]);
      *reinterpret_cast<uint4*>(wb + static_cast<i64>(r) * stride_k + 64 + c8 * 8) =
          *reinterpret_cast<const uint4*>(&sm.u.sOut[1][r * 72 + c8 * 8]);
    }
  }

  // 5b) U = sAi @ sV_scaled -> bank-free staging -> coalesced uint4 store.
  {
    float u0[32] = {};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wgmma_ss_m64n64k16_bf16<0, 1>(u0, desc_sw128(bAi + k * 32), desc_sw128(bV + k * 2048), k == 0 ? 0 : 1);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = j * 8 + col0;
      *reinterpret_cast<__nv_bfloat162*>(&sm.u.sOut[0][r0 * 72 + c]) =
          __floats2bfloat162_rn(u0[j * 4 + 0], u0[j * 4 + 1]);
      *reinterpret_cast<__nv_bfloat162*>(&sm.u.sOut[0][r1 * 72 + c]) =
          __floats2bfloat162_rn(u0[j * 4 + 2], u0[j * 4 + 3]);
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3;
    const int c8 = idx & 7;
    if (r < L) {
      *reinterpret_cast<uint4*>(ub + static_cast<i64>(r) * stride_v + c8 * 8) =
          *reinterpret_cast<const uint4*>(&sm.u.sOut[0][r * 72 + c8 * 8]);
    }
  }
#endif
}

inline void run_intra_n3(
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView alpha,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView g_out,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView u,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_indices) {
  const int NT = static_cast<int>(chunk_indices.size(0));
  const int H = static_cast<int>(k.size(1));
  if (NT <= 0) return;
  cudaStream_t st = static_cast<cudaStream_t>(TVMFFIEnvGetStream(k.device().device_type, k.device().device_id));
  static bool smem_set = false;
  const size_t smem_bytes = (sizeof(SmemLayout) + 1023u) & ~1023u;
  if (!smem_set) {
    cudaFuncSetAttribute(sm90_gdp_intra_n3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    smem_set = true;
  }
  dim3 grid(NT, H);
  sm90_gdp_intra_n3_kernel<<<grid, 128, smem_bytes, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
      reinterpret_cast<const float*>(alpha.data_ptr()),
      reinterpret_cast<const float*>(b.data_ptr()),
      reinterpret_cast<float*>(g_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(w.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(u.data_ptr()),
      reinterpret_cast<const i64*>(cu_seqlens.data_ptr()),
      reinterpret_cast<const i64*>(chunk_indices.data_ptr()),
      H);
}

#undef SGLANG_GDP_R4
#undef SGLANG_GDP_R16
#undef SGLANG_GDP_OPS32

}  // namespace sm90_gdp_intra
}  // namespace sglang

#endif  // SGLANG_SM90_GDP_INTRA_CUH_
