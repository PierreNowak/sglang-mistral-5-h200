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
 * Cross-architecture (SM90 / SM100+) logical bit-plane union deduplication for
 * speculative verify Sparse-MQA (K=4 verify tokens per request).
 *
 * 1. `build_inv_page`: builds a shared `inv_page[phys_page] = logical_page`
 *    map once per forward step (well-defined under page-aligned radix prefix
 *    sharing; padded CUDA-graph requests pass `seq_lens[b] = 0` and return
 *    immediately without touching `inv_page`; physical page 0 stays `-1`).
 * 2. `union_bitplane`: maps each request's K*TOPK physical top-k slots to
 *    logical positions, marks 4 separate 1-bit planes in shared memory with
 *    odd plane stride `PS = NW | 1` (zero cross-token atomic contention,
 *    windowed over `win_max` positions for arbitrarily long contexts), and
 *    emits a sorted unique list of packed int32 `(phys_slot << 4) | mask_4bit`.
 */
#ifndef SGLANG_SPARSE_MQA_UNION_BITPLANE_CUH_
#define SGLANG_SPARSE_MQA_UNION_BITPLANE_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cub/block/block_scan.cuh>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_runtime.h>

namespace sglang {
namespace sparse_mqa_union_bitplane {

static constexpr int kPageSize = 64;
static constexpr int kPageShift = 6;
static constexpr int kPageMask = 63;
static constexpr int kMaxWinPositions = 131072;  // 4 * (4096 + 1) * 4 B = 65,552 B SMEM
static constexpr int kUnionThreads = 1024;
static constexpr int kMaxSmemBytes =
    ((4 * ((kMaxWinPositions >> 5) + 1) + 3) & ~3) * static_cast<int>(sizeof(uint32_t));

__global__ void build_inv_page_kernel(
    const int32_t* __restrict__ page_table,  // [B, pt_stride]
    int64_t pt_stride,
    int32_t max_pages,
    const int32_t* __restrict__ seq_lens,  // [B]
    int32_t* __restrict__ inv_page,        // [max_phys_pages]
    int32_t max_phys_pages) {
  const int b = blockIdx.x;
  const int L = seq_lens[b];
  if (L <= 0) return;
  int np = (L + kPageMask) >> kPageShift;
  if (np > max_pages) np = max_pages;
  const int32_t* pt = page_table + static_cast<int64_t>(b) * pt_stride;
  for (int j = threadIdx.x; j < np; j += blockDim.x) {
    const int pp = pt[j];
    // Physical page 0 is SGLang's reserved padding page; leave inv_page[0] = -1
    // so padding slots never alias real tokens.
    if (pp > 0 && pp < max_phys_pages) {
      inv_page[pp] = j;
    }
  }
}

template <int KTOK, int NT>
__global__ void __launch_bounds__(NT) union_bitplane_kernel(
    const int32_t* __restrict__ topk_phys,  // [B*KTOK, topk_stride], -1 invalid
    int64_t topk_stride,
    int32_t topk,
    const int32_t* __restrict__ topk_lens,  // [B*KTOK] or nullptr
    const int32_t* __restrict__ inv_page,   // [max_phys_pages]
    int32_t max_phys_pages,
    const int32_t* __restrict__ page_table,  // [B, pt_stride]
    int64_t pt_stride,
    int32_t max_pages,
    const int32_t* __restrict__ seq_lens,  // [B]
    int32_t* __restrict__ out_packed,      // [B, out_stride]
    int64_t out_stride,
    int32_t* __restrict__ out_count,  // [B]
    int32_t win_max) {
  static_assert(KTOK <= 4, "4-bit mask supports KTOK <= 4");
  constexpr int kMaxPer = (KTOK * 2048 + NT - 1) / NT;  // 8 for KTOK=4, TOPK<=2048, NT=1024

  using Scan = cub::BlockScan<int, NT>;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ int s_base;
  extern __shared__ __align__(16) uint32_t planes[];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int L = seq_lens[b];
  if (L <= 0) {
    if (tid == 0) out_count[b] = 0;
    return;
  }

  int np = (L + kPageMask) >> kPageShift;
  if (np > max_pages) np = max_pages;
  const int32_t* pt = page_table + static_cast<int64_t>(b) * pt_stride;
  int32_t* out = out_packed + static_cast<int64_t>(b) * out_stride;

  const int total_in = KTOK * topk;
  int pos[kMaxPer];
  int tok_of[kMaxPer];
#pragma unroll
  for (int i = 0; i < kMaxPer; ++i) {
    const int flat = i * NT + tid;
    if (flat < total_in) {
      const int t = flat / topk;
      const int k = flat - t * topk;
      tok_of[i] = t;
      const int k_lim = topk_lens ? min(topk, topk_lens[b * KTOK + t]) : topk;
      int p = -1;
      if (k < k_lim) {
        const int v = topk_phys[(static_cast<int64_t>(b) * KTOK + t) * topk_stride + k];
        if (v >= 0) {
          const int pp = v >> kPageShift;
          if (pp < max_phys_pages) {
            const int lp = inv_page[pp];
            if (lp >= 0 && lp < np) {
              p = (lp << kPageShift) | (v & kPageMask);
            }
          }
        }
      }
      pos[i] = p;
    } else {
      tok_of[i] = 0;
      pos[i] = -1;
    }
  }

  if (tid == 0) s_base = 0;
  __syncthreads();

  for (int base = 0; base < L; base += win_max) {
    const int rem = L - base;
    const int W = rem < win_max ? rem : win_max;
    const int NW = (W + 31) >> 5;
    const int PS = NW | 1;  // Odd plane stride avoids cross-plane bank conflicts.

    const int total_words = KTOK * PS;
    const int total_u4 = (total_words + 3) >> 2;
    uint4* p4 = reinterpret_cast<uint4*>(planes);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < total_u4; i += NT) {
      p4[i] = z4;
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kMaxPer; ++i) {
      const int p = pos[i];
      if (p >= base) {
        const int rel = p - base;
        if (rel < W) {
          atomicOr(&planes[tok_of[i] * PS + (rel >> 5)], 1u << (rel & 31));
        }
      }
    }
    __syncthreads();

    const int wpt = (NW + NT - 1) / NT;
    int w0 = tid * wpt;
    if (w0 > NW) w0 = NW;
    int w1 = w0 + wpt;
    if (w1 > NW) w1 = NW;

    int cnt = 0;
    for (int w = w0; w < w1; ++w) {
      uint32_t u = 0u;
#pragma unroll
      for (int t = 0; t < KTOK; ++t) {
        u |= planes[t * PS + w];
      }
      cnt += __popc(u);
    }

    int off = 0, tot = 0;
    Scan(scan_tmp).ExclusiveSum(cnt, off, tot);
    off += s_base;

    int last_lp = -1;
    int ppage = 0;
    for (int w = w0; w < w1; ++w) {
      uint32_t a[KTOK];
      uint32_t u = 0u;
#pragma unroll
      for (int t = 0; t < KTOK; ++t) {
        a[t] = planes[t * PS + w];
        u |= a[t];
      }
      while (u != 0u) {
        const int bit = __ffs(u) - 1;
        u &= u - 1u;
        const int p = base + (w << 5) + bit;
        const int lp = p >> kPageShift;
        if (lp != last_lp) {
          ppage = pt[lp];
          last_lp = lp;
        }
        int m = 0;
#pragma unroll
        for (int t = 0; t < KTOK; ++t) {
          m |= static_cast<int>((a[t] >> bit) & 1u) << t;
        }
        const int slot = (ppage << kPageShift) | (p & kPageMask);
        if (off < out_stride) {
          out[off++] = (slot << 4) | m;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      int next_base = s_base + tot;
      s_base = next_base < out_stride ? next_base : static_cast<int>(out_stride);
    }
    __syncthreads();
  }

  if (tid == 0) {
    out_count[b] = s_base;
  }
}

inline void configure_union_smem() {
  static bool configured[16] = {};
  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16 && !configured[dev]) {
    CHECK_CUDA(cudaFuncSetAttribute(
        union_bitplane_kernel<4, kUnionThreads>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmemBytes));
    configured[dev] = true;
  }
}

inline void
run_build_inv_page(tvm::ffi::TensorView page_table, tvm::ffi::TensorView seq_lens, tvm::ffi::TensorView inv_page) {
  CHECK_HOST(page_table.dtype().code == kDLInt && page_table.dtype().bits == 32) << "page_table must be int32";
  CHECK_HOST(seq_lens.dtype().code == kDLInt && seq_lens.dtype().bits == 32) << "seq_lens must be int32";
  CHECK_HOST(inv_page.dtype().code == kDLInt && inv_page.dtype().bits == 32) << "inv_page must be int32";
  CHECK_HOST(page_table.ndim() == 2 && page_table.stride(1) == 1) << "page_table must be 2D contiguous along dim 1";
  CHECK_HOST(seq_lens.ndim() == 1 && seq_lens.size(0) == page_table.size(0)) << "seq_lens must be 1D with length B";
  const int B = static_cast<int>(page_table.size(0));
  if (B <= 0) return;
  const int max_pages = static_cast<int>(page_table.size(1));
  const int64_t pt_stride = page_table.stride(0);
  const int max_phys_pages = static_cast<int>(inv_page.size(0));
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(page_table.device().device_type, page_table.device().device_id));
  build_inv_page_kernel<<<B, 256, 0, stream>>>(
      static_cast<const int32_t*>(page_table.data_ptr()),
      pt_stride,
      max_pages,
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      static_cast<int32_t*>(inv_page.data_ptr()),
      max_phys_pages);
  CHECK_CUDA(cudaGetLastError());
}

inline void run_union_bitplane_k4(
    tvm::ffi::TensorView topk_phys,
    tvm::ffi::TensorView topk_lens,
    tvm::ffi::TensorView inv_page,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView out_packed,
    tvm::ffi::TensorView out_count,
    int64_t win_max_in,
    bool has_topk_lens) {
  CHECK_HOST(topk_phys.dtype().code == kDLInt && topk_phys.dtype().bits == 32) << "topk_phys must be int32";
  CHECK_HOST(inv_page.dtype().code == kDLInt && inv_page.dtype().bits == 32) << "inv_page must be int32";
  CHECK_HOST(page_table.dtype().code == kDLInt && page_table.dtype().bits == 32) << "page_table must be int32";
  CHECK_HOST(seq_lens.dtype().code == kDLInt && seq_lens.dtype().bits == 32) << "seq_lens must be int32";
  CHECK_HOST(out_packed.dtype().code == kDLInt && out_packed.dtype().bits == 32) << "out_packed must be int32";
  CHECK_HOST(out_count.dtype().code == kDLInt && out_count.dtype().bits == 32) << "out_count must be int32";
  if (has_topk_lens) {
    CHECK_HOST(topk_lens.dtype().code == kDLInt && topk_lens.dtype().bits == 32) << "topk_lens must be int32";
  }
  const int B = static_cast<int>(page_table.size(0));
  if (B <= 0) return;
  CHECK_HOST(topk_phys.ndim() == 2 && topk_phys.stride(1) == 1) << "topk_phys must be 2D contiguous along dim 1";
  CHECK_HOST(page_table.ndim() == 2 && page_table.stride(1) == 1) << "page_table must be 2D contiguous along dim 1";
  CHECK_HOST(out_packed.ndim() == 2 && out_packed.stride(1) == 1) << "out_packed must be 2D contiguous along dim 1";
  CHECK_HOST(topk_phys.size(0) == 4 * B) << "topk_phys.size(0) must equal 4 * B";
  const int topk = static_cast<int>(topk_phys.size(1));
  CHECK_HOST(topk > 0 && topk <= 2048) << "topk must be in (0, 2048]";
  CHECK_HOST(out_packed.size(0) == B && out_packed.size(1) >= 4 * topk) << "out_packed must have shape [B, >= 4*topk]";
  CHECK_HOST(seq_lens.size(0) == B && out_count.size(0) == B) << "seq_lens and out_count must have length B";
  if (has_topk_lens) {
    CHECK_HOST(topk_lens.size(0) == 4 * B) << "topk_lens must have length 4 * B";
  }
  const int64_t topk_stride = topk_phys.stride(0);
  const int max_phys_pages = static_cast<int>(inv_page.size(0));
  const int max_pages = static_cast<int>(page_table.size(1));
  const int64_t pt_stride = page_table.stride(0);
  const int64_t out_stride = out_packed.stride(0);

  int win_max = static_cast<int>(win_max_in);
  if (win_max <= 0 || win_max > kMaxWinPositions) win_max = kMaxWinPositions;
  win_max = (win_max + 31) & ~31;
  const int nw_max = (win_max + 31) >> 5;
  const int ps_max = nw_max | 1;
  const int smem_bytes = ((4 * ps_max + 3) & ~3) * static_cast<int>(sizeof(uint32_t));

  configure_union_smem();

  const int32_t* tl_ptr = has_topk_lens ? static_cast<const int32_t*>(topk_lens.data_ptr()) : nullptr;
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(topk_phys.device().device_type, topk_phys.device().device_id));
  union_bitplane_kernel<4, kUnionThreads><<<B, kUnionThreads, smem_bytes, stream>>>(
      static_cast<const int32_t*>(topk_phys.data_ptr()),
      topk_stride,
      topk,
      tl_ptr,
      static_cast<const int32_t*>(inv_page.data_ptr()),
      max_phys_pages,
      static_cast<const int32_t*>(page_table.data_ptr()),
      pt_stride,
      max_pages,
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      static_cast<int32_t*>(out_packed.data_ptr()),
      out_stride,
      static_cast<int32_t*>(out_count.data_ptr()),
      win_max);
  CHECK_CUDA(cudaGetLastError());
}

static constexpr int kSegThreads = 1024;
static constexpr int kSegMaxWinPositions = 65536;  // 4 * (2048 + 1) * 4 B = 32,784 B SMEM
static constexpr int kSegMaxSmemBytes =
    ((4 * ((kSegMaxWinPositions >> 5) + 1) + 3) & ~3) * static_cast<int>(sizeof(uint32_t));

// Zero-bank-conflict warp-shuffle exclusive prefix sum for NT <= 1024 threads.
template <int NT>
__device__ __forceinline__ void
fast_block_exclusive_sum(int val, int tid, int* s_warp_totals, int& out_off, int& out_tot) {
  constexpr int kWarps = NT / 32;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int x = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
    if (lane >= off) x += y;
  }
  if (lane == 31) s_warp_totals[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int wt = (lane < kWarps) ? s_warp_totals[lane] : 0;
#pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      int y = __shfl_up_sync(0xFFFFFFFFu, wt, off);
      if (lane >= off) wt += y;
    }
    if (lane < kWarps) s_warp_totals[lane] = wt;
  }
  __syncthreads();
  const int warp_base = (warp > 0) ? s_warp_totals[warp - 1] : 0;
  out_off = warp_base + x - val;
  out_tot = s_warp_totals[kWarps - 1];
}

// Multi-CTA R-range bitplane union for K=4 verify tokens.
// Grid: (R, B), Block: 1024 threads (256 threads per verify token).
// Each CTA owns a disjoint page-aligned range [pos0, pos1) of request b and emits
// packed `(phys_slot << 4) | mask4` in strictly ascending logical position order into
// `out_packed[b, r, 0:out_count[b, r]]`.
template <int NT>
__global__ void __launch_bounds__(NT, 1) union_bitplane_k4_segmented_kernel(
    const int32_t* __restrict__ topk_phys,  // [B*4, topk_stride]
    int64_t topk_stride,
    int32_t topk,
    const int32_t* __restrict__ topk_lens,  // [B*4] or nullptr
    const int32_t* __restrict__ inv_page,   // [max_phys_pages]
    int32_t max_phys_pages,
    const int32_t* __restrict__ page_table,  // [B, pt_stride]
    int64_t pt_stride,
    int32_t max_pages,
    const int32_t* __restrict__ seq_lens,  // [B]
    int32_t* __restrict__ out_packed,      // [B, R, cap_r]
    int64_t out_seg_stride,
    int32_t* __restrict__ out_count,  // [B, R]
    int32_t num_segs,
    int32_t win_max) {
  static_assert(NT == 1024, "NT must be 1024 (256 threads per token)");
  constexpr int kThreadsPerTok = NT / 4;
  __shared__ int s_warp_totals[NT / 32];
  __shared__ int s_base;
  extern __shared__ __align__(16) uint32_t planes[];

  const int r = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;

  const int L = seq_lens[b];
  if (L <= 0) {
    if (tid == 0) out_count[b * num_segs + r] = 0;
    return;
  }

  int np = (L + kPageMask) >> kPageShift;
  if (np > max_pages) np = max_pages;
  const int pages_per_r = ((num_segs & (num_segs - 1)) == 0) ? ((np + num_segs - 1) >> (__ffs(num_segs) - 1))
                                                             : ((np + num_segs - 1) / num_segs);
  const int p0 = r * pages_per_r;
  if (p0 >= np) {
    if (tid == 0) out_count[b * num_segs + r] = 0;
    return;
  }
  const int p1 = min(p0 + pages_per_r, np);
  const int pos0 = p0 << kPageShift;
  const int pos1 = min(p1 << kPageShift, L);
  const int seg_len = pos1 - pos0;
  if (seg_len <= 0) {
    if (tid == 0) out_count[b * num_segs + r] = 0;
    return;
  }

  const int32_t* pt = page_table + static_cast<int64_t>(b) * pt_stride;
  int32_t* out = out_packed + (static_cast<int64_t>(b) * num_segs + r) * out_seg_stride;

  // 256 threads per token (t = 0..3): at most 8 elements = 2 int4 loads per thread.
  const int tok = tid >> 8;
  const int lane_t = tid & 255;
  const int k_lim = topk_lens ? min(topk, topk_lens[b * 4 + tok]) : topk;
  const int32_t* tp_row = topk_phys + (static_cast<int64_t>(b) * 4 + tok) * topk_stride;

  // Fast single-window path (covers up to R * 64K = 256K ctx for R=4).
  if (seg_len <= win_max) {
    const int NW = (seg_len + 31) >> 5;
    const int PS = NW | 1;

    // Issue global topk_phys + page_table loads BEFORE SMEM zeroing so DRAM latency
    // overlaps with SMEM stores and __syncthreads().
    constexpr int kMaxPerTok = 8;  // 2048 / 256
    int v_buf[kMaxPerTok];
    const bool can_vec4 = ((reinterpret_cast<uintptr_t>(tp_row) & 15u) == 0u) && ((k_lim & 3) == 0);
    if (can_vec4) {
      const int n4 = k_lim >> 2;
      const int4* tp4 = reinterpret_cast<const int4*>(tp_row);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx4 = i * kThreadsPerTok + lane_t;
        if (idx4 < n4) {
          const int4 qv = __ldg(&tp4[idx4]);
          v_buf[i * 4 + 0] = qv.x;
          v_buf[i * 4 + 1] = qv.y;
          v_buf[i * 4 + 2] = qv.z;
          v_buf[i * 4 + 3] = qv.w;
        } else {
          v_buf[i * 4 + 0] = -1;
          v_buf[i * 4 + 1] = -1;
          v_buf[i * 4 + 2] = -1;
          v_buf[i * 4 + 3] = -1;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kMaxPerTok; ++i) {
        const int k = i * kThreadsPerTok + lane_t;
        v_buf[i] = (k < k_lim) ? __ldg(&tp_row[k]) : -1;
      }
    }

    int ppage_fast = 0;
    if (NW <= NT && tid < NW) {
      ppage_fast = __ldg(&pt[p0 + (tid >> 1)]);
    }

    const int total_u4 = (4 * PS + 3) >> 2;
    uint4* p4 = reinterpret_cast<uint4*>(planes);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < total_u4; i += NT) {
      p4[i] = z4;
    }

    int lp_buf[kMaxPerTok];
#pragma unroll
    for (int i = 0; i < kMaxPerTok; ++i) {
      const int v = v_buf[i];
      const int pp = v >> kPageShift;
      lp_buf[i] = (v >= 0 && pp < max_phys_pages) ? __ldg(&inv_page[pp]) : -1;
    }

    __syncthreads();

    uint32_t* my_plane = planes + tok * PS;
    const uint32_t span_p = static_cast<uint32_t>(p1 - p0);
    const uint32_t seg_u = static_cast<uint32_t>(seg_len);
#pragma unroll
    for (int i = 0; i < kMaxPerTok; ++i) {
      const int lp = lp_buf[i];
      if (static_cast<uint32_t>(lp - p0) < span_p) {
        const uint32_t rel = static_cast<uint32_t>(((lp - p0) << kPageShift) | (v_buf[i] & kPageMask));
        if (rel < seg_u) {
          atomicOr(&my_plane[rel >> 5], 1u << (rel & 31));
        }
      }
    }
    __syncthreads();

    // Fast path for NW <= 1024 (covers seg_len <= 32768 -> 128K ctx at R=4):
    // Each thread owns at most 1 uint32 word (32 positions inside 1 logical page).
    if (NW <= NT) {
      uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, u = 0u;
      if (tid < NW) {
        a0 = planes[tid];
        a1 = planes[PS + tid];
        a2 = planes[2 * PS + tid];
        a3 = planes[3 * PS + tid];
        u = a0 | a1 | a2 | a3;
      }
      const int cnt = __popc(u);
      int off = 0, tot = 0;
      fast_block_exclusive_sum<NT>(cnt, tid, s_warp_totals, off, tot);

      const int slot_page = (ppage_fast << kPageShift) | ((tid & 1) << 5);
      while (u != 0u) {
        const int bit = __ffs(u) - 1;
        u &= u - 1u;
        const int m = static_cast<int>((a0 >> bit) & 1u) | (static_cast<int>((a1 >> bit) & 1u) << 1) |
                      (static_cast<int>((a2 >> bit) & 1u) << 2) | (static_cast<int>((a3 >> bit) & 1u) << 3);
        const int slot = slot_page | bit;
        if (off < out_seg_stride) {
          out[off++] = (slot << 4) | m;
        }
      }
      if (tid == 0) {
        out_count[b * num_segs + r] = tot < out_seg_stride ? tot : static_cast<int>(out_seg_stride);
      }
      return;
    }

    const int wpt = (NW + NT - 1) / NT;
    int w0 = tid * wpt;
    if (w0 > NW) w0 = NW;
    int w1 = min(w0 + wpt, NW);

    int cnt = 0;
    for (int w = w0; w < w1; ++w) {
      const uint32_t u = planes[w] | planes[PS + w] | planes[2 * PS + w] | planes[3 * PS + w];
      cnt += __popc(u);
    }

    int off = 0, tot = 0;
    fast_block_exclusive_sum<NT>(cnt, tid, s_warp_totals, off, tot);

    int last_lp = -1;
    int ppage = 0;
    for (int w = w0; w < w1; ++w) {
      const uint32_t a0 = planes[w];
      const uint32_t a1 = planes[PS + w];
      const uint32_t a2 = planes[2 * PS + w];
      const uint32_t a3 = planes[3 * PS + w];
      uint32_t u = a0 | a1 | a2 | a3;
      while (u != 0u) {
        const int bit = __ffs(u) - 1;
        u &= u - 1u;
        const int p = pos0 + (w << 5) + bit;
        const int lp = p >> kPageShift;
        if (lp != last_lp) {
          ppage = __ldg(&pt[lp]);
          last_lp = lp;
        }
        const int m = static_cast<int>((a0 >> bit) & 1u) | (static_cast<int>((a1 >> bit) & 1u) << 1) |
                      (static_cast<int>((a2 >> bit) & 1u) << 2) | (static_cast<int>((a3 >> bit) & 1u) << 3);
        const int slot = (ppage << kPageShift) | (p & kPageMask);
        if (off < out_seg_stride) {
          out[off++] = (slot << 4) | m;
        }
      }
    }
    if (tid == 0) {
      out_count[b * num_segs + r] = tot < out_seg_stride ? tot : static_cast<int>(out_seg_stride);
    }
    return;
  }

  // Multi-window fallback for extremely long contexts (> R * win_max).
  if (tid == 0) s_base = 0;
  __syncthreads();
  for (int base = pos0; base < pos1; base += win_max) {
    const int W = min(pos1 - base, win_max);
    const int NW = (W + 31) >> 5;
    const int PS = NW | 1;
    const int total_u4 = (4 * PS + 3) >> 2;
    uint4* p4 = reinterpret_cast<uint4*>(planes);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < total_u4; i += NT) {
      p4[i] = z4;
    }
    __syncthreads();

    uint32_t* my_plane = planes + tok * PS;
    for (int k = lane_t; k < k_lim; k += kThreadsPerTok) {
      const int v = tp_row[k];
      if (v >= 0) {
        const int pp = v >> kPageShift;
        if (pp < max_phys_pages) {
          const int lp = inv_page[pp];
          if (lp >= p0 && lp < p1) {
            const int p = (lp << kPageShift) | (v & kPageMask);
            const uint32_t rel = static_cast<uint32_t>(p - base);
            if (rel < static_cast<uint32_t>(W)) {
              atomicOr(&my_plane[rel >> 5], 1u << (rel & 31));
            }
          }
        }
      }
    }
    __syncthreads();

    const int wpt = (NW + NT - 1) / NT;
    int w0 = tid * wpt;
    if (w0 > NW) w0 = NW;
    int w1 = min(w0 + wpt, NW);

    int cnt = 0;
    for (int w = w0; w < w1; ++w) {
      cnt += __popc(planes[w] | planes[PS + w] | planes[2 * PS + w] | planes[3 * PS + w]);
    }
    int off = 0, tot = 0;
    fast_block_exclusive_sum<NT>(cnt, tid, s_warp_totals, off, tot);
    off += s_base;

    int last_lp = -1;
    int ppage = 0;
    for (int w = w0; w < w1; ++w) {
      const uint32_t a0 = planes[w];
      const uint32_t a1 = planes[PS + w];
      const uint32_t a2 = planes[2 * PS + w];
      const uint32_t a3 = planes[3 * PS + w];
      uint32_t u = a0 | a1 | a2 | a3;
      while (u != 0u) {
        const int bit = __ffs(u) - 1;
        u &= u - 1u;
        const int p = base + (w << 5) + bit;
        const int lp = p >> kPageShift;
        if (lp != last_lp) {
          ppage = __ldg(&pt[lp]);
          last_lp = lp;
        }
        const int m = static_cast<int>((a0 >> bit) & 1u) | (static_cast<int>((a1 >> bit) & 1u) << 1) |
                      (static_cast<int>((a2 >> bit) & 1u) << 2) | (static_cast<int>((a3 >> bit) & 1u) << 3);
        const int slot = (ppage << kPageShift) | (p & kPageMask);
        if (off < out_seg_stride) {
          out[off++] = (slot << 4) | m;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      int nb = s_base + tot;
      s_base = nb < out_seg_stride ? nb : static_cast<int>(out_seg_stride);
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_count[b * num_segs + r] = s_base;
  }
}

inline void configure_union_seg_smem() {
  static bool configured[16] = {};
  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16 && !configured[dev]) {
    CHECK_CUDA(cudaFuncSetAttribute(
        union_bitplane_k4_segmented_kernel<kSegThreads>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSegMaxSmemBytes));
    configured[dev] = true;
  }
}

inline void configure_all_union_smem() {
  configure_union_smem();
  configure_union_seg_smem();
}

inline void run_union_bitplane_k4_segmented(
    tvm::ffi::TensorView topk_phys,
    tvm::ffi::TensorView topk_lens,
    tvm::ffi::TensorView inv_page,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView out_packed,
    tvm::ffi::TensorView out_count,
    int64_t win_max_in,
    bool has_topk_lens) {
  CHECK_HOST(topk_phys.dtype().code == kDLInt && topk_phys.dtype().bits == 32) << "topk_phys must be int32";
  CHECK_HOST(
      inv_page.dtype().code == kDLInt && inv_page.dtype().bits == 32 && inv_page.ndim() == 1 &&
      inv_page.is_contiguous())
      << "inv_page must be 1D contiguous int32";
  CHECK_HOST(page_table.dtype().code == kDLInt && page_table.dtype().bits == 32) << "page_table must be int32";
  CHECK_HOST(
      seq_lens.dtype().code == kDLInt && seq_lens.dtype().bits == 32 && seq_lens.ndim() == 1 &&
      seq_lens.is_contiguous())
      << "seq_lens must be 1D contiguous int32";
  CHECK_HOST(out_packed.dtype().code == kDLInt && out_packed.dtype().bits == 32) << "out_packed must be int32";
  CHECK_HOST(out_count.dtype().code == kDLInt && out_count.dtype().bits == 32) << "out_count must be int32";
  CHECK_HOST(topk_phys.ndim() == 2 && topk_phys.stride(1) == 1) << "topk_phys must be 2D contiguous along dim 1";
  CHECK_HOST(page_table.ndim() == 2 && page_table.stride(1) == 1) << "page_table must be 2D contiguous along dim 1";
  CHECK_HOST(out_packed.ndim() == 3 && out_packed.is_contiguous()) << "out_packed must be contiguous 3D [B, R, cap_r]";
  CHECK_HOST(out_count.ndim() == 2 && out_count.is_contiguous()) << "out_count must be contiguous 2D [B, R]";
  const int B = static_cast<int>(page_table.size(0));
  const int R = static_cast<int>(out_packed.size(1));
  if (B <= 0 || R <= 0) return;
  CHECK_HOST(seq_lens.size(0) == B) << "seq_lens.size(0) must equal B";
  CHECK_HOST(out_packed.size(0) == B && out_count.size(0) == B && out_count.size(1) == R)
      << "out_packed/out_count shape mismatch";
  CHECK_HOST(topk_phys.size(0) == 4 * B) << "topk_phys.size(0) must equal 4 * B";
  if (has_topk_lens) {
    CHECK_HOST(
        topk_lens.dtype().code == kDLInt && topk_lens.dtype().bits == 32 && topk_lens.ndim() == 1 &&
        topk_lens.is_contiguous() && topk_lens.size(0) == 4 * B)
        << "topk_lens must be contiguous int32[4*B]";
  }
  const int topk = static_cast<int>(topk_phys.size(1));
  CHECK_HOST(topk > 0 && topk <= 2048) << "topk must be in (0, 2048]";

  int win_max = static_cast<int>(win_max_in);
  if (win_max <= 0 || win_max > kSegMaxWinPositions) win_max = kSegMaxWinPositions;
  win_max = (win_max + 31) & ~31;
  const int nw_max = (win_max + 31) >> 5;
  const int ps_max = nw_max | 1;
  const int smem_bytes = ((4 * ps_max + 3) & ~3) * static_cast<int>(sizeof(uint32_t));

  configure_union_seg_smem();

  const int32_t* tl_ptr = has_topk_lens ? static_cast<const int32_t*>(topk_lens.data_ptr()) : nullptr;
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(topk_phys.device().device_type, topk_phys.device().device_id));
  dim3 grid(R, B);
  union_bitplane_k4_segmented_kernel<kSegThreads><<<grid, kSegThreads, smem_bytes, stream>>>(
      static_cast<const int32_t*>(topk_phys.data_ptr()),
      topk_phys.stride(0),
      topk,
      tl_ptr,
      static_cast<const int32_t*>(inv_page.data_ptr()),
      static_cast<int32_t>(inv_page.size(0)),
      static_cast<const int32_t*>(page_table.data_ptr()),
      page_table.stride(0),
      static_cast<int32_t>(page_table.size(1)),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      static_cast<int32_t*>(out_packed.data_ptr()),
      out_packed.size(2),
      static_cast<int32_t*>(out_count.data_ptr()),
      R,
      win_max);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sparse_mqa_union_bitplane
}  // namespace sglang

#endif  // SGLANG_SPARSE_MQA_UNION_BITPLANE_CUH_
