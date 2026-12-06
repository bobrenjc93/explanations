"""Kernels for the small products and the cached attention of a decoding step, and the Inductor graph passes that
swap them in.

A decoding step of a language model with a static key-value cache multiplies a few rows (the batch) with large
weights, layer after layer. cuBLAS and cuDNN are built for large products: at 8 rows each launch is a few
microseconds of fixed latency, and the model's own code copies the cache before it attends to it. This module
has, for any model with such layers:

Operators (namespace `small_batch`; each has a kernel for bfloat16 on CUDA and a reference in PyTorch operators
that runs wherever the kernel does not cover: another dtype or device, sizes the kernel is not laid out for):
  linear, linear2, linear3   x @ W.T for one, two or three weights of the same x, in ONE launch of a tensor-core
                             kernel (mma.sync m16n8k16 on bfloat16, float32 sums): a block is 16 output columns,
                             a warp 128 inner positions, every load is asked for before the first product.
  swiglu                     silu(x @ G.T) * (x @ U.T) in one launch.
  linear_add_norm            h = residual + x @ W.T, and with it what the RMS norm of h needs: z = weight * h and
                             partial sums of h * h. (`_advance` forms also add a constant to a 0-dim int64 tensor.)
  scaled_linear/2/3, scaled_swiglu
                             the products of the NORMALIZED rows, from z and the partial sums: the norm's per-row
                             scale rsqrt(mean(h * h) + eps) commutes with the product, so it is applied to the
                             sums (not rounded between scale and weight, where the operators one after the other
                             round to bfloat16).
  grouped_attention          scaled dot product attention of one query row per head on keys and values that have
                             FEWER heads (grouped-query attention), read where they are.
  attention_step             the whole attention of a decode step over a static cache in one launch: RMS norm and
                             rotary embedding of the query and of the new key, the new key and value rows written
                             into the cache in place, the attention. With reusable.undo_log recording, the launch
                             also stores the rows it overwrites (so that it can be taken back exactly).

Passes (CustomGraphPass, for torch._inductor.config.post_grad_custom_pre_pass; `passes()` is all of them in order):
  GroupedAttentionPass, AttentionStepPass, SmallBatchLinearPass, NormResidualPass, CounterAdvancePass.
Each pass matches a structure of ATen operators in the graph AOTAutograd hands to Inductor and replaces it only
where the operator computes the same thing; a graph without the structure is left as it is.
"""
import math
import operator
import threading

import torch
import torch.nn.functional as F
from torch import Tensor
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

from . import undo_log

# ---------------------------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------------------------

_COMMON = r"""
typedef unsigned short u16;
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((unsigned)h) << 16); }
// round to nearest even, as c10::BFloat16 does
__device__ __forceinline__ u16 f2bf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)0x7fc0;
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
"""

# One block: 16 output columns (a lane) of one weight (NW == 1; blockIdx.x counts the lanes of up to three weights)
# or of the gated pair (NW == 2: warps 0..WARPS-1 the gate's weight, the others the second). A warp: 128 inner
# positions; a thread: 32 of them for two output columns (8 loads of 16 bytes) and for one row of x (4 loads).
# mma.sync m16n8k16: A = 16 columns x 16 positions of W, B = 16 positions x 8 rows of x, D = 16 columns x 8 rows.
# Which inner position sits where in a tile does not matter (a sum), only that A and B agree: a thread's 32
# positions are 16 pairs, tile j takes pairs 2j and 2j+1.
_PROD = _COMMON + r"""
#define WARPS @WARPS@
#define NW @NW@
#define RED @RED@
#define SCALED @SCALED@
#define NS ((2 * WARPS + 3) / 4)
#define MMA(a0, a1, a2, a3, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3)); \
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;

extern "C" __global__ void sb_prod(
    const u16* __restrict__ x, const u16* __restrict__ w0, const u16* __restrict__ w1, const u16* __restrict__ w2,
    u16* __restrict__ y0, u16* __restrict__ y1, u16* __restrict__ y2,
    const float* __restrict__ sums, const u16* __restrict__ resid, const u16* __restrict__ normw,
    u16* __restrict__ z, float* __restrict__ sums_out, long long* pos,
    int B, int K, int n0, int n1, int n2, int flags, int adv, double eps_, int zero)
{
    __shared__ float sm[NW * WARPS * 128];
    __shared__ float ss[8];
    const int tx = threadIdx.x, warp = tx >> 5, t = tx & 31, g = t >> 2, tig = t & 3;
    const int tile = blockIdx.y;
    int l = blockIdx.x;
#if NW == 1
    const u16* w = w0; u16* y = y0; int nl = n0;
    if (l >= n0 + n1) { l -= n0 + n1; w = w2; y = y2; nl = n2; }
    else if (l >= n0) { l -= n0; w = w1; y = y1; nl = n1; }
    const int seg = warp;
#else
    const u16* w = warp < WARPS ? w0 : w1; u16* y = y0; const int nl = n0;
    const int seg = warp < WARPS ? warp : warp - WARPS;
#endif
    const int N = nl * 16;
    const size_t off = (size_t)seg * 128 + tig * 32;
    const uint4* pa = (const uint4*)(w + (size_t)(l * 16 + g) * K + off);
    const uint4* pb = (const uint4*)(w + (size_t)(l * 16 + g + 8) * K + off);
    const int row = tile * 8 + g;
    // every load of this thread is asked for here, before the first product
    uint4 A0 = pa[0], A1 = pa[1], A2 = pa[2], A3 = pa[3];
    uint4 B0 = pb[0], B1 = pb[1], B2 = pb[2], B3 = pb[3];
    uint4 X0, X1, X2, X3;
    if (row < B) {
        const uint4* px = (const uint4*)(x + (size_t)row * K + off);
        X0 = px[0]; X1 = px[1]; X2 = px[2]; X3 = px[3];
    } else {
        X0.x = X0.y = X0.z = X0.w = 0u; X1 = X0; X2 = X0; X3 = X0;
    }
    // the first product waits for every load of the weight (the compiler would otherwise move each load down to
    // its product, and the products would wait for memory one after the other: measured, 1.4 us a layer); of x
    // only the first load is held to that: x is in the cache, and its other loads at their products measured
    // 1 us a layer less than all of them in front
    unsigned dep = A0.x ^ A1.x ^ A2.x ^ A3.x ^ B0.x ^ B1.x ^ B2.x ^ B3.x ^ X0.x;
    // What is read behind the products is touched now, so that it is in the cache by then (held in no register:
    // a block's registers limit how many blocks run at a time).
#if SCALED
    // a scaled product: warp 0 adds the partial sums of squares of its rows up behind the products
    const bool scaled = warp == 0;
    const int sn = t & 7, sj = t >> 3;
    const bool has_s = scaled && tile * 8 + sn < B;
    const float4* ps = (const float4*)(sums + (size_t)(tile * 8 + sn) * (K / 16));
    if (has_s) {
        for (int i = 0; i < NS; i++) {
            const int c = sj + 4 * i;
            if (c < 2 * WARPS) dep ^= __float_as_uint(ps[c].x);
        }
    }
#endif
#if NW == 1
    if ((flags & 6) && warp < RED) {
        for (int i = warp; i < 4; i += RED) {
            const int m = g + ((i & 2) ? 8 : 0), r = tile * 8 + 2 * tig + (i & 1);
            if (r < B) {
                if (flags & 2) dep ^= (unsigned)resid[(size_t)r * N + l * 16 + m];
                if (flags & 4) dep ^= (unsigned)normw[l * 16 + m];
            }
        }
    }
#endif
    dep &= (unsigned)zero;
    float c0 = __uint_as_float(dep), c1 = c0, c2 = c0, c3 = c0, d0, d1, d2, d3;
    MMA(A0.x, B0.x, A0.y, B0.y, X0.x, X0.y)
    MMA(A0.z, B0.z, A0.w, B0.w, X0.z, X0.w)
    MMA(A1.x, B1.x, A1.y, B1.y, X1.x, X1.y)
    MMA(A1.z, B1.z, A1.w, B1.w, X1.z, X1.w)
    MMA(A2.x, B2.x, A2.y, B2.y, X2.x, X2.y)
    MMA(A2.z, B2.z, A2.w, B2.w, X2.z, X2.w)
    MMA(A3.x, B3.x, A3.y, B3.y, X3.x, X3.y)
    MMA(A3.z, B3.z, A3.w, B3.w, X3.z, X3.w)
    float* mine = sm + (warp * 32 + t) * 4;
    mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
#if SCALED
    if (scaled) {
        float sacc = 0.f;
        if (has_s) {
            for (int i = 0; i < NS; i++) {
                const int c = sj + 4 * i;
                if (c < 2 * WARPS) { const float4 S = ps[c]; sacc += (S.x + S.y) + (S.z + S.w); }
            }
        }
        sacc += __shfl_xor_sync(0xffffffffu, sacc, 8);
        sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
        if (t < 8) ss[t] = rsqrtf(sacc / (float)K + (float)eps_);
    }
#endif
    __syncthreads();
    if ((flags & 8) && blockIdx.x == 0 && blockIdx.y == 0 && tx == 0) *pos += (long long)adv;
    if (warp >= RED) return;
    float sq0 = 0.f, sq1 = 0.f;
    // The partial sums of an output are added up in four chains, and a thread's outputs side by side: one chain
    // after the other is the longest wait of the kernel behind the memory.
    float va[4 / RED][4];
#if NW == 2
    float ua[4 / RED][4];
#endif
    for (int j = 0; j < 4 / RED; j++)
        for (int q = 0; q < 4; q++) {
            va[j][q] = 0.f;
#if NW == 2
            ua[j][q] = 0.f;
#endif
        }
    for (int ws = 0; ws < WARPS; ws++)
        for (int j = 0; j < 4 / RED; j++) {
            va[j][ws & 3] += sm[(ws * 32 + t) * 4 + warp + j * RED];
#if NW == 2
            ua[j][ws & 3] += sm[((ws + WARPS) * 32 + t) * 4 + warp + j * RED];
#endif
        }
    for (int j = 0; j < 4 / RED; j++) {
        const int i = warp + j * RED;
        const int m = g + ((i & 2) ? 8 : 0), n = 2 * tig + (i & 1), r = tile * 8 + n;
        float v = (va[j][0] + va[j][1]) + (va[j][2] + va[j][3]);
#if NW == 2
        float u = (ua[j][0] + ua[j][1]) + (ua[j][2] + ua[j][3]);
#endif
        if (r >= B) continue;
#if SCALED
        v *= ss[n];
#if NW == 2
        u *= ss[n];
#endif
#endif
        const size_t at = (size_t)r * N + l * 16 + m;
#if NW == 2
        const float gf = bf2f(f2bf(v));
        const float act = bf2f(f2bf(gf / (1.0f + expf(-gf))));
        y[at] = f2bf(act * bf2f(f2bf(u)));
#else
        u16 hb = f2bf(v);
        if (flags & 2) hb = f2bf(bf2f(resid[at]) + bf2f(hb));
        y[at] = hb;
        if (flags & 4) {
            const float hf = bf2f(hb);
            z[at] = f2bf(bf2f(normw[l * 16 + m]) * hf);
            if (i & 1) sq1 += hf * hf; else sq0 += hf * hf;
        }
#endif
    }
#if NW == 1
    if (flags & 4) {
        // the squares of this lane's 16 columns, per row: the threads of one row differ in g
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, 4); sq0 += __shfl_xor_sync(0xffffffffu, sq0, 8); sq0 += __shfl_xor_sync(0xffffffffu, sq0, 16);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, 4); sq1 += __shfl_xor_sync(0xffffffffu, sq1, 8); sq1 += __shfl_xor_sync(0xffffffffu, sq1, 16);
        if (t < 4) {
#if RED == 1
            if (tile * 8 + 2 * tig < B) sums_out[(size_t)(tile * 8 + 2 * tig) * nl + l] = sq0;
            if (tile * 8 + 2 * tig + 1 < B) sums_out[(size_t)(tile * 8 + 2 * tig + 1) * nl + l] = sq1;
#else
            const int r = tile * 8 + 2 * tig + warp;
            if (r < B) sums_out[(size_t)r * nl + l] = warp ? sq1 : sq0;
#endif
        }
    }
#endif
}
"""

# One block: one head of one sequence; 512 threads: thread = (row group rg of 32, chunk c of 8 dims), and reads rows
# rg, rg + 32, ... of its head's keys and values (PASSES of them, 16 bytes each), all asked for at the start.
_ATTN = _COMMON + r"""
#define PASSES @PASSES@
#define D 128
extern "C" __global__ void sb_attn(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ qw, const u16* __restrict__ kw, const u16* __restrict__ cs, const u16* __restrict__ sn,
    u16* keys, u16* vals, const u16* __restrict__ mask, const long long* __restrict__ pos,
    u16* __restrict__ saved, long long* __restrict__ saved_pos, u16* __restrict__ out,
    int B, int H, int G, int cs_b, int mask_b, int flags, double scale_, double eps_q, double eps_k)
{
    __shared__ float qs[D], ks[D], vs[D], sc[PASSES * 32], pw[PASSES * 32];
    __shared__ float part[32 * D];
    const int tx = threadIdx.x, h = blockIdx.x, b = blockIdx.y, HK = H / G, hk = h / G;
    const int rg = tx >> 4, c = tx & 15, L = PASSES * 32;
    const int p = (flags & 1) ? (int)(*pos) : -1;
    const bool inside = p >= 0 && p < L;
    u16* kb = keys + ((size_t)(b * HK + hk) * L) * D;
    u16* vb = vals + ((size_t)(b * HK + hk) * L) * D;
    uint4 KR[PASSES], VR[PASSES];
    for (int i = 0; i < PASSES; i++) {
        KR[i] = *(const uint4*)(kb + (size_t)(rg + 32 * i) * D + c * 8);
        VR[i] = *(const uint4*)(vb + (size_t)(rg + 32 * i) * D + c * 8);
    }
    const u16* mrow = mask + (size_t)(mask_b ? b : 0) * L;
    float madd[PASSES];
    for (int i = 0; i < PASSES; i++) madd[i] = bf2f(mrow[rg + 32 * i]);
    if (flags & 1) {
        const int role = tx >> 7, d = tx & 127, lane = tx & 31, wq = (tx >> 5) & 3;
        if (role < 2) {
            // RMS norm, weight, rotary embedding of the query (role 0) or of the new key (role 1): every warp adds
            // the squares of the whole vector up itself; a thread has elements lane, lane + 32, lane + 64, lane + 96
            const u16* src = role == 0 ? q + ((size_t)b * H + h) * D : k + ((size_t)b * HK + hk) * D;
            const u16* wgt = role == 0 ? qw : kw;
            const float f0 = bf2f(src[lane]), f1 = bf2f(src[lane + 32]), f2 = bf2f(src[lane + 64]), f3 = bf2f(src[lane + 96]);
            float sum = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
            sum += __shfl_xor_sync(0xffffffffu, sum, 16); sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            const float rs = rsqrtf(sum / (float)D + (float)(role == 0 ? eps_q : eps_k));
            const float own = wq == 0 ? f0 : wq == 1 ? f1 : wq == 2 ? f2 : f3;
            const float oth = wq == 0 ? f2 : wq == 1 ? f3 : wq == 2 ? f0 : f1;       // element d ^ 64
            const float a = bf2f(f2bf(bf2f(wgt[d]) * bf2f(f2bf(own * rs))));
            const float o = bf2f(f2bf(bf2f(wgt[d ^ 64]) * bf2f(f2bf(oth * rs))));
            const size_t cat = (size_t)(cs_b ? b : 0) * D + d;
            const float t1 = bf2f(f2bf(a * bf2f(cs[cat])));
            const float t2 = bf2f(f2bf((d < 64 ? -o : o) * bf2f(sn[cat])));
            const u16 r = f2bf(t1 + t2);
            if (role == 0) qs[d] = bf2f(r);
            else {
                ks[d] = bf2f(r);
                if (inside && h % G == 0) {
                    u16* dst = kb + (size_t)p * D + d;
                    if (flags & 2) saved[((size_t)b * HK + hk) * D + d] = *dst;
                    *dst = r;
                }
            }
        } else if (role == 2) {
            const u16 e = v[((size_t)b * HK + hk) * D + d];
            vs[d] = bf2f(e);
            if (inside && h % G == 0) {
                u16* dst = vb + (size_t)p * D + d;
                if (flags & 2) saved[((size_t)(B + b) * HK + hk) * D + d] = *dst;
                *dst = e;
            }
        }
        if ((flags & 2) && h == 0 && b == 0 && tx == 0) *saved_pos = (long long)p;
    } else if (tx < D) {
        qs[tx] = bf2f(q[((size_t)b * H + h) * D + tx]);
    }
    __syncthreads();
    float qv[8];
    for (int j = 0; j < 8; j++) qv[j] = qs[c * 8 + j];
    float s[PASSES];
    for (int i = 0; i < PASSES; i++) {
        const int r = rg + 32 * i;
        const u16* e = (const u16*)&KR[i];
        float dot = 0.f;
        if (r == p) { for (int j = 0; j < 8; j++) dot += qv[j] * ks[c * 8 + j]; }
        else { for (int j = 0; j < 8; j++) dot += qv[j] * bf2f(e[j]); }
        dot += __shfl_xor_sync(0xffffffffu, dot, 8); dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2); dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        s[i] = dot * (float)scale_ + madd[i];
        if (c == 0) sc[r] = s[i];
    }
    __syncthreads();
    // The softmax: its maximum, its sum and the weight of every row, ONCE a block (the first warp, over all rows;
    // a thread has rows lane, lane + 32, ...), for every thread to read. (Before, each of the 16 warps made the
    // maximum and the sum for itself and every thread the weights of its rows: 32 exponentials where one is
    // needed, and the block's time is its instructions. The operations and their order are the same.)
    if (tx < 32) {
        float mx = __uint_as_float(0xff800000u);
        for (int i = 0; i < PASSES; i++) mx = fmaxf(mx, sc[tx + 32 * i]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float ex[PASSES];
        float tot = 0.f;
        for (int i = 0; i < PASSES; i++) { ex[i] = expf(sc[tx + 32 * i] - mx); tot += ex[i]; }
        tot += __shfl_xor_sync(0xffffffffu, tot, 16); tot += __shfl_xor_sync(0xffffffffu, tot, 8);
        tot += __shfl_xor_sync(0xffffffffu, tot, 4); tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        const float inv = 1.0f / tot;
        for (int i = 0; i < PASSES; i++) pw[tx + 32 * i] = ex[i] * inv;
    }
    __syncthreads();
    float acc[8];
    for (int j = 0; j < 8; j++) acc[j] = 0.f;
    for (int i = 0; i < PASSES; i++) {
        const int r = rg + 32 * i;
        const float pr = pw[r];
        const u16* e = (const u16*)&VR[i];
        if (r == p) { for (int j = 0; j < 8; j++) acc[j] += pr * vs[c * 8 + j]; }
        else { for (int j = 0; j < 8; j++) acc[j] += pr * bf2f(e[j]); }
    }
    for (int j = 0; j < 8; j++) part[rg * D + c * 8 + j] = acc[j];
    __syncthreads();
    if (tx < D) {
        float o = 0.f;
        for (int i = 0; i < 32; i++) o += part[i * D + tx];
        out[((size_t)b * H + h) * D + tx] = f2bf(o);
    }
}
"""

# Two dependent products in ONE launch: the product that ends a block (h = residual + x @ W.T, with z = weight * h and
# the partial sums of h * h for the RMS norm behind it) and the scaled products of the normalized rows that follow.
# The first product's blocks (a lane of 16 output columns each; 8 warps, R1 rounds of 128 inner positions a warp) and
# the second's (R2 lanes of its weights each, all asked for at once) are blocks of the same grid and run side by side
# on different multiprocessors: while the first product is computed, the second's weights are already on their way
# into its threads' registers. The second's blocks then wait until every block of the first has written its part of
# z (a count in device memory: a block of the first makes its stores visible, then adds one; a block of the second
# reads z only after the count is complete; the last block through puts both counts back to zero for the next launch).
# The launch is only made when all blocks fit on the device at once (see pair_kernel_covers), so a waiting block
# never holds what a block it waits for needs. The sums are those of the kernels above, in the same order: the
# results are bit for bit those of the two launches.
_PAIR = _COMMON + r"""
#define R1 @R1@
#define R2 @R2@
#define GATED @GATED@
#define RMAX (R1 > R2 ? R1 : R2)
#define TLINES 6   // lines a thread of the first product asks for, of each tensor touched ahead
#define MMA(a0, a1, a2, a3, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3)); \
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;
#define MMA8(P, Q, X) \
    MMA(P[0].x, Q[0].x, P[0].y, Q[0].y, X[0].x, X[0].y) \
    MMA(P[0].z, Q[0].z, P[0].w, Q[0].w, X[0].z, X[0].w) \
    MMA(P[1].x, Q[1].x, P[1].y, Q[1].y, X[1].x, X[1].y) \
    MMA(P[1].z, Q[1].z, P[1].w, Q[1].w, X[1].z, X[1].w) \
    MMA(P[2].x, Q[2].x, P[2].y, Q[2].y, X[2].x, X[2].y) \
    MMA(P[2].z, Q[2].z, P[2].w, Q[2].w, X[2].z, X[2].w) \
    MMA(P[3].x, Q[3].x, P[3].y, Q[3].y, X[3].x, X[3].y) \
    MMA(P[3].z, Q[3].z, P[3].w, Q[3].w, X[3].z, X[3].w)

extern "C" __global__ void sb_pair(
    const u16* __restrict__ x, const u16* __restrict__ w, const u16* __restrict__ resid, const u16* __restrict__ normw,
    u16* h, u16* z, float* sums, long long* pos,
    const u16* __restrict__ v0, const u16* __restrict__ v1, const u16* __restrict__ v2,
    u16* y0, u16* y1, u16* y2, int* sync,
    int B, int n1, int n2, int m0, int m1, int m2, int flags, int adv, double eps_, int zero,
    const unsigned char* __restrict__ t0, const unsigned char* __restrict__ t1, const unsigned char* __restrict__ t2,
    const unsigned char* __restrict__ t3, int tl0, int tl1, int tl2, int tl3)
{
    __shared__ float sm[RMAX * 8 * 128];
    __shared__ float ss[8];
    const int tx = threadIdx.x, warp = tx >> 5, t = tx & 31, g = t >> 2, tig = t & 3;
    float d0, d1, d2, d3;
    if ((int)blockIdx.x < n1) {
        // ---- the first product: lane l of h = resid + x @ w.T, K = 1024 * R1, 1024 output columns
        const int l = blockIdx.x;
        const size_t K = (size_t)1024 * R1;
        uint4 P[R1][4], Q[R1][4], X[R1][4];
        for (int r = 0; r < R1; r++) {
            const size_t off = (size_t)(warp + 8 * r) * 128 + tig * 32;
            const uint4* pa = (const uint4*)(w + (size_t)(l * 16 + g) * K + off);
            const uint4* pb = (const uint4*)(w + (size_t)(l * 16 + g + 8) * K + off);
            for (int j = 0; j < 4; j++) { P[r][j] = pa[j]; Q[r][j] = pb[j]; }
            if (g < B) {
                const uint4* px = (const uint4*)(x + (size_t)g * K + off);
                for (int j = 0; j < 4; j++) X[r][j] = px[j];
            } else {
                for (int j = 0; j < 4; j++) { X[r][j].x = 0u; X[r][j].y = 0u; X[r][j].z = 0u; X[r][j].w = 0u; }
            }
        }
        // the first product waits for every load of the weight (as in sb_prod), and what is read behind the
        // products is touched now
        unsigned dep = X[0][0].x;
        for (int r = 0; r < R1; r++)
            for (int j = 0; j < 4; j++) dep ^= P[r][j].x ^ Q[r][j].x;
        if (warp < 2) {
            for (int i = warp; i < 4; i += 2) {
                const int m = g + ((i & 2) ? 8 : 0), rr = 2 * tig + (i & 1);
                if (rr < B) {
                    dep ^= (unsigned)resid[(size_t)rr * 1024 + l * 16 + m];
                    dep ^= (unsigned)normw[l * 16 + m];
                }
            }
        }
        dep &= (unsigned)zero;
        for (int r = 0; r < R1; r++) {
            float c0 = __uint_as_float(dep), c1 = c0, c2 = c0, c3 = c0;
            MMA8(P[r], Q[r], X[r])
            float* mine = sm + ((warp + 8 * r) * 32 + t) * 4;
            mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
        }
        __syncthreads();
        if ((flags & 8) && l == 0 && tx == 0) *pos += (long long)adv;
        if (warp < 2) {
            float va[2][4];
            for (int j = 0; j < 2; j++)
                for (int q = 0; q < 4; q++) va[j][q] = 0.f;
            for (int ws = 0; ws < 8 * R1; ws++)
                for (int j = 0; j < 2; j++) va[j][ws & 3] += sm[(ws * 32 + t) * 4 + warp + j * 2];
            float sq = 0.f;
            for (int j = 0; j < 2; j++) {
                const int i = warp + j * 2;
                const int m = g + ((i & 2) ? 8 : 0), n = 2 * tig + (i & 1);
                const float v = (va[j][0] + va[j][1]) + (va[j][2] + va[j][3]);
                if (n >= B) continue;
                const size_t at = (size_t)n * 1024 + l * 16 + m;
                const u16 hb = f2bf(bf2f(resid[at]) + bf2f(f2bf(v)));
                h[at] = hb;
                const float hf = bf2f(hb);
                z[at] = f2bf(bf2f(normw[l * 16 + m]) * hf);
                sq += hf * hf;
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 4); sq += __shfl_xor_sync(0xffffffffu, sq, 8); sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            if (t < 4) {
                const int rr = 2 * tig + warp;
                if (rr < B) sums[(size_t)rr * 64 + l] = sq;
            }
            // this thread's stores are visible to every block before the block is counted
            __threadfence();
        }
        __syncthreads();
        if (tx == 0) atomicAdd(sync, 1);
        // The block is counted, and until the second product is through its multiprocessor has nothing to do: its
        // threads ask for one byte of every 64 (a line of the L2 cache) of what the NEXT launches read (t0 .. t3,
        // tl0 .. tl3 lines of each), all at once, and leave when the bytes are there. Nothing is done with them.
        const long long me = (long long)l * 256 + tx, every = (long long)n1 * 256;
        unsigned tv[4][TLINES];
        for (int e = 0; e < 4; e++) {
            const unsigned char* tp = e == 0 ? t0 : e == 1 ? t1 : e == 2 ? t2 : t3;
            const long long lines = e == 0 ? tl0 : e == 1 ? tl1 : e == 2 ? tl2 : tl3;
            for (int j = 0; j < TLINES; j++) {
                const long long i = me + j * every;
                tv[e][j] = 0u;
                if (i < lines) { asm volatile("ld.global.u8 %0, [%1];" : "=r"(tv[e][j]) : "l"(tp + (i << 6))); }
            }
        }
        unsigned seen = 0u;
        for (int e = 0; e < 4; e++)
            for (int j = 0; j < TLINES; j++) seen ^= tv[e][j];
        if (seen & (unsigned)zero) ss[0] = 0.f;
        return;
    }
    // ---- the scaled products of z: R2 units a block. A unit is a lane of v0, v1, v2 one after the other, or
    // (GATED) lane u / 2 of v0 (the gate, u even) or of v1 (u odd)
    const int b2 = (int)blockIdx.x - n1;
    const size_t off = (size_t)warp * 128 + tig * 32;
    uint4 P[R2][4], Q[R2][4];
    unsigned dep = 0u;
    for (int r = 0; r < R2; r++) {
        const int u = b2 * R2 + r;
#if GATED
        const bool ok = u < 2 * m0;
        const u16* wr = (u & 1) ? v1 : v0;
        const int lane = u >> 1;
#else
        const bool ok = u < m0 + m1 + m2;
        const u16* wr = u < m0 ? v0 : u < m0 + m1 ? v1 : v2;
        const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
#endif
        if (ok) {
            const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * 1024 + off);
            const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * 1024 + off);
            for (int j = 0; j < 4; j++) { P[r][j] = pa[j]; Q[r][j] = pb[j]; dep ^= P[r][j].x ^ Q[r][j].x; }
        } else {
            for (int j = 0; j < 4; j++) { P[r][j].x = 0u; P[r][j].y = 0u; P[r][j].z = 0u; P[r][j].w = 0u; Q[r][j] = P[r][j]; }
        }
    }
    // (the weights are asked for in front of the wait, not behind it)
    if (dep & (unsigned)zero) ss[0] = 0.f;
    if (tx == 0) {
        while (atomicAdd(sync, 0) != n1) { }
    }
    __syncthreads();
    if (tx == 0 && atomicAdd(sync + 1, 1) == n2 - 1) { sync[0] = 0; sync[1] = 0; }
    uint4 X[4];
    if (g < B) {
        const uint4* px = (const uint4*)(z + (size_t)g * 1024 + off);
        for (int j = 0; j < 4; j++) X[j] = px[j];
    } else {
        for (int j = 0; j < 4; j++) { X[j].x = 0u; X[j].y = 0u; X[j].z = 0u; X[j].w = 0u; }
    }
    if (warp == 0) {
        // the norm's scale of every row, from the partial sums of squares
        const int sn = t & 7, sj = t >> 3;
        float sacc = 0.f;
        if (sn < B) {
            const float4* ps = (const float4*)(sums + (size_t)sn * 64);
            for (int i = 0; i < 4; i++) { const float4 S = ps[sj + 4 * i]; sacc += (S.x + S.y) + (S.z + S.w); }
        }
        sacc += __shfl_xor_sync(0xffffffffu, sacc, 8);
        sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
        if (t < 8) ss[t] = rsqrtf(sacc / 1024.0f + (float)eps_);
    }
    for (int r = 0; r < R2; r++) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        MMA8(P[r], Q[r], X)
        float* mine = sm + ((r * 8 + warp) * 32 + t) * 4;
        mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
    }
    __syncthreads();
    if (warp >= 4) return;
    const int m = g + ((warp & 2) ? 8 : 0), n = 2 * tig + (warp & 1);
    if (n >= B) return;
    float tot[R2];
    for (int r = 0; r < R2; r++) {
        float va[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ws = 0; ws < 8; ws++) va[ws & 3] += sm[((r * 8 + ws) * 32 + t) * 4 + warp];
        tot[r] = ((va[0] + va[1]) + (va[2] + va[3])) * ss[n];
    }
#if GATED
    for (int r = 0; r < R2; r += 2) {
        const int u = b2 * R2 + r;
        if (u >= 2 * m0) continue;
        const float gf = bf2f(f2bf(tot[r]));
        const float act = bf2f(f2bf(gf / (1.0f + expf(-gf))));
        y0[(size_t)n * ((size_t)m0 * 16) + (u >> 1) * 16 + m] = f2bf(act * bf2f(f2bf(tot[r + 1])));
    }
#else
    for (int r = 0; r < R2; r++) {
        const int u = b2 * R2 + r;
        if (u >= m0 + m1 + m2) continue;
        u16* y = u < m0 ? y0 : u < m0 + m1 ? y1 : y2;
        const int nl = u < m0 ? m0 : u < m0 + m1 ? m1 : m2;
        const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
        y[(size_t)n * ((size_t)nl * 16) + lane * 16 + m] = f2bf(tot[r]);
    }
#endif
}
"""

# FOUR dependent products in ONE launch: a pair with a gated second product (h = resid + x @ w.T with its norm's z and
# partial sums; y = silu(zn @ G.T) * (zn @ U.T)) and, right behind it, a pair of three whose first product reads that
# y and that h (h2 = h + y @ wd.T with z2 and sums2; the scaled products of z2 with up to three weights): the
# products of one decoder layer between two attentions. The grid is the pair kernel's (n1 blocks for a first
# product's lanes, n2 for a second's units, every block on a multiprocessor of its own), and every block works
# twice: a first-product block computes its lane of h, asks for its lane of wd at once and computes its lane of h2
# when y is complete; a second-product block computes its units of y, then asks for its units of the three weights
# and computes them when z2 is complete. So no multiprocessor is idle while another loads (in two pair launches the
# first product's blocks wait for the second's, and the second launch's weights are only asked for when the first
# launch has ended). Four counts in device memory order the phases (blocks of a phase count themselves when their
# stores are visible; the blocks of the next phase read only after the count is complete; the last block through
# puts all four back to zero). The sums are the pair kernel's, in the same order: the results are bit for bit those
# of the two pair launches.
_QUAD = _COMMON + r"""
#define R1A @R1A@
#define R2A @R2A@
#define R1B @R1B@
#define R2B @R2B@
#define R3 @R3@
#define EARLY @EARLY@
#define E3 @E3@
#define WAITCV @WAITCV@
#define TOUCHPOS @TOUCHPOS@
// A first-product block's threads ask for one byte of every 64 (a line of the L2 cache) of what the NEXT launches
// read (t0 .. t3, tl0 .. tl3 lines of each), all at once. Nothing is done with the bytes.
#define TOUCH_AHEAD \
    { \
        const long long me = (long long)l * 256 + tx, every = (long long)n1 * 256; \
        for (int e = 0; e < 4; e++) { \
            const unsigned char* tp = e == 0 ? t0 : e == 1 ? t1 : e == 2 ? t2 : t3; \
            const long long lines = e == 0 ? tl0 : e == 1 ? tl1 : e == 2 ? tl2 : tl3; \
            for (int j = 0; j < TLINES; j++) { \
                const long long i = me + j * every; \
                tv[e][j] = 0u; \
                if (i < lines) { asm volatile("ld.global.u8 %0, [%1];" : "=r"(tv[e][j]) : "l"(tp + (i << 6))); } \
            } \
        } \
    }
// A block waits (its first thread; the others stand at the barrier behind) until the count at WORD is TARGET.
// WAITCV: it looks with a volatile load (ld.cv: never from a cache of the multiprocessor) and only confirms with
// the atomic, so that the waiting blocks' atomics do not stand in the queue in front of the counting blocks'
// (every 256th look is the atomic itself, whatever the loads say).
#if WAITCV
#define WAIT_FOR(word, target) \
    if (tx == 0) { \
        for (int spin = 1;; spin++) { \
            int seen = (target); \
            if (spin & 255) { asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(seen) : "l"(word)); } \
            if (seen == (target) && atomicAdd((word), 0) == (target)) break; \
        } \
    }
#else
#define WAIT_FOR(word, target) if (tx == 0) { while (atomicAdd((word), 0) != (target)) { } }
#endif
#define RM1 (R1A > R1B ? R1A : R1B)
#define RM2 (R2A > R2B ? R2A : R2B)
#define RM3 (RM1 > RM2 ? RM1 : RM2)
#define RMAX (RM3 > R3 ? RM3 : R3)
// a load of 16 bytes that stays where it is written (the compiler moves an ordinary load down to its first use)
#define LD16(dst, ptr) \
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"((dst).x), "=r"((dst).y), "=r"((dst).z), "=r"((dst).w) : "l"(ptr));
#define TLINES 6   // lines a thread of a first-product block asks for, of each tensor touched ahead
#define MMA(a0, a1, a2, a3, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3)); \
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;
#define MMA8(P, Q, X) \
    MMA(P[0].x, Q[0].x, P[0].y, Q[0].y, X[0].x, X[0].y) \
    MMA(P[0].z, Q[0].z, P[0].w, Q[0].w, X[0].z, X[0].w) \
    MMA(P[1].x, Q[1].x, P[1].y, Q[1].y, X[1].x, X[1].y) \
    MMA(P[1].z, Q[1].z, P[1].w, Q[1].w, X[1].z, X[1].w) \
    MMA(P[2].x, Q[2].x, P[2].y, Q[2].y, X[2].x, X[2].y) \
    MMA(P[2].z, Q[2].z, P[2].w, Q[2].w, X[2].z, X[2].w) \
    MMA(P[3].x, Q[3].x, P[3].y, Q[3].y, X[3].x, X[3].y) \
    MMA(P[3].z, Q[3].z, P[3].w, Q[3].w, X[3].z, X[3].w)

extern "C" __global__ void sb_quad(
    const u16* __restrict__ x, const u16* __restrict__ w, const u16* __restrict__ resid, const u16* __restrict__ normw,
    u16* h, u16* z, float* sums, long long* pos,
    const u16* __restrict__ vg, const u16* __restrict__ vu, u16* y,
    const u16* __restrict__ wd, const u16* __restrict__ normw2, u16* h2, u16* z2, float* sums2,
    const u16* __restrict__ v0, const u16* __restrict__ v1, const u16* __restrict__ v2,
    u16* y0, u16* y1, u16* y2, int* sync,
    int B, int n1, int n2, int mg, int m0, int m1, int m2, int flags, int adv, double eps_a, double eps_b, int zero,
    const unsigned char* __restrict__ t0, const unsigned char* __restrict__ t1, const unsigned char* __restrict__ t2,
    const unsigned char* __restrict__ t3, int tl0, int tl1, int tl2, int tl3)
{
    __shared__ float sm[RMAX * 8 * 128];
    __shared__ float ss[8];
    const int tx = threadIdx.x, warp = tx >> 5, t = tx & 31, g = t >> 2, tig = t & 3;
    float d0, d1, d2, d3;
    if ((int)blockIdx.x < n1) {
        const int l = blockIdx.x;
        unsigned tv[4][TLINES];
        // the weights of this block's later phases (EARLY: all asked for at the start, behind the first product's)
        uint4 PD[R1B][4], QD[R1B][4];
#if R3 > 0
        uint4 P3[R3][4], Q3[R3][4];
        const int u3 = n2 * R2B + l * R3;   // this block's units of the last products: behind the other blocks'
#endif
        {
            // ---- phase 1, the first product: lane l of h = resid + x @ w.T, K = 1024 * R1A (the pair kernel's)
            const size_t K = (size_t)1024 * R1A;
            uint4 P[R1A][4], Q[R1A][4], X[R1A][4];
            for (int r = 0; r < R1A; r++) {
                const size_t off = (size_t)(warp + 8 * r) * 128 + tig * 32;
                const uint4* pa = (const uint4*)(w + (size_t)(l * 16 + g) * K + off);
                const uint4* pb = (const uint4*)(w + (size_t)(l * 16 + g + 8) * K + off);
#if EARLY
                for (int j = 0; j < 4; j++) { LD16(P[r][j], pa + j) LD16(Q[r][j], pb + j) }
#else
                for (int j = 0; j < 4; j++) { P[r][j] = pa[j]; Q[r][j] = pb[j]; }
#endif
                if (g < B) {
                    const uint4* px = (const uint4*)(x + (size_t)g * K + off);
#if EARLY
                    for (int j = 0; j < 4; j++) { LD16(X[r][j], px + j) }
#else
                    for (int j = 0; j < 4; j++) X[r][j] = px[j];
#endif
                } else {
                    for (int j = 0; j < 4; j++) { X[r][j].x = 0u; X[r][j].y = 0u; X[r][j].z = 0u; X[r][j].w = 0u; }
                }
            }
#if EARLY
            for (int r = 0; r < R1B; r++) {
                const size_t off = (size_t)(warp + 8 * r) * 128 + tig * 32;
                const uint4* pa = (const uint4*)(wd + (size_t)(l * 16 + g) * ((size_t)1024 * R1B) + off);
                const uint4* pb = (const uint4*)(wd + (size_t)(l * 16 + g + 8) * ((size_t)1024 * R1B) + off);
                for (int j = 0; j < 4; j++) { LD16(PD[r][j], pa + j) LD16(QD[r][j], pb + j) }
            }
#if R3 > 0
            for (int r = 0; r < R3; r++) {
                const int u = u3 + r;
                const u16* wr = u < m0 ? v0 : u < m0 + m1 ? v1 : v2;
                const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
                if (u < m0 + m1 + m2) {
                    const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * 1024 + (size_t)warp * 128 + tig * 32);
                    const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * 1024 + (size_t)warp * 128 + tig * 32);
                    for (int j = 0; j < 4; j++) { LD16(P3[r][j], pa + j) LD16(Q3[r][j], pb + j) }
                } else {
                    for (int j = 0; j < 4; j++) { P3[r][j].x = 0u; P3[r][j].y = 0u; P3[r][j].z = 0u; P3[r][j].w = 0u; Q3[r][j] = P3[r][j]; }
                }
            }
#endif
#endif
            unsigned dep = X[0][0].x;
            for (int r = 0; r < R1A; r++)
                for (int j = 0; j < 4; j++) dep ^= P[r][j].x ^ Q[r][j].x;
            if (warp < 2) {
                for (int i = warp; i < 4; i += 2) {
                    const int m = g + ((i & 2) ? 8 : 0), rr = 2 * tig + (i & 1);
                    if (rr < B) {
                        dep ^= (unsigned)resid[(size_t)rr * 1024 + l * 16 + m];
                        dep ^= (unsigned)normw[l * 16 + m];
                    }
                }
            }
            dep &= (unsigned)zero;
            for (int r = 0; r < R1A; r++) {
                float c0 = __uint_as_float(dep), c1 = c0, c2 = c0, c3 = c0;
                MMA8(P[r], Q[r], X[r])
                float* mine = sm + ((warp + 8 * r) * 32 + t) * 4;
                mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
            }
            __syncthreads();
            if ((flags & 8) && l == 0 && tx == 0) *pos += (long long)adv;
            if (warp < 2) {
                float va[2][4];
                for (int j = 0; j < 2; j++)
                    for (int q = 0; q < 4; q++) va[j][q] = 0.f;
                for (int ws = 0; ws < 8 * R1A; ws++)
                    for (int j = 0; j < 2; j++) va[j][ws & 3] += sm[(ws * 32 + t) * 4 + warp + j * 2];
                float sq = 0.f;
                for (int j = 0; j < 2; j++) {
                    const int i = warp + j * 2;
                    const int m = g + ((i & 2) ? 8 : 0), n = 2 * tig + (i & 1);
                    const float v = (va[j][0] + va[j][1]) + (va[j][2] + va[j][3]);
                    if (n >= B) continue;
                    const size_t at = (size_t)n * 1024 + l * 16 + m;
                    const u16 hb = f2bf(bf2f(resid[at]) + bf2f(f2bf(v)));
                    h[at] = hb;
                    const float hf = bf2f(hb);
                    z[at] = f2bf(bf2f(normw[l * 16 + m]) * hf);
                    sq += hf * hf;
                }
                sq += __shfl_xor_sync(0xffffffffu, sq, 4); sq += __shfl_xor_sync(0xffffffffu, sq, 8); sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                if (t < 4) {
                    const int rr = 2 * tig + warp;
                    if (rr < B) sums[(size_t)rr * 64 + l] = sq;
                }
                // this thread's stores are visible to every block before the block is counted
                __threadfence();
            }
            __syncthreads();
            if (tx == 0) atomicAdd(sync, 1);
        }
        {
            // ---- phase 2, the first product: lane l of h2 = h + y @ wd.T, K = 1024 * R1B. Its weight is asked for
            // now (in front of the wait); y is read when every block of the gated product has counted itself.
            const size_t K = (size_t)1024 * R1B;
            uint4 X[R1B][4];
            unsigned depw = 0u;
#if !EARLY
            for (int r = 0; r < R1B; r++) {
                const size_t off = (size_t)(warp + 8 * r) * 128 + tig * 32;
                const uint4* pa = (const uint4*)(wd + (size_t)(l * 16 + g) * K + off);
                const uint4* pb = (const uint4*)(wd + (size_t)(l * 16 + g + 8) * K + off);
                for (int j = 0; j < 4; j++) { PD[r][j] = pa[j]; QD[r][j] = pb[j]; }
            }
#endif
            for (int r = 0; r < R1B; r++)
                for (int j = 0; j < 4; j++) depw ^= PD[r][j].x ^ QD[r][j].x;
#if R3 > 0 && E3 && !EARLY
            // (this block's units of the last products are asked for here too, behind its lane of wd: its
            // multiprocessor has nothing else to load until the gated product is complete)
            for (int r = 0; r < R3; r++) {
                const int u = u3 + r;
                const u16* wr = u < m0 ? v0 : u < m0 + m1 ? v1 : v2;
                const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
                if (u < m0 + m1 + m2) {
                    const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * 1024 + (size_t)warp * 128 + tig * 32);
                    const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * 1024 + (size_t)warp * 128 + tig * 32);
                    for (int j = 0; j < 4; j++) { P3[r][j] = pa[j]; Q3[r][j] = pb[j]; depw ^= P3[r][j].x ^ Q3[r][j].x; }
                } else {
                    for (int j = 0; j < 4; j++) { P3[r][j].x = 0u; P3[r][j].y = 0u; P3[r][j].z = 0u; P3[r][j].w = 0u; Q3[r][j] = P3[r][j]; }
                }
            }
#endif
            if (warp < 2) {
                for (int i = warp; i < 4; i += 2) {
                    const int m = g + ((i & 2) ? 8 : 0), rr = 2 * tig + (i & 1);
                    if (rr < B) depw ^= (unsigned)normw2[l * 16 + m];
                }
            }
            if (depw & (unsigned)zero) ss[0] = 0.f;
#if TOUCHPOS == 1
            // (asked for here, behind this block's own weights: until the gated product is complete its
            // multiprocessor has nothing else to load)
            TOUCH_AHEAD
#endif
            WAIT_FOR(sync + 1, n2)
            __syncthreads();
            for (int r = 0; r < R1B; r++) {
                const size_t off = (size_t)(warp + 8 * r) * 128 + tig * 32;
                if (g < B) {
                    const uint4* px = (const uint4*)(y + (size_t)g * K + off);
                    for (int j = 0; j < 4; j++) X[r][j] = px[j];
                } else {
                    for (int j = 0; j < 4; j++) { X[r][j].x = 0u; X[r][j].y = 0u; X[r][j].z = 0u; X[r][j].w = 0u; }
                }
            }
            unsigned dep = (depw ^ X[0][0].x) & (unsigned)zero;
            for (int r = 0; r < R1B; r++) {
                float c0 = __uint_as_float(dep), c1 = c0, c2 = c0, c3 = c0;
                MMA8(PD[r], QD[r], X[r])
                float* mine = sm + ((warp + 8 * r) * 32 + t) * 4;
                mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
            }
            __syncthreads();
            if (warp < 2) {
                float va[2][4];
                for (int j = 0; j < 2; j++)
                    for (int q = 0; q < 4; q++) va[j][q] = 0.f;
                for (int ws = 0; ws < 8 * R1B; ws++)
                    for (int j = 0; j < 2; j++) va[j][ws & 3] += sm[(ws * 32 + t) * 4 + warp + j * 2];
                float sq = 0.f;
                for (int j = 0; j < 2; j++) {
                    const int i = warp + j * 2;
                    const int m = g + ((i & 2) ? 8 : 0), n = 2 * tig + (i & 1);
                    const float v = (va[j][0] + va[j][1]) + (va[j][2] + va[j][3]);
                    if (n >= B) continue;
                    const size_t at = (size_t)n * 1024 + l * 16 + m;
                    const u16 hb = f2bf(bf2f(h[at]) + bf2f(f2bf(v)));
                    h2[at] = hb;
                    const float hf = bf2f(hb);
                    z2[at] = f2bf(bf2f(normw2[l * 16 + m]) * hf);
                    sq += hf * hf;
                }
                sq += __shfl_xor_sync(0xffffffffu, sq, 4); sq += __shfl_xor_sync(0xffffffffu, sq, 8); sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                if (t < 4) {
                    const int rr = 2 * tig + warp;
                    if (rr < B) sums2[(size_t)rr * 64 + l] = sq;
                }
                __threadfence();
            }
            __syncthreads();
            if (tx == 0) atomicAdd(sync + 2, 1);
        }
#if R3 > 0
        {
            // ---- phase 3: R3 units of the scaled products of z2 (the units behind the second-product blocks'),
            // when every first-product block has counted itself again
            const size_t off = (size_t)warp * 128 + tig * 32;
            unsigned dep3 = 0u;
#if !EARLY && !E3
            for (int r = 0; r < R3; r++) {
                const int u = u3 + r;
                const u16* wr = u < m0 ? v0 : u < m0 + m1 ? v1 : v2;
                const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
                if (u < m0 + m1 + m2) {
                    const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * 1024 + off);
                    const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * 1024 + off);
                    for (int j = 0; j < 4; j++) { P3[r][j] = pa[j]; Q3[r][j] = pb[j]; }
                } else {
                    for (int j = 0; j < 4; j++) { P3[r][j].x = 0u; P3[r][j].y = 0u; P3[r][j].z = 0u; P3[r][j].w = 0u; Q3[r][j] = P3[r][j]; }
                }
            }
#endif
            for (int r = 0; r < R3; r++)
                for (int j = 0; j < 4; j++) dep3 ^= P3[r][j].x ^ Q3[r][j].x;
            if (dep3 & (unsigned)zero) ss[0] = 0.f;
            WAIT_FOR(sync + 2, n1)
            __syncthreads();
            if (tx == 0 && atomicAdd(sync + 3, 1) == n1 + n2 - 1) { sync[0] = 0; sync[1] = 0; sync[2] = 0; sync[3] = 0; }
            uint4 X[4];
            if (g < B) {
                const uint4* px = (const uint4*)(z2 + (size_t)g * 1024 + off);
                for (int j = 0; j < 4; j++) X[j] = px[j];
            } else {
                for (int j = 0; j < 4; j++) { X[j].x = 0u; X[j].y = 0u; X[j].z = 0u; X[j].w = 0u; }
            }
            if (warp == 0) {
                const int sn = t & 7, sj = t >> 3;
                float sacc = 0.f;
                if (sn < B) {
                    const float4* ps = (const float4*)(sums2 + (size_t)sn * 64);
                    for (int i = 0; i < 4; i++) { const float4 S = ps[sj + 4 * i]; sacc += (S.x + S.y) + (S.z + S.w); }
                }
                sacc += __shfl_xor_sync(0xffffffffu, sacc, 8);
                sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
                if (t < 8) ss[t] = rsqrtf(sacc / 1024.0f + (float)eps_b);
            }
            for (int r = 0; r < R3; r++) {
                float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                MMA8(P3[r], Q3[r], X)
                float* mine = sm + ((r * 8 + warp) * 32 + t) * 4;
                mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
            }
            __syncthreads();
            const int m = g + ((warp & 2) ? 8 : 0), n = 2 * tig + (warp & 1);
            if (warp < 4 && n < B) {
                for (int r = 0; r < R3; r++) {
                    const int u = u3 + r;
                    if (u >= m0 + m1 + m2) continue;
                    float va[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int ws = 0; ws < 8; ws++) va[ws & 3] += sm[((r * 8 + ws) * 32 + t) * 4 + warp];
                    const float tot = ((va[0] + va[1]) + (va[2] + va[3])) * ss[n];
                    u16* yy = u < m0 ? y0 : u < m0 + m1 ? y1 : y2;
                    const int nl = u < m0 ? m0 : u < m0 + m1 ? m1 : m2;
                    const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
                    yy[(size_t)n * ((size_t)nl * 16) + lane * 16 + m] = f2bf(tot);
                }
            }
            __syncthreads();
        }
#endif
#if TOUCHPOS == 0
        // The block is through, and until the last products are its multiprocessor has nothing to do: it asks ahead.
        TOUCH_AHEAD
#endif
        unsigned seen = 0u;
        for (int e = 0; e < 4; e++)
            for (int j = 0; j < TLINES; j++) seen ^= tv[e][j];
        if (seen & (unsigned)zero) ss[0] = 0.f;
        return;
    }
    const int b2 = (int)blockIdx.x - n1;
    const size_t off = (size_t)warp * 128 + tig * 32;
    const int m = g + ((warp & 2) ? 8 : 0), n = 2 * tig + (warp & 1);
    const bool stores = warp < 4 && n < B;
    {
        // ---- phase 1, the gated product of the normalized h: R2A units a block (lane u / 2 of the gate's weight,
        // u even, or of the other, u odd), the pair kernel's
        uint4 P[R2A][4], Q[R2A][4];
        unsigned dep = 0u;
        for (int r = 0; r < R2A; r++) {
            const int u = b2 * R2A + r;
            const bool ok = u < 2 * mg;
            const u16* wr = (u & 1) ? vu : vg;
            const int lane = u >> 1;
            if (ok) {
                const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * 1024 + off);
                const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * 1024 + off);
                for (int j = 0; j < 4; j++) { P[r][j] = pa[j]; Q[r][j] = pb[j]; dep ^= P[r][j].x ^ Q[r][j].x; }
            } else {
                for (int j = 0; j < 4; j++) { P[r][j].x = 0u; P[r][j].y = 0u; P[r][j].z = 0u; P[r][j].w = 0u; Q[r][j] = P[r][j]; }
            }
        }
        if (dep & (unsigned)zero) ss[0] = 0.f;
        WAIT_FOR(sync, n1)
        __syncthreads();
        uint4 X[4];
        if (g < B) {
            const uint4* px = (const uint4*)(z + (size_t)g * 1024 + off);
            for (int j = 0; j < 4; j++) X[j] = px[j];
        } else {
            for (int j = 0; j < 4; j++) { X[j].x = 0u; X[j].y = 0u; X[j].z = 0u; X[j].w = 0u; }
        }
        if (warp == 0) {
            const int sn = t & 7, sj = t >> 3;
            float sacc = 0.f;
            if (sn < B) {
                const float4* ps = (const float4*)(sums + (size_t)sn * 64);
                for (int i = 0; i < 4; i++) { const float4 S = ps[sj + 4 * i]; sacc += (S.x + S.y) + (S.z + S.w); }
            }
            sacc += __shfl_xor_sync(0xffffffffu, sacc, 8);
            sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
            if (t < 8) ss[t] = rsqrtf(sacc / 1024.0f + (float)eps_a);
        }
        for (int r = 0; r < R2A; r++) {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            MMA8(P[r], Q[r], X)
            float* mine = sm + ((r * 8 + warp) * 32 + t) * 4;
            mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
        }
        __syncthreads();
        if (stores) {
            float tot[R2A];
            for (int r = 0; r < R2A; r++) {
                float va[4] = {0.f, 0.f, 0.f, 0.f};
                for (int ws = 0; ws < 8; ws++) va[ws & 3] += sm[((r * 8 + ws) * 32 + t) * 4 + warp];
                tot[r] = ((va[0] + va[1]) + (va[2] + va[3])) * ss[n];
            }
            for (int r = 0; r < R2A; r += 2) {
                const int u = b2 * R2A + r;
                if (u >= 2 * mg) continue;
                const float gf = bf2f(f2bf(tot[r]));
                const float act = bf2f(f2bf(gf / (1.0f + expf(-gf))));
                y[(size_t)n * ((size_t)mg * 16) + (u >> 1) * 16 + m] = f2bf(act * bf2f(f2bf(tot[r + 1])));
            }
            __threadfence();
        }
        __syncthreads();
        if (tx == 0) atomicAdd(sync + 1, 1);
    }
    {
        // ---- phase 2, the scaled products of z2: R2B units a block (a lane of v0, v1, v2 one after the other).
        // The weights are asked for now; z2 is read when every first-product block has counted itself again.
        uint4 P[R2B][4], Q[R2B][4];
        unsigned dep = 0u;
        for (int r = 0; r < R2B; r++) {
            const int u = b2 * R2B + r;
            const bool ok = u < m0 + m1 + m2;
            const u16* wr = u < m0 ? v0 : u < m0 + m1 ? v1 : v2;
            const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
            if (ok) {
                const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * 1024 + off);
                const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * 1024 + off);
                for (int j = 0; j < 4; j++) { P[r][j] = pa[j]; Q[r][j] = pb[j]; dep ^= P[r][j].x ^ Q[r][j].x; }
            } else {
                for (int j = 0; j < 4; j++) { P[r][j].x = 0u; P[r][j].y = 0u; P[r][j].z = 0u; P[r][j].w = 0u; Q[r][j] = P[r][j]; }
            }
        }
        if (dep & (unsigned)zero) ss[0] = 0.f;
        WAIT_FOR(sync + 2, n1)
        __syncthreads();
        // (every block that waits has counted itself at sync[3] behind its last wait: the last one through puts
        // the counts back)
        if (tx == 0 && atomicAdd(sync + 3, 1) == n2 + (R3 > 0 ? n1 : 0) - 1) { sync[0] = 0; sync[1] = 0; sync[2] = 0; sync[3] = 0; }
        uint4 X[4];
        if (g < B) {
            const uint4* px = (const uint4*)(z2 + (size_t)g * 1024 + off);
            for (int j = 0; j < 4; j++) X[j] = px[j];
        } else {
            for (int j = 0; j < 4; j++) { X[j].x = 0u; X[j].y = 0u; X[j].z = 0u; X[j].w = 0u; }
        }
        if (warp == 0) {
            const int sn = t & 7, sj = t >> 3;
            float sacc = 0.f;
            if (sn < B) {
                const float4* ps = (const float4*)(sums2 + (size_t)sn * 64);
                for (int i = 0; i < 4; i++) { const float4 S = ps[sj + 4 * i]; sacc += (S.x + S.y) + (S.z + S.w); }
            }
            sacc += __shfl_xor_sync(0xffffffffu, sacc, 8);
            sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
            if (t < 8) ss[t] = rsqrtf(sacc / 1024.0f + (float)eps_b);
        }
        for (int r = 0; r < R2B; r++) {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            MMA8(P[r], Q[r], X)
            float* mine = sm + ((r * 8 + warp) * 32 + t) * 4;
            mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
        }
        __syncthreads();
        if (stores) {
            for (int r = 0; r < R2B; r++) {
                const int u = b2 * R2B + r;
                if (u >= m0 + m1 + m2) continue;
                float va[4] = {0.f, 0.f, 0.f, 0.f};
                for (int ws = 0; ws < 8; ws++) va[ws & 3] += sm[((r * 8 + ws) * 32 + t) * 4 + warp];
                const float tot = ((va[0] + va[1]) + (va[2] + va[3])) * ss[n];
                u16* yy = u < m0 ? y0 : u < m0 + m1 ? y1 : y2;
                const int nl = u < m0 ? m0 : u < m0 + m1 ? m1 : m2;
                const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
                yy[(size_t)n * ((size_t)nl * 16) + lane * 16 + m] = f2bf(tot);
            }
        }
    }
}
"""

_kernels = {}
MAX_WARPS = 28  # a block of the product kernel: at most 28 warps of 128 inner positions (32 could not launch in the seventh climb)
MAX_WARPS_SCALED = 16


def _kernel(source, name, **defines):
    key = (name, torch.cuda.current_device(), tuple(sorted(defines.items())))
    k = _kernels.get(key)
    if k is None:
        for a, b in defines.items():
            source = source.replace(f"@{a}@", str(b))
        k = _kernels[key] = torch.cuda._compile_kernel(source, name)
    return k


def _bf16_cuda(*ts):
    return all(t.is_cuda and t.dtype == torch.bfloat16 for t in ts) and len({t.device for t in ts}) == 1


def _weight_ok(w, K):
    return w.dim() == 2 and w.shape[1] == K and w.shape[0] % 16 == 0 and w.is_contiguous() and w.data_ptr() % 16 == 0


def linear_kernel_covers(x, weights, gated=False, scaled=False):
    """Whether the tensor-core kernel is laid out for these: bfloat16 on one CUDA device, x of [rows, K] with K a
    multiple of 128 and at most MAX_WARPS warps a block (MAX_WARPS_SCALED for a scaled product: its threads hold the
    partial sums as well, and a block's registers are limited), weights of [N, K] with N a multiple of 16."""
    if x.dim() != 2 or not _bf16_cuda(x, *weights):
        return False
    K = x.shape[1]
    warps = K // 128
    if K % 128 or warps < 1 or warps * (2 if gated else 1) > (MAX_WARPS_SCALED if scaled else MAX_WARPS) or x.shape[0] < 1:
        return False
    if gated and weights[0].shape != weights[1].shape:
        return False
    return all(_weight_ok(w, K) for w in weights)


def _launch_prod(x, weights, outs, *, gated=False, sums=None, resid=None, normw=None, z=None, sums_out=None, pos=None, adv=0, eps=0.0):
    B, K = x.shape
    warps = K // 128
    producer = normw is not None
    total = warps * (2 if gated else 1)
    red = 4 if total >= 4 else 2 if total >= 2 else 1  # the warps that add the block's partial sums up
    if producer:
        red = min(red, 2)  # (a row's squares are then all in one warp)
    kernel = _kernel(_PROD, "sb_prod", WARPS=warps, NW=2 if gated else 1, RED=red, SCALED=1 if sums is not None else 0)
    lanes = [w.shape[0] // 16 for w in weights]
    if gated:
        n = [lanes[0], 0, 0]
        ws = [weights[0], weights[1], weights[1]]
        ys = [outs[0]] * 3
    else:
        n = lanes + [0] * (3 - len(lanes))
        ws = list(weights) + [weights[0]] * (3 - len(weights))
        ys = list(outs) + [outs[0]] * (3 - len(outs))
    flags = (1 if sums is not None else 0) | (2 if resid is not None else 0) | (4 if producer else 0) | (8 if pos is not None else 0)
    dummy = x
    kernel(grid=(sum(n), (B + 7) // 8, 1), block=(32 * total, 1, 1),
           args=[x, ws[0], ws[1], ws[2], ys[0], ys[1], ys[2], sums if sums is not None else dummy,
                 resid if resid is not None else dummy, normw if normw is not None else dummy,
                 z if z is not None else dummy, sums_out if sums_out is not None else dummy,
                 pos if pos is not None else dummy, B, K, n[0], n[1], n[2], flags, int(adv), float(eps), 0])


def _row_scale(sums, K, eps):
    return torch.rsqrt(sums.sum(-1, keepdim=True) / K + eps)


def _products(x, weights, sums=None, eps=0.0):
    """[x @ W.T for W in weights]; with SUMS, x is z = weight * h and the products are those of the normalized rows."""
    x = x.contiguous()
    if linear_kernel_covers(x, weights, scaled=sums is not None) and (sums is None or (sums.is_contiguous() and sums.data_ptr() % 16 == 0)):
        outs = [x.new_empty(x.shape[0], w.shape[0]) for w in weights]
        _launch_prod(x, weights, outs, sums=sums, eps=eps)
        return outs
    if sums is None:
        return [x @ w.t() for w in weights]
    scale = _row_scale(sums, x.shape[1], eps)
    return [((x.float() @ w.float().t()) * scale).to(x.dtype) for w in weights]


def _silu_mul(g, u):
    f = g.float()
    return (f / (torch.exp(-f) + 1)).to(g.dtype) * u


def _swiglu(x, wg, wu, sums=None, eps=0.0):
    x = x.contiguous()
    if linear_kernel_covers(x, [wg, wu], gated=True, scaled=sums is not None) and (sums is None or (sums.is_contiguous() and sums.data_ptr() % 16 == 0)):
        out = x.new_empty(x.shape[0], wg.shape[0])
        _launch_prod(x, [wg, wu], [out], gated=True, sums=sums, eps=eps)
        return out
    g, u = _products(x, [wg, wu], sums, eps)
    return _silu_mul(g, u)


def _linear_add_norm(x, w, resid, normw, pos=None, adv=0):
    x, resid = x.contiguous(), resid.contiguous()
    N = w.shape[0]
    if pos is not None:
        undo_log.note_advance(pos, adv)
    if linear_kernel_covers(x, [w]) and _bf16_cuda(resid, normw) and resid.shape == (x.shape[0], N) and normw.shape == (N,) \
            and normw.is_contiguous() and (pos is None or (pos.is_cuda and pos.dtype == torch.int64 and pos.dim() == 0)):
        h, z = x.new_empty(x.shape[0], N), x.new_empty(x.shape[0], N)
        sums = torch.empty(x.shape[0], N // 16, dtype=torch.float32, device=x.device)
        _launch_prod(x, [w], [h], resid=resid, normw=normw, z=z, sums_out=sums, pos=pos, adv=adv)
        return h, z, sums
    h = resid + x @ w.t()
    if pos is not None:
        pos.add_(adv)
    f = h.float()
    # (the reference keeps the partial sums' form: one sum for every 16 columns; N that is no multiple of 16: one sum)
    lanes = N // 16 if N % 16 == 0 else 1
    return h, normw * h, (f * f).view(h.shape[0], lanes, -1).sum(-1)


def _linear_advance(x, w, pos, adv):
    x = x.contiguous()
    undo_log.note_advance(pos, adv)
    if linear_kernel_covers(x, [w]) and pos.is_cuda and pos.dtype == torch.int64 and pos.dim() == 0:
        out = x.new_empty(x.shape[0], w.shape[0])
        _launch_prod(x, [w], [out], pos=pos, adv=adv)
        return out
    out = x @ w.t()
    pos.add_(adv)
    return out


_sync_pools = {}  # device index -> [zeroed int32 words [n, 2], the next free row]
_sync_lock = threading.Lock()
PAIR_ROUNDS = 6  # the most lanes a block of the pair kernel's second product holds (its threads' registers)


def _sync_words(device, words=2):
    """WORDS (2 or 4) zeroed int32 words for one launch of the pair or quad kernel (where its blocks count each
    other), or None.
    Under a CUDA graph capture the words must be zero without a kernel of the graph filling them (it would run at
    every replay), so they are taken from a pool that was zeroed outside any capture; a launch that is recorded
    keeps its words for good. The pool of a device is made ONCE and never replaced or freed (this module holds it
    for the life of the process), so the address a recording has of its words stays theirs; when its rows are
    used up, None is returned and the two launches are recorded instead."""
    if not torch.cuda.is_current_stream_capturing():
        with _sync_lock:
            if device.index not in _sync_pools:
                _sync_pools[device.index] = [torch.zeros(4096, 2, dtype=torch.int32, device=device), 0]
        return torch.zeros(words, dtype=torch.int32, device=device)
    rows = (words + 1) // 2
    with _sync_lock:
        pool = _sync_pools.get(device.index)
        if pool is None or pool[1] + rows > pool[0].shape[0]:
            return None
        pool[1] += rows
        return pool[0][pool[1] - rows:pool[1]].view(-1)  # (rows of one tensor: side by side in memory)


def _pair_plan(x, w, resid, normw, consumers, gated, pos):
    """(R1, R2, n2) if the pair kernel is laid out for these, else None: bfloat16 on one CUDA device, at most 8
    rows, x of [rows, 1024 * R1] with R1 <= 3, w of [1024, K], consumers of [N, 1024], everything 16-byte aligned,
    and ALL blocks of both products on the device at the same time (one block a multiprocessor at most): a block
    that waits for the first product must never hold what a block of the first product needs."""
    if x.dim() != 2 or not _bf16_cuda(x, w, resid, normw, *consumers) or not 1 <= x.shape[0] <= 8:
        return None
    B, K = x.shape
    if K % 1024 or not 1 <= K // 1024 <= 3 or w.shape != (1024, K) or not _weight_ok(w, K) or x.data_ptr() % 16:
        return None
    if resid.shape != (B, 1024) or normw.shape != (1024,) or not normw.is_contiguous():
        return None
    if pos is not None and not (pos.is_cuda and pos.dtype == torch.int64 and pos.dim() == 0):
        return None
    if not all(_weight_ok(c, 1024) for c in consumers) or (gated and consumers[0].shape != consumers[1].shape):
        return None
    units = 2 * (consumers[0].shape[0] // 16) if gated else sum(c.shape[0] // 16 for c in consumers)
    free = torch.cuda.get_device_properties(x.device).multi_processor_count - 64
    for r2 in range(2 if gated else 1, PAIR_ROUNDS + 1, 2 if gated else 1):
        if -(-units // r2) <= free:
            return K // 1024, r2, -(-units // r2)
    return None


_pair_refused = set()  # kernel variants whose launch the device refused, or that are not what the plan assumes


TOUCH_SLOTS = 4
TOUCH_LINES = 6 * 64 * 256  # the lines of one tensor the first product's 64 blocks ask for (TLINES a thread)
# How much a pair's first product asks for ahead, as a share of what a block of its second product loads more than
# a block of the first ((R2 - R1) * 32 KB, times the 64 blocks): for that long the first's blocks have nothing to
# do. Keyed by GATED. Measured in the decode step (us a step back to back; 836 with nothing asked for): the gated
# pair (R1 2, R2 6) 813 / 807 / 798 / 794 / 793 / 794 / 801 / 808 at a share of 0.125 / 0.25 / 0.375 / 0.44 / 0.5 /
# 0.56 / 0.75 / 0.875 and 821 at 1.0 (what is asked for delays the second product's own loads: the memory serves
# both); the pair of three (R1 3, R2 4) 808 / 804 / 801 / 799 / 800 at 0.5 / 0.75 / 1.0 / 1.25 / 1.5.
# With the softmax once a block (789 as it was then): the pair of three asking for the next attention's keys and a
# quarter of its values 789.5; keys alone 793; keys and a quarter of the next gated pair's gate weight 786-788
# (half of it 795); keys, a quarter of the values and a quarter of the gate weight 785.5. For the gated pair, two
# thirds of the next product's weight stayed the best (lines of the second product's weights instead, evenly over
# its blocks: 793-806); a tensor asked for in part: its first lines (its lines spread evenly: 795 against 789).
# Then, three runs each in one process: keys, a quarter of values, a quarter of gate 786.7 787.1 786.8; with a
# quarter of the next o as well 785.8 785.3 785.7; with a quarter of o and an eighth of gate 783.4 782.5 784.3.
TOUCH_SHARE = {True: 0.5, False: 2.5}
# The most of each tensor the pass names (in its order) that is asked for, keyed by GATED. Behind the pair of three
# the pass names the next attention's keys and values, then the next gated pair's first weight and its gate weight.
TOUCH_PARTS = {True: (1.0, 1.0, 1.0, 1.0), False: (1.0, 0.25, 0.25, 0.125)}


def _pair(x, w, resid, normw, consumers, gated, eps, pos=None, adv=0, touch=()):
    """h, z, sums = linear_add_norm(x, w, resid, normw[, pos, adv]) and the scaled products of z (GATED: the one
    gated product) in one launch where the pair kernel covers it, else one after the other. TOUCH: tensors the
    launches behind this one read; the first product's blocks, idle once they are counted, ask for a byte of every
    line of them (they are read only, and nothing computed depends on it)."""
    x, resid = x.contiguous(), resid.contiguous()
    plan = _pair_plan(x, w, resid, normw, consumers, gated, pos)
    if plan is not None and plan[:2] + (gated,) not in _pair_refused:
        r1, r2, n2 = plan
        kernel = _kernel(_PAIR, "sb_pair", R1=r1, R2=r2, GATED=1 if gated else 0)
        sync = _sync_words(x.device)
        if sync is not None:
            B = x.shape[0]
            h, z = x.new_empty(B, 1024), x.new_empty(B, 1024)
            sums = torch.empty(B, 64, dtype=torch.float32, device=x.device)
            outs = [x.new_empty(B, consumers[0].shape[0])] if gated else [x.new_empty(B, c.shape[0]) for c in consumers]
            lanes = [c.shape[0] // 16 for c in consumers]
            vs = list(consumers) + [consumers[0]] * (3 - len(consumers))
            ys = outs + [outs[0]] * (3 - len(outs))
            m = [lanes[0], 0, 0] if gated else lanes + [0] * (3 - len(lanes))
            left = int(TOUCH_SHARE[bool(gated)] * (r2 - r1) * 64 * 32768) // 64
            ts, tl = [], []
            for t, part in zip(touch[:TOUCH_SLOTS], TOUCH_PARTS[bool(gated)]):
                # in order, the first lines of each, until the share is used up
                fits = t.is_cuda and t.device == x.device and t.is_contiguous()
                lines = max(0, min(int(t.numel() * t.element_size() // 64 * part), TOUCH_LINES, left)) if fits else 0
                ts.append(t if fits else x)
                tl.append(lines)
                left -= lines
            tl += [0] * (TOUCH_SLOTS - len(tl))
            ts += [x] * (TOUCH_SLOTS - len(ts))
            try:
                kernel(grid=(64 + n2, 1, 1), block=(256, 1, 1),
                       args=[x, w, resid, normw, h, z, sums, pos if pos is not None else x, vs[0], vs[1], vs[2],
                             ys[0], ys[1], ys[2], sync, B, 64, n2, m[0], m[1], m[2], 8 if pos is not None else 0,
                             int(adv), float(eps), 0, *ts, *tl])
            except RuntimeError:
                _pair_refused.add(plan[:2] + (gated,))
            else:
                if pos is not None:
                    undo_log.note_advance(pos, adv)
                return h, z, sums, outs
    h, z, sums = _linear_add_norm(x, w, resid, normw, pos, adv)
    return h, z, sums, ([_swiglu(z, consumers[0], consumers[1], sums, eps)] if gated else _products(z, list(consumers), sums, eps))


def _touch_args(x, touch, parts, left):
    """The tensors a launch's idle first-product blocks ask for ahead and the lines of each: in order, the first
    lines of each (at most its share PARTS[i]), until LEFT lines are used up (as _pair)."""
    ts, tl = [], []
    for t, part in zip(touch[:TOUCH_SLOTS], parts):
        fits = t.is_cuda and t.device == x.device and t.is_contiguous()
        lines = max(0, min(int(t.numel() * t.element_size() // 64 * part), TOUCH_LINES, left)) if fits else 0
        ts.append(t if fits else x)
        tl.append(lines)
        left -= lines
    tl += [0] * (TOUCH_SLOTS - len(tl))
    ts += [x] * (TOUCH_SLOTS - len(ts))
    return ts, tl


quad_launches = [0, 0]  # launches of the quad kernel made (recorded), and calls that went to the two pairs instead
# How the quad kernel's blocks share the work. R3: units of the last products (of z2) that a first-product block
# takes as a third phase (0: all of them are the second-product blocks'); EARLY: a first-product block asks for the
# weights of its later phases at the start (1) or when it gets there (0); TOUCH: its idle time asks ahead (1).
# (Measured in the model, us a step back to back: a third piece of work without asking ahead 748; asking ahead in
# front of the wait for the gated product, with the third piece 736, without it 723: a block that has its lane of
# the next weight has the time to ask for the next launches' operands only when it takes no third piece.)
QUAD_OPTS = {"R3": 0, "EARLY": 0, "E3": 0, "WAITCV": 0, "TOUCH": 1, "TOUCHPOS": 1}
# What a quad's first-product blocks ask for ahead once they are through: at most LINES lines of 64 bytes in all, of
# the tensors the pass names (the next attention's keys and values, the next quad's first weight and gate weight)
# at most the share PARTS of each.
QUAD_TOUCH = {"LINES": 81920, "PARTS": (1.0, 0.25, 0.25, 0.125)}


def _quad(x, w, resid, normw, eps, wg, wu, touch_a, wd, normw2, eps2, w0, w1, w2, touch_b, pos=None, adv=0):
    """The gated pair (h, z, sums, y of _pair(x, w, resid, normw, [wg, wu], True, eps, pos, adv)) and the pair of
    three right behind it (h2, z2, sums2 and three products of _pair(y, wd, h, normw2, [w0, w1, w2], False, eps2))
    in ONE launch where the quad kernel covers both, else one pair after the other."""
    x, resid = x.contiguous(), resid.contiguous()
    pa = _pair_plan(x, w, resid, normw, [wg, wu], True, pos)
    if pa is not None and wd.dim() == 2 and wd.shape[1] == wg.shape[0]:
        B = x.shape[0]
        h, z, y = x.new_empty(B, 1024), x.new_empty(B, 1024), x.new_empty(B, wg.shape[0])
        pb = _pair_plan(y, wd, h, normw2, [w0, w1, w2], False, None)
        r3, units = QUAD_OPTS["R3"], sum(c.shape[0] // 16 for c in (w0, w1, w2))
        if pb is not None and r3 > 0 and units > 64 * r3 and -(-(units - 64 * r3) // pa[2]) <= PAIR_ROUNDS:
            # the first-product blocks take r3 units each, the second-product blocks share the others
            pb = (pb[0], -(-(units - 64 * r3) // pa[2]), pa[2])
        else:
            r3 = 0
        key = None if pb is None else ("quad", pa[0], pa[1], pb[0], pb[1], r3, QUAD_OPTS["EARLY"], QUAD_OPTS["E3"], QUAD_OPTS["WAITCV"],
                                       QUAD_OPTS["TOUCHPOS"])
        if pb is not None and pa[2] == pb[2] and key not in _pair_refused:
            kernel = _kernel(_QUAD, "sb_quad", R1A=pa[0], R2A=pa[1], R1B=pb[0], R2B=pb[1], R3=r3, EARLY=QUAD_OPTS["EARLY"],
                             E3=QUAD_OPTS["E3"], WAITCV=QUAD_OPTS["WAITCV"], TOUCHPOS=QUAD_OPTS["TOUCHPOS"])
            sync = _sync_words(x.device, 4)
            if sync is not None:
                sums = torch.empty(B, 64, dtype=torch.float32, device=x.device)
                h2, z2 = x.new_empty(B, 1024), x.new_empty(B, 1024)
                sums2 = torch.empty(B, 64, dtype=torch.float32, device=x.device)
                outs = [x.new_empty(B, c.shape[0]) for c in (w0, w1, w2)]
                ts, tl = _touch_args(x, touch_b if QUAD_OPTS["TOUCH"] else (), QUAD_TOUCH["PARTS"], QUAD_TOUCH["LINES"])
                try:
                    kernel(grid=(64 + pa[2], 1, 1), block=(256, 1, 1),
                           args=[x, w, resid, normw, h, z, sums, pos if pos is not None else x, wg, wu, y,
                                 wd, normw2, h2, z2, sums2, w0, w1, w2, outs[0], outs[1], outs[2], sync,
                                 B, 64, pa[2], wg.shape[0] // 16, w0.shape[0] // 16, w1.shape[0] // 16, w2.shape[0] // 16,
                                 8 if pos is not None else 0, int(adv), float(eps), float(eps2), 0, *ts, *tl])
                except RuntimeError:
                    _pair_refused.add(key)
                else:
                    if pos is not None:
                        undo_log.note_advance(pos, adv)
                    quad_launches[0] += 1
                    return h, z, sums, y, h2, z2, sums2, outs[0], outs[1], outs[2]
    quad_launches[1] += 1
    h, z, sums, ys = _pair(x, w, resid, normw, [wg, wu], True, eps, pos, adv, touch=touch_a)
    h2, z2, sums2, outs = _pair(ys[0], wd, h, normw2, [w0, w1, w2], False, eps2, touch=touch_b)
    return h, z, sums, ys[0], h2, z2, sums2, outs[0], outs[1], outs[2]


def attention_kernel_covers(q, keys, values, mask, groups):
    """Whether the attention kernel is laid out for these: bfloat16 on one CUDA device, one query row per head, a
    head dimension of 128, a cache length that is a multiple of 32 (at most 1024), 16-byte aligned cache tensors."""
    if not _bf16_cuda(q, keys, values, mask) or keys.dim() != 4 or keys.shape != values.shape:
        return False
    B, HK, L, D = keys.shape
    return (D == 128 and L % 32 == 0 and 32 <= L <= 1024 and q.numel() == B * HK * groups * D and keys.is_contiguous()
            and values.is_contiguous() and keys.data_ptr() % 16 == 0 and values.data_ptr() % 16 == 0
            and mask.numel() in (L, B * L))


def _launch_attn(q, k, v, qw, kw, cos, sin, keys, values, mask, pos, saved, saved_pos, groups, scale, eps_q, eps_k, flags):
    B, HK, L, D = keys.shape
    H = HK * groups
    out = q.new_empty(B, H, 1, D)
    mask = mask.contiguous()
    kernel = _kernel(_ATTN, "sb_attn", PASSES=L // 32)
    d = q
    kernel(grid=(H, B, 1), block=(512, 1, 1),
           args=[q, k if k is not None else d, v if v is not None else d, qw if qw is not None else d,
                 kw if kw is not None else d, cos if cos is not None else d, sin if sin is not None else d,
                 keys, values, mask, pos if pos is not None else d, saved if saved is not None else d,
                 saved_pos if saved_pos is not None else d, out,
                 B, H, groups, int(cos is not None and cos.numel() == B * D and B > 1), int(mask.numel() == B * L and B > 1),
                 flags, float(scale), float(eps_q), float(eps_k)])
    return out


def _grouped_attention(q, keys, values, mask, scale, groups):
    if q.dim() == 4 and q.shape[2] == 1 and attention_kernel_covers(q, keys, values, mask, groups):
        return _launch_attn(q.contiguous(), None, None, None, None, None, None, keys, values, mask, None, None, None,
                            groups, scale, 0.0, 0.0, 0)
    k, v = keys, values
    if groups != 1:
        k, v = keys.repeat_interleave(groups, 1), values.repeat_interleave(groups, 1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


def _rms(x, w, eps):
    f = x.float()
    return w * (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _attention_step(q, k, v, qw, kw, cos, sin, keys, values, mask, pos, scale, eps_q, eps_k):
    B, HK, L, D = keys.shape
    H = q.numel() // (B * D)
    groups = H // HK
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if (attention_kernel_covers(q, keys, values, mask, groups) and _bf16_cuda(k, v, qw, kw, cos, sin) and H % HK == 0
            and k.numel() == B * HK * D and v.numel() == B * HK * D and qw.shape == (D,) and kw.shape == (D,)
            and cos.numel() in (D, B * D) and sin.numel() == cos.numel() and cos.is_contiguous() and sin.is_contiguous()
            and pos.is_cuda and pos.dtype == torch.int64 and pos.dim() == 0):
        saved, saved_pos = undo_log.note_rows(keys, values)
        return _launch_attn(q, k, v, qw, kw, cos, sin, keys, values, mask, pos, saved, saved_pos, groups, scale, eps_q, eps_k,
                            1 | (2 if saved is not None else 0))
    undo_log.note_unknown_write()
    c, s = cos.reshape(-1, 1, 1, D), sin.reshape(-1, 1, 1, D)

    def rope(x):
        return (x * c) + (torch.cat((-x[..., D // 2:], x[..., : D // 2]), -1) * s)

    qe = rope(_rms(q.view(B, 1, H, D), qw, eps_q).transpose(1, 2))
    ke = rope(_rms(k.view(B, 1, HK, D), kw, eps_k).transpose(1, 2))
    ve = v.view(B, 1, HK, D).transpose(1, 2)
    index = pos.reshape(1)
    keys.index_copy_(2, index, ke)
    values.index_copy_(2, index, ve)
    return _grouped_attention(qe, keys, values, mask, scale, groups)


# ---------------------------------------------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------------------------------------------

_op = torch.library.custom_op


def _out(x, w):
    return x.new_empty(x.shape[0], w.shape[0])


@_op("small_batch::linear", mutates_args=())
def linear(x: Tensor, w: Tensor) -> Tensor:
    return _products(x, [w])[0]


@linear.register_fake
def _(x, w):
    return _out(x, w)


@_op("small_batch::linear2", mutates_args=())
def linear2(x: Tensor, w0: Tensor, w1: Tensor) -> tuple[Tensor, Tensor]:
    a, b = _products(x, [w0, w1])
    return a, b


@linear2.register_fake
def _(x, w0, w1):
    return _out(x, w0), _out(x, w1)


@_op("small_batch::linear3", mutates_args=())
def linear3(x: Tensor, w0: Tensor, w1: Tensor, w2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    a, b, c = _products(x, [w0, w1, w2])
    return a, b, c


@linear3.register_fake
def _(x, w0, w1, w2):
    return _out(x, w0), _out(x, w1), _out(x, w2)


@_op("small_batch::swiglu", mutates_args=())
def swiglu(x: Tensor, wg: Tensor, wu: Tensor) -> Tensor:
    return _swiglu(x, wg, wu)


@swiglu.register_fake
def _(x, wg, wu):
    return _out(x, wg)


@_op("small_batch::scaled_linear", mutates_args=())
def scaled_linear(z: Tensor, sums: Tensor, eps: float, w: Tensor) -> Tensor:
    return _products(z, [w], sums, eps)[0]


@scaled_linear.register_fake
def _(z, sums, eps, w):
    return _out(z, w)


@_op("small_batch::scaled_linear2", mutates_args=())
def scaled_linear2(z: Tensor, sums: Tensor, eps: float, w0: Tensor, w1: Tensor) -> tuple[Tensor, Tensor]:
    a, b = _products(z, [w0, w1], sums, eps)
    return a, b


@scaled_linear2.register_fake
def _(z, sums, eps, w0, w1):
    return _out(z, w0), _out(z, w1)


@_op("small_batch::scaled_linear3", mutates_args=())
def scaled_linear3(z: Tensor, sums: Tensor, eps: float, w0: Tensor, w1: Tensor, w2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    a, b, c = _products(z, [w0, w1, w2], sums, eps)
    return a, b, c


@scaled_linear3.register_fake
def _(z, sums, eps, w0, w1, w2):
    return _out(z, w0), _out(z, w1), _out(z, w2)


@_op("small_batch::scaled_swiglu", mutates_args=())
def scaled_swiglu(z: Tensor, sums: Tensor, eps: float, wg: Tensor, wu: Tensor) -> Tensor:
    return _swiglu(z, wg, wu, sums, eps)


@scaled_swiglu.register_fake
def _(z, sums, eps, wg, wu):
    return _out(z, wg)


def _fake_producer(x, w):
    N = w.shape[0]
    return _out(x, w), _out(x, w), x.new_empty(x.shape[0], N // 16 if N % 16 == 0 else 1, dtype=torch.float32)


@_op("small_batch::linear_add_norm", mutates_args=())
def linear_add_norm(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return _linear_add_norm(x, w, resid, normw)


@linear_add_norm.register_fake
def _(x, w, resid, normw):
    return _fake_producer(x, w)


@_op("small_batch::linear_add_norm_advance", mutates_args=("pos",))
def linear_add_norm_advance(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, pos: Tensor, adv: int) -> tuple[Tensor, Tensor, Tensor]:
    return _linear_add_norm(x, w, resid, normw, pos, adv)


@linear_add_norm_advance.register_fake
def _(x, w, resid, normw, pos, adv):
    return _fake_producer(x, w)


@_op("small_batch::linear_advance", mutates_args=("pos",))
def linear_advance(x: Tensor, w: Tensor, pos: Tensor, adv: int) -> Tensor:
    return _linear_advance(x, w, pos, adv)


@linear_advance.register_fake
def _(x, w, pos, adv):
    return _out(x, w)


def _fake_pair(x, w, consumers, gated):
    outs = [_out(x, consumers[0])] if gated else [_out(x, c) for c in consumers]
    return (*_fake_producer(x, w), *outs)


@_op("small_batch::pair_linear3", mutates_args=())
def pair_linear3(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, eps: float, w0: Tensor, w1: Tensor,
                 w2: Tensor, t0: Tensor, t1: Tensor, t2: Tensor, t3: Tensor,
                 nt: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    h, z, sums, outs = _pair(x, w, resid, normw, [w0, w1, w2], False, eps, touch=(t0, t1, t2, t3)[:nt])
    return h, z, sums, outs[0], outs[1], outs[2]


@pair_linear3.register_fake
def _(x, w, resid, normw, eps, w0, w1, w2, t0, t1, t2, t3, nt):
    return _fake_pair(x, w, [w0, w1, w2], False)


@_op("small_batch::pair_linear3_advance", mutates_args=("pos",))
def pair_linear3_advance(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, pos: Tensor, adv: int, eps: float, w0: Tensor,
                         w1: Tensor, w2: Tensor, t0: Tensor, t1: Tensor, t2: Tensor, t3: Tensor,
                         nt: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    h, z, sums, outs = _pair(x, w, resid, normw, [w0, w1, w2], False, eps, pos, adv, touch=(t0, t1, t2, t3)[:nt])
    return h, z, sums, outs[0], outs[1], outs[2]


@pair_linear3_advance.register_fake
def _(x, w, resid, normw, pos, adv, eps, w0, w1, w2, t0, t1, t2, t3, nt):
    return _fake_pair(x, w, [w0, w1, w2], False)


@_op("small_batch::pair_swiglu", mutates_args=())
def pair_swiglu(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, eps: float, wg: Tensor,
                wu: Tensor, t0: Tensor, t1: Tensor, t2: Tensor, t3: Tensor,
                nt: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    h, z, sums, outs = _pair(x, w, resid, normw, [wg, wu], True, eps, touch=(t0, t1, t2, t3)[:nt])
    return h, z, sums, outs[0]


@pair_swiglu.register_fake
def _(x, w, resid, normw, eps, wg, wu, t0, t1, t2, t3, nt):
    return _fake_pair(x, w, [wg, wu], True)


@_op("small_batch::pair_swiglu_advance", mutates_args=("pos",))
def pair_swiglu_advance(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, pos: Tensor, adv: int, eps: float, wg: Tensor,
                        wu: Tensor, t0: Tensor, t1: Tensor, t2: Tensor, t3: Tensor,
                        nt: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    h, z, sums, outs = _pair(x, w, resid, normw, [wg, wu], True, eps, pos, adv, touch=(t0, t1, t2, t3)[:nt])
    return h, z, sums, outs[0]


@pair_swiglu_advance.register_fake
def _(x, w, resid, normw, pos, adv, eps, wg, wu, t0, t1, t2, t3, nt):
    return _fake_pair(x, w, [wg, wu], True)


def _fake_quad(x, w, wg, wd, w0, w1, w2):
    y = _out(x, wg)
    return (*_fake_producer(x, w), y, *_fake_producer(y, wd), _out(x, w0), _out(x, w1), _out(x, w2))


_T10 = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


@_op("small_batch::quad", mutates_args=())
def quad(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, eps: float, wg: Tensor, wu: Tensor, a0: Tensor, a1: Tensor,
         a2: Tensor, a3: Tensor, na: int, wd: Tensor, normw2: Tensor, eps2: float, w0: Tensor, w1: Tensor, w2: Tensor,
         b0: Tensor, b1: Tensor, b2: Tensor, b3: Tensor, nb: int) -> _T10:
    return _quad(x, w, resid, normw, eps, wg, wu, (a0, a1, a2, a3)[:na], wd, normw2, eps2, w0, w1, w2, (b0, b1, b2, b3)[:nb])


@quad.register_fake
def _(x, w, resid, normw, eps, wg, wu, a0, a1, a2, a3, na, wd, normw2, eps2, w0, w1, w2, b0, b1, b2, b3, nb):
    return _fake_quad(x, w, wg, wd, w0, w1, w2)


@_op("small_batch::quad_advance", mutates_args=("pos",))
def quad_advance(x: Tensor, w: Tensor, resid: Tensor, normw: Tensor, pos: Tensor, adv: int, eps: float, wg: Tensor,
                 wu: Tensor, a0: Tensor, a1: Tensor, a2: Tensor, a3: Tensor, na: int, wd: Tensor, normw2: Tensor,
                 eps2: float, w0: Tensor, w1: Tensor, w2: Tensor, b0: Tensor, b1: Tensor, b2: Tensor, b3: Tensor,
                 nb: int) -> _T10:
    return _quad(x, w, resid, normw, eps, wg, wu, (a0, a1, a2, a3)[:na], wd, normw2, eps2, w0, w1, w2, (b0, b1, b2, b3)[:nb],
                 pos, adv)


@quad_advance.register_fake
def _(x, w, resid, normw, pos, adv, eps, wg, wu, a0, a1, a2, a3, na, wd, normw2, eps2, w0, w1, w2, b0, b1, b2, b3, nb):
    return _fake_quad(x, w, wg, wd, w0, w1, w2)


@_op("small_batch::grouped_attention", mutates_args=())
def grouped_attention(q: Tensor, keys: Tensor, values: Tensor, mask: Tensor, scale: float, groups: int) -> Tensor:
    return _grouped_attention(q, keys, values, mask, scale, groups)


@grouped_attention.register_fake
def _(q, keys, values, mask, scale, groups):
    return q.new_empty(q.shape)


@_op("small_batch::attention_step", mutates_args=("keys", "values"))
def attention_step(q: Tensor, k: Tensor, v: Tensor, qw: Tensor, kw: Tensor, cos: Tensor, sin: Tensor, keys: Tensor,
                   values: Tensor, mask: Tensor, pos: Tensor, scale: float, eps_q: float, eps_k: float) -> Tensor:
    return _attention_step(q, k, v, qw, kw, cos, sin, keys, values, mask, pos, scale, eps_q, eps_k)


@attention_step.register_fake
def _(q, k, v, qw, kw, cos, sin, keys, values, mask, pos, scale, eps_q, eps_k):
    B, HK, L, D = keys.shape
    return q.new_empty(B, q.numel() // (B * D), 1, D)


ops = torch.ops.small_batch

# ---------------------------------------------------------------------------------------------------------------
# graph passes
# ---------------------------------------------------------------------------------------------------------------

aten, prims = torch.ops.aten, torch.ops.prims
Node = torch.fx.Node
_SDPA = (aten._scaled_dot_product_cudnn_attention.default, aten._scaled_dot_product_efficient_attention.default,
         aten._scaled_dot_product_flash_attention_for_cpu.default, aten.scaled_dot_product_attention.default)


def _is(n, *targets):
    return isinstance(n, Node) and n.op == "call_function" and n.target in targets


def _val(n):
    v = n.meta.get("val") if isinstance(n, Node) else None
    return v if isinstance(v, torch.Tensor) else None


def _shape(n):
    v = _val(n)
    if v is None or not all(type(d) is int for d in v.shape):
        return None
    return tuple(v.shape)


def _dtype(n):
    v = _val(n)
    return None if v is None else v.dtype


def _bound(n):
    """The arguments of a call_function node by the names of its operator's schema (defaults filled in)."""
    out = {}
    for i, a in enumerate(n.target._schema.arguments):
        if i < len(n.args):
            out[a.name] = n.args[i]
        elif a.name in n.kwargs:
            out[a.name] = n.kwargs[a.name]
        else:
            out[a.name] = a.default_value if a.has_default_value() else None
    return out


def _convert_of(n, dtype):
    """x where n is convert_element_type(x, dtype)."""
    if _is(n, prims.convert_element_type.default) and n.args[1] == dtype:
        return n.args[0]
    return None


def _match_rms_norm(n):
    """n = w * (f * rsqrt(mean(f ** 2, -1, keepdim) + eps)).to(x.dtype) with f = x.to(float32): (x, w, eps)."""
    if not _is(n, aten.mul.Tensor) or len(n.args) != 2:
        return None
    for w, c in (n.args, n.args[::-1]):
        if not isinstance(w, Node) or not isinstance(c, Node):
            continue
        dtype = _dtype(n)
        m = c if dtype == torch.float32 else _convert_of(c, dtype)
        if not _is(m, aten.mul.Tensor) or len(m.args) != 2:
            continue
        for f, r in (m.args, m.args[::-1]):
            if not _is(r, aten.rsqrt.default) or not isinstance(f, Node):
                continue
            ad = r.args[0]
            if not _is(ad, aten.add.Tensor) or not isinstance(ad.args[1], (int, float)):
                continue
            mean = ad.args[0]
            if not _is(mean, aten.mean.dim) or len(mean.args) < 3 or mean.args[2] is not True:
                continue
            x = f if dtype == torch.float32 else _convert_of(f, torch.float32)
            sx, sw = _shape(x) if x is not None else None, _shape(w)
            if sx is None or sw is None or _dtype(x) != dtype or _dtype(w) != dtype or sw != (sx[-1],):
                continue
            if list(mean.args[1]) not in ([-1], [len(sx) - 1]):
                continue
            pw = mean.args[0]
            if not _is(pw, aten.pow.Tensor_Scalar) or pw.args[0] is not f or pw.args[1] != 2:
                continue
            return x, w, float(ad.args[1])
    return None


def _match_rope(n):
    """n = x * C + cat([-x[..., half:], x[..., :half]], -1) * S: (x, C, S)."""
    if not _is(n, aten.add.Tensor) or len(n.args) != 2:
        return None
    for a, b in (n.args, n.args[::-1]):
        if not (_is(a, aten.mul.Tensor) and _is(b, aten.mul.Tensor)):
            continue
        for x, C in (a.args, a.args[::-1]):
            for rot, S in (b.args, b.args[::-1]):
                sx = _shape(x) if isinstance(x, Node) else None
                if sx is None or not _is(rot, aten.cat.default) or not isinstance(C, Node) or not isinstance(S, Node):
                    continue
                parts, dim = rot.args[0], rot.args[1] if len(rot.args) > 1 else rot.kwargs.get("dim", 0)
                last, half = len(sx) - 1, sx[-1] // 2
                if dim not in (-1, last) or len(parts) != 2 or sx[-1] % 2:
                    continue
                neg, lo = parts
                if not _is(neg, aten.neg.default) or not _is(lo, aten.slice.Tensor):
                    continue
                hi = neg.args[0]
                if not _is(hi, aten.slice.Tensor) or hi.args[0] is not x or lo.args[0] is not x:
                    continue
                if hi.args[1] not in (-1, last) or lo.args[1] not in (-1, last):
                    continue
                if hi.args[2] != half or hi.args[3] < sx[-1] or lo.args[2] != 0 or lo.args[3] != half:
                    continue
                if len(hi.args) > 4 and hi.args[4] != 1 or len(lo.args) > 4 and lo.args[4] != 1:
                    continue
                return x, C, S
    return None


def _match_repeat(n):
    """n = src[:, :, None].expand(B, G, R, L, D).reshape(B, G * R, L, D) (a head repeated R times): (src, R)."""
    if not _is(n, aten.reshape.default, aten.view.default):
        return None
    c = n.args[0]
    if _is(c, aten.clone.default):
        c = c.args[0]
    if not _is(c, aten.expand.default):
        return None
    u = c.args[0]
    if not _is(u, aten.unsqueeze.default) or u.args[1] != 2:
        return None
    src = u.args[0]
    s, e, o = _shape(src), _shape(c), _shape(n)
    if s is None or e is None or o is None or len(s) != 4 or len(e) != 5:
        return None
    if e != (s[0], s[1], e[2], s[2], s[3]) or o != (s[0], s[1] * e[2], s[2], s[3]):
        return None
    return src, e[2]


def _match_row_write(n):
    """n = index_put(dst, [None, None, iota(1) + pos], rows) with dst a graph input and pos a 0-dim int64 graph input:
    (dst, pos, rows, index node)."""
    if not _is(n, aten.index_put.default) or len(n.args) < 3 or (len(n.args) > 3 and n.args[3]) or n.kwargs.get("accumulate"):
        return None
    dst, idx, rows = n.args[:3]
    if not isinstance(dst, Node) or dst.op != "placeholder" or len(idx) != 3 or idx[0] is not None or idx[1] is not None:
        return None
    at = idx[2]
    if not _is(at, aten.add.Tensor) or len(at.args) != 2:
        return None
    for io, pos in (at.args, at.args[::-1]):
        if not _is(io, prims.iota.default) or not isinstance(pos, Node) or pos.op != "placeholder":
            continue
        k = _bound(io)
        if io.args[0] != 1 or k.get("start") != 0 or k.get("step") != 1:
            continue
        if _shape(pos) != () or _dtype(pos) != torch.int64:
            continue
        return dst, pos, rows, at
    return None


def _copy_back(graph, src, dst):
    """The copy_(dst, src) node that writes SRC back into the graph input DST, if that is all SRC's other use."""
    for u in src.users:
        if _is(u, aten.copy_.default) and u.args[0] is dst and u.args[1] is src and not u.users:
            return u
    return None


def _order(graph):
    return {n: i for i, n in enumerate(graph.nodes)}


def _new(graph, target, args):
    """A call_function node at the graph's insertion point, with the fake value later passes read shapes from."""
    node = graph.call_function(target, tuple(args))
    try:
        vals = [a.meta["val"] if isinstance(a, Node) else a for a in args]
        node.meta["val"] = target(*vals)
    except Exception:  # (without a value the later passes leave the node alone)
        pass
    return node


declined = []  # (pass, node, why): the candidates a pass left as they were, in the last graphs (for whoever asks why)


class _Pass(CustomGraphPass):
    def uuid(self):
        return (type(self).__name__, get_hash_for_files((__file__,)), tuple(sorted(vars(self).items())))

    def _no(self, node, why):
        if len(declined) < 4096:
            declined.append((type(self).__name__, node.name, why))


class GroupedAttentionPass(_Pass):
    """Scaled dot product attention on keys and values whose heads were repeated (grouped-query attention as the
    models write it: expand and reshape, a copy of both) becomes grouped_attention on the keys and values as they
    are; attentions whose additive masks are the same computation share the first one's mask."""

    def __call__(self, graph):
        masks = {}
        for n in list(graph.nodes):
            if not _is(n, *_SDPA):
                continue
            a = _bound(n)
            mask = a.get("attn_bias", a.get("attn_mask"))
            if a.get("dropout_p") not in (0, 0.0) or a.get("is_causal") or a.get("compute_log_sumexp") or a.get("enable_gqa"):
                continue
            if a.get("scale") is None or not isinstance(mask, Node) or _dtype(mask) != _dtype(a["query"]):
                continue
            k, v = _match_repeat(a["key"]), _match_repeat(a["value"])
            if k is None or v is None or k[1] != v[1]:
                continue
            sq, sk = _shape(a["query"]), _shape(k[0])
            if sq is None or sk is None or _shape(v[0]) != sk or sq != (sk[0], sk[1] * k[1], sq[2], sk[3]):
                continue
            # the tuple-returning forms are used through their first result only
            if n.target is aten.scaled_dot_product_attention.default:
                outs = [n]
            else:
                outs = list(n.users)
                if not outs or any(not (u.op == "call_function" and u.target is operator.getitem and u.args[1] == 0) for u in outs):
                    continue
            # one mask for the attentions whose masks are where(cond, a, b) of the same cond and fills
            if _is(mask, aten.where.self):
                fills = tuple((f.target, str(f.args), str(sorted(f.kwargs.items()))) if _is(f, aten.full.default) else f for f in mask.args[1:3])
                mask = masks.setdefault((mask.args[0], fills), mask)
            with graph.inserting_before(n):
                new = _new(graph, ops.grouped_attention.default, (a["query"], k[0], v[0], mask, float(a["scale"]), k[1]))
            for u in outs:
                u.replace_all_uses_with(new)
        graph.eliminate_dead_code()


class AttentionStepPass(_Pass):
    """The attention of a decode step over a static cache becomes attention_step: where the query is RMS norm and
    rotary embedding of a product's result, and the keys and values are graph inputs into which one new row (the
    norm and rotary embedding of another product's result; a third product's result) is written at a position that
    is a graph input too, and written back to the inputs at the end of the graph."""

    def __call__(self, graph):
        for n in list(graph.nodes):
            if not _is(n, ops.grouped_attention.default):
                continue
            q, kput, vput, mask, scale, groups = n.args
            kw_, vw_ = _match_row_write(kput), _match_row_write(vput)
            if kw_ is None or vw_ is None or kw_[1] is not vw_[1] or kw_[0] is vw_[0]:
                self._no(n, "keys and values are not one row written into two graph inputs at one position")
                continue
            keys, pos, krows, _ = kw_
            values, _, vrows, _ = vw_
            sk = _shape(keys)
            if sk is None or _shape(values) != sk:
                self._no(n, "shapes of the cache")
                continue
            B, HK, L, D = sk
            # the writes go back into the inputs, and nothing else reads the inputs or the written tensors
            kback, vback = _copy_back(graph, kput, keys), _copy_back(graph, vput, values)
            if kback is None or vback is None or set(keys.users) != {kput, kback} or set(values.users) != {vput, vback}:
                self._no(n, "the written cache is not copied back, or the inputs are read elsewhere")
                continue
            if len(kput.users) != 2 or len(vput.users) != 2:
                self._no(n, "the written cache is read elsewhere")
                continue
            qr, kr = _match_rope(q), _match_rope(krows)
            if qr is None or kr is None:
                self._no(n, "no rotary embedding of the query or of the new key")
                continue
            (qx, C, S), (kx, C2, S2) = qr, kr
            if not self._same(C, C2) or not self._same(S, S2):
                self._no(n, "query and key are rotated by different tensors")
                continue
            sc = _shape(C)
            if sc is None or _shape(S) != sc or math.prod(sc) not in (D, B * D) or sc[-1] != D or _dtype(C) != _dtype(keys) or _dtype(S) != _dtype(keys):
                self._no(n, "shape or dtype of cos and sin")
                continue
            # [B, 1, heads, D] permuted to [B, heads, 1, D]: the same memory
            qn, kn, vraw = self._unpermute(qx), self._unpermute(kx), self._unpermute(vrows)
            if qn is None or kn is None or vraw is None:
                self._no(n, "query, key or value is not a [B, 1, heads, D] permuted to [B, heads, 1, D]")
                continue
            qm, km = _match_rms_norm(qn), _match_rms_norm(kn)
            if qm is None or km is None:
                self._no(n, "no RMS norm of the query or of the new key")
                continue
            (qraw, qw, eps_q), (kraw, kw, eps_k) = qm, km
            if _shape(qraw) != (B, 1, HK * groups, D) or _shape(kraw) != (B, 1, HK, D) or _shape(vraw) != (B, 1, HK, D):
                self._no(n, "shapes of the products")
                continue
            if _shape(n) != (B, HK * groups, 1, D) or any(_dtype(t) != _dtype(keys) for t in (qraw, kraw, vraw, mask)):
                self._no(n, "dtypes")
                continue
            with graph.inserting_before(n):
                new = _new(graph, ops.attention_step.default, (qraw, kraw, vraw, qw, kw, C, S, keys, values, mask, pos,
                                                                       float(scale), eps_q, eps_k))
            n.replace_all_uses_with(new)
            graph.erase_node(kback)
            graph.erase_node(vback)
        graph.eliminate_dead_code()

    @staticmethod
    def _same(a, b):
        """Two nodes that are one value: the same node, or the same unsqueeze of the same node."""
        if a is b:
            return True
        return _is(a, aten.unsqueeze.default) and _is(b, aten.unsqueeze.default) and a.args[0] is b.args[0] and a.args[1] == b.args[1]

    @staticmethod
    def _unpermute(n):
        if not _is(n, aten.permute.default) or list(n.args[1]) != [0, 2, 1, 3]:
            return None
        src = n.args[0]
        s = _shape(src)
        return src if s is not None and len(s) == 4 and s[1] == 1 else None


def _match_product(n, max_weight):
    """n = mm(x, permute(W, [1, 0])) with W a graph input of [N, K]: (x, W)."""
    if not _is(n, aten.mm.default):
        return None
    x, wt = n.args
    if not _is(wt, aten.permute.default, aten.t.default) or (wt.target is aten.permute.default and list(wt.args[1]) != [1, 0]):
        return None
    w = wt.args[0]
    if not isinstance(w, Node) or w.op not in ("placeholder", "get_attr"):
        return None
    sx, sw = _shape(x), _shape(w)
    if sx is None or sw is None or len(sx) != 2 or len(sw) != 2 or sw[1] != sx[1] or sw[0] * sw[1] > max_weight:
        return None
    if _dtype(x) != _dtype(w) or sw[1] % 128 or sw[0] % 16 or sx[0] > 64:
        return None
    return x, w


def _source(x):
    """What a reshape to two dimensions is a view of (so that the products of one tensor are found together)."""
    while _is(x, aten.reshape.default, aten.view.default):
        x = x.args[0]
    return x


def _match_silu_mul(n):
    """n = silu(g) * u as Inductor's decompositions leave it: (f / (exp(-f) + 1)).to(dtype) * u with f = g.float():
    (g, u)."""
    if not _is(n, aten.mul.Tensor) or len(n.args) != 2:
        return None
    for act, u in (n.args, n.args[::-1]):
        if not isinstance(act, Node) or not isinstance(u, Node):
            continue
        dtype = _dtype(n)
        d = act if dtype == torch.float32 else _convert_of(act, dtype)
        if not _is(d, aten.div.Tensor):
            continue
        f, den = d.args
        if not _is(den, aten.add.Tensor) or den.args[1] != 1 or not _is(den.args[0], aten.exp.default):
            continue
        ng = den.args[0].args[0]
        if not _is(ng, aten.neg.default) or ng.args[0] is not f:
            continue
        g = f if dtype == torch.float32 else _convert_of(f, torch.float32)
        if g is None or _dtype(g) != dtype:
            continue
        return g, u
    return None


class SmallBatchLinearPass(_Pass):
    """x @ W.T with few rows of x and W a graph input (a weight) becomes a launch of the tensor-core kernel: the
    products of the same x one launch (two or three weights), silu(x @ G.T) * (x @ U.T) one launch, the others a
    launch each. Weights of more than MAX_WEIGHT elements stay with the library."""

    def __init__(self, max_weight=1 << 24):
        self.max_weight = max_weight

    def __call__(self, graph):
        found = {}
        for n in graph.nodes:
            m = _match_product(n, self.max_weight)
            if m is not None:
                found[n] = m
        taken = set()
        # the gated pairs first
        for n in list(graph.nodes):
            m = _match_silu_mul(n)
            if m is None:
                continue
            g, u = m
            gm, um = _source(g), _source(u)
            if gm not in found or um not in found or gm in taken or um in taken or gm is um:
                continue
            (xg, wg), (xu, wu) = found[gm], found[um]
            if _source(xg) is not _source(xu) or _shape(xg) != _shape(xu) or _shape(wg) != _shape(wu):
                continue
            if _shape(wg)[1] // 128 > 16 or not self._only_through_views(gm, g) or not self._only_through_views(um, u):
                continue
            with graph.inserting_before(n):
                new = _new(graph, ops.swiglu.default, (xg, wg, wu))
                out = _new(graph, aten.reshape.default, (new, list(_shape(n))))
            n.replace_all_uses_with(out)
            taken.update((gm, um))
        graph.eliminate_dead_code()
        # the others, grouped by what they multiply
        groups = {}
        for n in graph.nodes:
            if n in found and n not in taken and n.users:
                x, w = found[n]
                groups.setdefault((_source(x), _shape(x)), []).append(n)
        order = _order(graph)
        for members in groups.values():
            while members:
                part, members = members[:3], members[3:]
                first = min(part, key=order.get)
                x = found[first][0]
                ws = [found[n][1] for n in part]
                op = (ops.linear.default, ops.linear2.default, ops.linear3.default)[len(part) - 1]
                with graph.inserting_before(first):
                    new = _new(graph, op, (x, *ws))
                    outs = [new] if len(part) == 1 else [_new(graph, operator.getitem, (new, i)) for i in range(len(part))]
                for n, o in zip(part, outs):
                    n.replace_all_uses_with(o)
        graph.eliminate_dead_code()

    @staticmethod
    def _only_through_views(product, end):
        """PRODUCT is used only through one chain of reshapes that ends in END (or in END's conversion to float32)."""
        n = product
        while n is not end:
            if len(n.users) != 1:
                return False
            n = next(iter(n.users))
            if n is end:
                return True
            if not _is(n, aten.reshape.default, aten.view.default):
                return False
        return True


_PLAIN = {}
_ADVANCE = {}


def _tables():
    if not _PLAIN:
        _PLAIN.update({ops.linear.default: ops.scaled_linear.default, ops.linear2.default: ops.scaled_linear2.default,
                       ops.linear3.default: ops.scaled_linear3.default, ops.swiglu.default: ops.scaled_swiglu.default})
        _ADVANCE.update({ops.linear.default: ops.linear_advance.default, ops.linear_add_norm.default: ops.linear_add_norm_advance.default})


class NormResidualPass(_Pass):
    """h = residual + (a small product), then the RMS norm of h, then small products of the normalized rows: the
    add moves into the product's launch, which also leaves z = weight * h and partial sums of h * h; the products
    of the normalized rows become scaled products of z (the norm's own launch is gone, and so is the add's)."""

    def __call__(self, graph):
        _tables()
        for n in list(graph.nodes):
            if not _is(n, aten.add.Tensor) or len(n.args) != 2:
                continue
            for resid, y in (n.args, n.args[::-1]):
                lin = _source(y) if isinstance(y, Node) else None
                if _is(lin, ops.linear.default) and isinstance(resid, Node) and resid is not y:
                    break
            else:
                continue
            sh, sl = _shape(n), _shape(lin)
            if sh is None or sl is None or _shape(resid) != sh or math.prod(sh) != math.prod(sl) or sh[-1] != sl[-1] or sl[1] % 16:
                self._no(n, "shapes")
                continue
            if not SmallBatchLinearPass._only_through_views(lin, n) or _dtype(resid) != _dtype(lin):
                self._no(n, "the product is used elsewhere")
                continue
            # the norm of h: found from h's conversion to float32 (or, in float32, from the pow)
            norm = self._norm_of(n)
            if norm is None:
                self._no(n, "no single RMS norm of the sum")
                continue
            out, w, eps = norm
            # every use of the normalized rows is the x of a small product, through reshapes to [rows, N]
            users, ok = [], True
            for u in out.users:
                if _is(u, aten.reshape.default, aten.view.default) and _shape(u) == sl and u.users \
                        and all(c.target in _PLAIN and c.args[0] is u for c in u.users):
                    users.extend(u.users)
                else:
                    ok = False
            if not ok or not users:
                self._no(n, "the normalized rows are used by something that is not a small product")
                continue
            x, wt = lin.args
            with graph.inserting_before(lin):
                r2 = _new(graph, aten.reshape.default, (resid, list(sl)))
                new = _new(graph, ops.linear_add_norm.default, (x, wt, r2, w))
                h2, z, sums = (_new(graph, operator.getitem, (new, i)) for i in range(3))
                h = _new(graph, aten.reshape.default, (h2, list(sh)))
            order = _order(graph)
            if order[resid] > order[lin]:
                # the residual is computed behind the product: the new nodes go behind it
                for node in (r2, new, h2, z, sums, h):
                    n.prepend(node)
            for c in set(users):
                with graph.inserting_before(c):
                    s = _new(graph, _PLAIN[c.target], (z, sums, eps, *c.args[1:]))
                c.replace_all_uses_with(s)
            n.replace_all_uses_with(h)
            graph.eliminate_dead_code()

    @staticmethod
    def _norm_of(h):
        """(out, weight, eps) where OUT is the one RMS norm of H in the graph: h -> float32 -> * rsqrt -> dtype -> * weight."""
        cands = []
        plain = _dtype(h) == torch.float32
        for f in [h] if plain else [u for u in h.users if _convert_of(u, torch.float32) is h]:
            for m in f.users:
                if not _is(m, aten.mul.Tensor):
                    continue
                for c in [m] if plain else list(m.users):
                    for out in c.users:
                        got = _match_rms_norm(out)
                        if got is not None and got[0] is h and all(out is not o for o, _, _ in cands):
                            cands.append((out, got[1], got[2]))
        return cands[0] if len(cands) == 1 else None


class CounterAdvancePass(_Pass):
    """pos += c for a 0-dim int64 graph input (a cache's position, written back at the end of the graph) is folded
    into the launch of a small product that comes after every reader of the position: a kernel of its own less."""

    def __call__(self, graph):
        _tables()
        order = _order(graph)
        nodes = list(graph.nodes)
        for cp in nodes:
            if not _is(cp, aten.copy_.default) or cp.users:
                continue
            pos, add = cp.args[:2]
            if not isinstance(pos, Node) or pos.op != "placeholder" or _shape(pos) != () or _dtype(pos) != torch.int64:
                continue
            if not _is(add, aten.add.Tensor) or add.args[0] is not pos or type(add.args[1]) is not int or set(add.users) != {cp}:
                continue
            if abs(add.args[1]) >= 1 << 31:
                continue
            readers = [u for u in pos.users if u is not add and u is not cp]
            last = max((order[u] for u in readers), default=-1)
            host = None
            for n in nodes[last + 1:]:
                if n.op == "call_function" and n.target in _ADVANCE and n in order and order[n] > last and order[n] < order[cp]:
                    if _val(pos) is not None and _val(n.args[0]) is not None and _val(pos).device == _val(n.args[0]).device:
                        host = n
                        break
            if host is None:
                continue
            with graph.inserting_before(host):
                new = _new(graph, _ADVANCE[host.target], (*host.args, pos, add.args[1]))
            host.replace_all_uses_with(new)
            graph.erase_node(host)
            graph.erase_node(cp)
            graph.erase_node(add)
            order = _order(graph)
            nodes = list(graph.nodes)


class PairPass(_Pass):
    """A product that ends a block (linear_add_norm) and the scaled products of its normalized rows right behind it
    (the three of an attention, or the gated pair) become ONE launch (the pair kernel): the second product's
    weights are loaded while the first is computed. The operator computes what the two computed, bit for bit, and
    still returns h, z and the partial sums; where the kernel does not cover the call it runs the two."""

    def __call__(self, graph):
        fused = {(ops.linear_add_norm.default, ops.scaled_linear3.default): ops.pair_linear3.default,
                 (ops.linear_add_norm_advance.default, ops.scaled_linear3.default): ops.pair_linear3_advance.default,
                 (ops.linear_add_norm.default, ops.scaled_swiglu.default): ops.pair_swiglu.default,
                 (ops.linear_add_norm_advance.default, ops.scaled_swiglu.default): ops.pair_swiglu_advance.default}
        for n in list(graph.nodes):
            if not _is(n, ops.linear_add_norm.default, ops.linear_add_norm_advance.default):
                continue
            order = _order(graph)
            items = {}
            for u in n.users:
                if _is(u, operator.getitem) and u.args[1] not in items:
                    items[u.args[1]] = u
            if len(items) != len(n.users) or 1 not in items or 2 not in items:
                self._no(n, "its outputs are not taken apart once each")
                continue
            z, sums = items[1], items[2]
            cs = [c for c in z.users if c.op == "call_function" and (n.target, c.target) in fused
                  and c.args[0] is z and c.args[1] is sums and type(c.args[2]) is float]
            if len(cs) != 1:
                self._no(n, "not exactly one scaled product of three weights or gated pair behind it")
                continue
            c = cs[0]
            weights = c.args[3:]
            # the second product is computed where the first is: its weights must be there already, and nothing
            # between the two may use (write) them
            if not all(isinstance(a, Node) and order[a] < order[n] and
                       all(u is c or not order[n] < order[u] < order[c] for u in a.users) for a in weights):
                self._no(n, "a weight of the second product is made or used between the two")
                continue
            if c.target is ops.scaled_linear3.default and not all(_is(u, operator.getitem) for u in c.users):
                self._no(n, "the second product's outputs are not taken apart")
                continue
            with graph.inserting_before(n):
                # (nothing is touched ahead yet: TouchAheadPass fills these in)
                new = _new(graph, fused[(n.target, c.target)], (*n.args, c.args[2], *weights, *[n.args[1]] * TOUCH_SLOTS, 0))
                if "val" not in new.meta:
                    graph.erase_node(new)
                    self._no(n, "no value for the pair")
                    continue
                for i, old in items.items():
                    item = _new(graph, operator.getitem, (new, i))
                    item.meta.update(old.meta)
                    old.replace_all_uses_with(item)
                if c.target is ops.scaled_swiglu.default:
                    item = _new(graph, operator.getitem, (new, 3))
                    item.meta.update(c.meta)
                    c.replace_all_uses_with(item)
                else:
                    for old in list(c.users):
                        item = _new(graph, operator.getitem, (new, 3 + old.args[1]))
                        item.meta.update(old.meta)
                        old.replace_all_uses_with(item)
            # only what was replaced is erased
            for old in list(c.users):
                graph.erase_node(old)
            graph.erase_node(c)
            for old in items.values():
                graph.erase_node(old)
            graph.erase_node(n)


class TouchAheadPass(_Pass):
    """A pair's first product is through before its second: for that time its 64 blocks have nothing to do. They ask
    for what the launches behind the pair read (weights, the cache's keys and values: inputs of the graph of 64 KB
    or more, the next launch's first), so that those launches find it in the device's L2 cache: a product's time
    is what one multiprocessor loads from memory, and a step reads every weight once, so nothing it reads is in
    that cache otherwise. This pass only names the tensors, in the order they are read; how much of them a pair
    has the time to ask for is the launch's to say (TOUCH_SHARE). Only reads; what the graph computes is untouched.
    (The attention's blocks have no time over: asked to do the same, they made the step slower.)"""

    def __init__(self, ahead=2):
        self.ahead = ahead

    def __call__(self, graph):
        pairs = (ops.pair_linear3.default, ops.pair_linear3_advance.default, ops.pair_swiglu.default,
                 ops.pair_swiglu_advance.default)
        launches = [n for n in graph.nodes if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
                    and n.target._schema.name.startswith("small_batch::")]
        taken = set()
        for i, n in enumerate(launches):
            if n.target not in pairs or n.args[-1] != 0:
                continue
            ts = []
            for later in launches[i + 1:i + 1 + self.ahead]:
                for a in later.args:
                    if not isinstance(a, Node) or a.op != "placeholder" or a in taken or a in n.args or a in ts:
                        continue
                    shape, dtype = _shape(a), _dtype(a)
                    if shape is None:
                        continue
                    if math.prod(shape) * dtype.itemsize >= 1 << 16 and len(ts) < TOUCH_SLOTS:
                        ts.append(a)
            if ts:
                taken.update(ts)
                n.args = (*n.args[:-TOUCH_SLOTS - 1], *ts, *[n.args[1]] * (TOUCH_SLOTS - len(ts)), len(ts))


class QuadPass(_Pass):
    """A gated pair (pair_swiglu: the product that ends the attention block, and the MLP's gated product) and the
    pair of three right behind it whose first product reads the gated product and adds to the first pair's h
    (pair_linear3: the MLP's last product, and the next attention's three) become ONE launch (the quad kernel):
    every block works twice, so the second pair's weights are asked for while the first pair is still at work. The
    operator returns what the two returned, bit for bit; where the kernel does not cover the call it runs the two."""

    def __call__(self, graph):
        fused = {ops.pair_swiglu.default: ops.quad.default, ops.pair_swiglu_advance.default: ops.quad_advance.default}
        for p2 in list(graph.nodes):
            if not _is(p2, ops.pair_linear3.default):
                continue
            x2, wd, resid2 = p2.args[:3]
            y, h = _source(x2), _source(resid2)
            if not (_is(y, operator.getitem) and _is(h, operator.getitem) and y.args[0] is h.args[0]
                    and y.args[1] == 3 and h.args[1] == 0 and y.args[0].target in fused):
                continue
            p1 = y.args[0]
            if _shape(x2) is None or _shape(x2) != _shape(y) or _shape(resid2) != _shape(h) or _dtype(x2) != _dtype(y):
                self._no(p2, "its x or its residual is not the first pair's y or h as it is")
                continue
            items1, items2 = {}, {}
            for node, items in ((p1, items1), (p2, items2)):
                for u in node.users:
                    if _is(u, operator.getitem) and u.args[1] not in items:
                        items[u.args[1]] = u
            if len(items1) != len(p1.users) or len(items2) != len(p2.users):
                self._no(p2, "the pairs' outputs are not taken apart once each")
                continue
            order = _order(graph)
            # the second pair is computed where the first is: what it reads besides the first pair's results must
            # be there already, and nothing between the two may use (write) it
            others = [a for a in (p2.args[1], *p2.args[3:]) if isinstance(a, Node)]
            if not all(order[a] < order[p1] and all(u is p2 or not order[p1] < order[u] < order[p2] for u in a.users)
                       for a in others):
                self._no(p2, "an operand of the second pair is made or used between the two")
                continue
            with graph.inserting_before(p1):
                new = _new(graph, fused[p1.target], (*p1.args, p2.args[1], *p2.args[3:]))
                if "val" not in new.meta:
                    graph.erase_node(new)
                    self._no(p2, "no value for the quad")
                    continue
                for items, base in ((items1, 0), (items2, 4)):
                    for i, old in items.items():
                        item = _new(graph, operator.getitem, (new, base + i))
                        item.meta.update(old.meta)
                        old.replace_all_uses_with(item)
            # only what was replaced is erased
            for old in items2.values():
                graph.erase_node(old)
            graph.erase_node(p2)
            for old in items1.values():
                graph.erase_node(old)
            graph.erase_node(p1)


class Passes(_Pass):
    """The passes of this module, in order, as one pass."""

    def __init__(self, max_weight=1 << 24, norm=True, pair=True, touch=True, quad=True):
        self.max_weight, self.norm, self.pair, self.touch, self.quad = max_weight, norm, pair, touch, quad

    def __call__(self, graph):
        GroupedAttentionPass()(graph)
        AttentionStepPass()(graph)
        SmallBatchLinearPass(self.max_weight)(graph)
        if self.norm:
            NormResidualPass()(graph)
        CounterAdvancePass()(graph)
        if self.pair:
            PairPass()(graph)
            if self.touch:
                TouchAheadPass()(graph)
            if self.quad:
                QuadPass()(graph)


def passes(max_weight=1 << 24, norm=True, pair=True, touch=True, quad=True):
    """For torch._inductor.config.post_grad_custom_pre_pass. MAX_WEIGHT: the largest weight (in elements) whose
    products go to the tensor-core kernel (the default leaves a vocabulary's projection with the library)."""
    return Passes(max_weight, norm, pair, touch, quad)
