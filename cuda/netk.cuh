// Whole-network inference kernel (self-play and engine; training uses model.cuh): one block evaluates one position from the compact
// observation to the VAL / POL rows before the last MLP; a second small kernel finishes 36
// positions per block. Nothing but weights is read from global memory in between:
//   residual stream   registers, fp32 (as in training): warp w owns features 16w .. 16w+15 of all
//                     tokens, exactly the mma accumulator layout of the out- and down-projections,
//                     which therefore accumulate straight onto it
//   activations       shared memory, fp16, [feature][72 tokens] with 144-byte rows (the 8 rows an
//                     ldmatrix reads hit 8 different bank groups)
//   weights           packed in mma A-fragment order (pack_frag_k), one 16-byte load per lane and
//                     16 x 16 tile, reused for the 9 token tiles
// GEMMs are "weights as A (m = output features), activations as B (n = tokens)", fp16 with fp16
// accumulation: on GeForce twice the tensor-core rate of bf16 / fp32 accumulation, and more accurate
// here (10 mantissa bits against bf16's 7). LayerNorm, softmax and the residual are fp32.
// Loads of a phase's weights are issued a phase ahead (nk_fetch): an L2 round trip costs ~600 cycles.
// Within a phase all smem loads come before the first store: the compiler cannot reorder them past
// a possibly aliasing store, and each would cost a full smem round trip.
#pragma once
#include "model.cuh"

namespace model {

constexpr int NW = 8, NTT = 9, NTOK = 72, RB = NTOK * 2;  // warps, token tiles, padded tokens, row bytes
constexpr int TAIL_POS = NTOK / 2;                         // positions per block of the tail kernel
constexpr int PH_LD = 68;                                  // [token][channel] row stride of z2
constexpr int CS_LD = 74;                                  // [channel][token] row stride of cos / sin (fp16)
constexpr int SM_H = 0, SM_Q = 128 * RB, SM_K = 2 * SM_Q, SM_V = 3 * SM_Q, SM_CS = 4 * SM_Q,
              SM_SN = SM_CS + PT * CS_LD * 2, SM_LAM = SM_SN + PT * CS_LD * 2, NK_SMEM = SM_LAM + NSQ * 8 * 4;  // 95 KB
constexpr int TK_SMEM = SM_CS;
// scratch reusing Q / K / V while they are free
constexpr int SM_RED = SM_V, SM_STAT = SM_RED + NW * 160 * 4, SM_RN = SM_STAT + NTOK * 8;
constexpr int SM_Z2 = SM_Q, SM_P = SM_K, SM_GATE = SM_P + 16 * RB, SM_NL = SM_GATE + NSQ * 4 * 4;
constexpr float LOG2E = 1.4426950408889634f;

struct NetW {  // device pointers, by value
  const uint4 *embed, *pos[L], *wu[L], *qkv[L], *out[L], *up[L], *down[L];
  const float *embed_b, *special;
  struct {
    const float *ln1_s, *ln1_b, *ln2_s, *ln2_b, *qkv_b, *out_b, *up_b, *down_b, *bu, *conv, *bg, *lt, *bd;
  } l[L];
};

// src [K, N] fp32 (row stride ld, rows >= Ks and columns >= Ns are zero) -> A fragments
// [N / 16][K / 16][lane]: a[0], a[1] = outputs g, g + 8 at inputs 2c, 2c+1; a[2], a[3] at inputs + 8
__global__ void pack_frag_k(const float* src, int Ks, int Ns, int ld, int K, int N, uint4* dst) {
  const int i = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (i >= K / 16 * (N / 16) * 32) return;
  const int lane = i & 31, ks = (i >> 5) % (K / 16), mt = (i >> 5) / (K / 16), g = lane >> 2, c = lane & 3;
  auto at = [&](int k, int n) { return k < Ks && n < Ns ? src[(long)k * ld + n] : 0.f; };
  auto pr = [&](int k, int n) {
    __half2 v = __floats2half2_rn(at(k, n), at(k + 1, n));
    return *(uint32_t*)&v;
  };
  const int k = ks * 16 + 2 * c, n = mt * 16 + g;
  dst[i] = make_uint4(pr(k, n), pr(k, n + 8), pr(k + 8, n), pr(k + 8, n + 8));
}

#ifdef NK_PROF  // cycles per phase (one block, thread 0; counters in smem), printed by test_model
static __device__ unsigned long long nk_prof[32];
constexpr int SM_PROF = NK_SMEM;
#define NK_T(i)                                                          \
  do {                                                                   \
    __syncthreads();                                                     \
    if (block_thread() == 0) {                                              \
      unsigned* q_ = (unsigned*)(sm + SM_PROF);                          \
      const unsigned t_ = clock();                                       \
      if (i) q_[i] += t_ - q_[0];                                        \
      else for (int k_ = 1; k_ < 32; k_++) q_[k_] = 0u;                  \
      q_[0] = clock();                                                   \
    }                                                                    \
  } while (0)
#define NK_PROF_END()                                                    \
  if (cuda::block.rank_as<int>(cuda::grid) == 3 && block_thread() == 0)                               \
    for (int k_ = 1; k_ < 32; k_++) nk_prof[k_] += ((unsigned*)(sm + SM_PROF))[k_];
constexpr int NK_SMEM_ALLOC = NK_SMEM + 128;
#else
#define NK_T(i) ((void)0)
#define NK_PROF_END() ((void)0)
constexpr int NK_SMEM_ALLOC = NK_SMEM;
#endif

__device__ __forceinline__ uint32_t nk_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldt_x4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldt_x2(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void ldn_x4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t nk_movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ float ex2_hw(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// log2(1 + e^x) = softplus(x) * log2 e
__device__ __forceinline__ float softplus_hw(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(1.f + ex2_hw(LOG2E * fminf(x, 80.f))));
  return y;
}
__device__ __forceinline__ float sigmoid_hw(float x) { return __frcp_rn(1.f + ex2_hw(-LOG2E * x)); }

__device__ __forceinline__ uint32_t packh(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *(uint32_t*)&v;
}
__device__ __forceinline__ uint32_t h2u(__half2 v) { return *(uint32_t*)&v; }
__device__ __forceinline__ __half2 u2h(uint32_t v) { return *(__half2*)&v; }
__device__ __forceinline__ __half2 dup2(float v) { return __float2half2_rn(v); }
// tanh-GELU on packed fp16
__device__ __forceinline__ __half2 gelu2(__half2 a) {
  const float k = 0.7978845608028654f;
  const __half2 h = __hmul2(a, dup2(0.5f));
  const __half2 u = __hmin2(__hmax2(a, dup2(-8.f)), dup2(8.f));  // a^3 must not overflow
  const __half2 t = __hmul2(u, __hfma2(__hmul2(u, u), dup2(k * 0.044715f), dup2(k)));
  return __hfma2(h, h2tanh_approx(t), h);
}
// accumulator: d[0] = (row g, columns 2c, 2c+1), d[1] = (row g + 8, ..)
__device__ __forceinline__ void mmah(uint32_t* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// B fragments (k = features 16 ks .., n = token tiles T0 .. T0 + NT) of a [feature][token] matrix
template <int NT>
__device__ __forceinline__ void ld_tokens(uint32_t base, int lane, int ks, int t0, uint32_t (&b)[NT][2]) {
  const int r = (lane & 7) + (lane & 8), pr = lane >> 4;
  const uint32_t a = base + (ks * 16 + r) * RB + t0 * 16;
#pragma unroll
  for (int j = 0; j + 1 < NT; j += 2) ldt_x4(a + (j + pr) * 16, b[j]);
  if (NT & 1) ldt_x2(a + (NT - 1) * 16, b[NT - 1]);
}

typedef uint32_t AccH[NTT][2];

// weight fragments in flight for NM output tiles, PF inner steps ahead
template <int NM, int PF>
struct Frags {
  uint4 f[PF][NM];
};
template <int NM, int PF>
__device__ __forceinline__ void nk_fetch(Frags<NM, PF>& fr, const uint4* const (&w)[NM], int lane) {
#pragma unroll
  for (int p = 0; p < PF; p++)
#pragma unroll
    for (int m = 0; m < NM; m++) fr.f[p][m] = w[m][p * 32 + lane];
}

// acc[i] += W_tile[i] . X for this warp's NM output tiles; the first NQ tiles only see token tile 8
// (NQ = NM: nothing else is loaded either)
template <int KS, int NQ = 0, int NM, int PF>
__device__ __forceinline__ void nk_gemm(AccH (&acc)[NM], Frags<NM, PF>& fr, const uint4* const (&w)[NM], uint32_t x,
                                        int lane) {
  static_assert(KS % PF == 0);
#pragma unroll 1
  for (int k0 = 0; k0 < KS; k0 += PF)
#pragma unroll
    for (int p = 0; p < PF; p++) {
      const int ks = k0 + p;
      uint32_t a[NM][4], b[NTT][2];
#pragma unroll
      for (int m = 0; m < NM; m++) {
        const uint4 v = fr.f[p][m];
        a[m][0] = v.x; a[m][1] = v.y; a[m][2] = v.z; a[m][3] = v.w;
      }
      if (k0 + PF < KS)
#pragma unroll
        for (int m = 0; m < NM; m++) fr.f[p][m] = w[m][(ks + PF) * 32 + lane];
      if (NQ == NM) ldt_x2(x + (ks * 16 + (lane & 15)) * RB + (NTT - 1) * 16, b[NTT - 1]);
      else ld_tokens<NTT>(x, lane, ks, 0, b);
#pragma unroll
      for (int j = 0; j < NTT; j++)
#pragma unroll
        for (int m = 0; m < NM; m++)
          if (m >= NQ || j == NTT - 1) mmah(acc[m][j], a[m], b[j]);
    }
}

// sums over g (lanes with equal c) of v[NV], NV = 8 * M: butterfly reduce-scatter, lane (g, c) ends
// up with the totals of indices rs_base(g) .. + M
template <int NV>
__device__ __forceinline__ void reduce_scatter8(float (&v)[NV], int g) {
  int n = NV / 2;
#pragma unroll
  for (int s = 0; s < 3; s++) {
    const bool hi = g >> s & 1;
#pragma unroll
    for (int i = 0; i < NV / 2; i++)
      if (i < n) {
        const float lo_v = v[i], hi_v = v[i + n];
        v[i] = (hi ? hi_v : lo_v) + cuda::device::warp_shuffle_xor(hi ? lo_v : hi_v, 4 << s).data;
      }
    n /= 2;
  }
}
template <int NV>
__device__ __forceinline__ int rs_base(int g) {
  return (g & 1) * (NV / 2) + (g >> 1 & 1) * (NV / 4) + (g >> 2) * (NV / 8);
}

struct LnP {  // LayerNorm parameters of this thread's features f, f + 8
  float g0, g1, b0, b1;
};
__device__ __forceinline__ LnP ln_fetch(const float* __restrict__ gs, const float* __restrict__ bs, int f) {
  return LnP{gs[f], gs[f + 8], bs[f], bs[f + 8]};
}

// h = (LN(x) * g + b) * s into smem H (fp16). POS: partial sums of h^2 per token for the l2 normaliser
template <bool POS>
__device__ __forceinline__ void nk_ln(const float (&x)[NTT][4], char* sm, const LnP& pr, float s, int tid) {
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  float* red = (float*)(sm + SM_RED);
  float2* stat = (float2*)(sm + SM_STAT);
  {
    float v[40];
#pragma unroll
    for (int j = 0; j < NTT; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        v[2 * j + e] = x[j][e] + x[j][2 + e];
        v[20 + 2 * j + e] = x[j][e] * x[j][e] + x[j][2 + e] * x[j][2 + e];
      }
    v[18] = v[19] = v[38] = v[39] = 0.f;
    reduce_scatter8<40>(v, g);
    float* dst = red + w * 160 + c * 40 + rs_base<40>(g);
#pragma unroll
    for (int i = 0; i < 5; i++) dst[i] = v[i];
  }
  const int feat = w * 16 + g;
  const float g0 = pr.g0 * s, g1 = pr.g1 * s, b0 = pr.b0 * s, b1 = pr.b1 * s;
  __syncthreads();
  if (tid < NTOK) {
    const int j = tid >> 3, tc = (tid & 7) >> 1, e = tid & 1;
    float su = 0.f, sq = 0.f;
#pragma unroll
    for (int k = 0; k < NW; k++) {
      su += red[k * 160 + tc * 40 + 2 * j + e];
      sq += red[k * 160 + tc * 40 + 20 + 2 * j + e];
    }
    const float mean = su * (1.f / D), var = fmaxf(sq * (1.f / D) - mean * mean, 0.f);
    stat[tid] = make_float2(mean, rsqrtf(var + LN_EPS));
  }
  __syncthreads();
  char* h = sm + SM_H + feat * RB + 4 * c;
  float oo[24];
  float4 st[NTT];
#pragma unroll
  for (int j = 0; j < NTT; j++) st[j] = *(const float4*)(stat + 8 * j + 2 * c);
  uint32_t out[NTT][2];
#pragma unroll
  for (int j = 0; j < NTT; j++) {
    const float2 s0 = make_float2(st[j].x, st[j].y), s1 = make_float2(st[j].z, st[j].w);
    const float o0 = (x[j][0] - s0.x) * s0.y * g0 + b0, o1 = (x[j][1] - s1.x) * s1.y * g0 + b0;
    const float o2 = (x[j][2] - s0.x) * s0.y * g1 + b1, o3 = (x[j][3] - s1.x) * s1.y * g1 + b1;
    out[j][0] = packh(o0, o1);
    out[j][1] = packh(o2, o3);
    if (POS && j < 8) {
      oo[2 * j] = o0 * o0 + o2 * o2;
      oo[2 * j + 1] = o1 * o1 + o3 * o3;
    }
  }
#pragma unroll
  for (int j = 0; j < NTT; j++) {
    *(uint32_t*)(h + j * 16) = out[j][0];
    *(uint32_t*)(h + 8 * RB + j * 16) = out[j][1];
  }
  if (POS) {
#pragma unroll
    for (int i = 16; i < 24; i++) oo[i] = 0.f;
    reduce_scatter8<24>(oo, g);
    float* dst = (float*)(sm + SM_RN) + w * 96 + c * 24 + rs_base<24>(g);
#pragma unroll
    for (int i = 0; i < 3; i++) dst[i] = oo[i];
  }
  __syncthreads();
}

// Selective RoPE module: h -> CS, SN[channel][token] = cos, sin of the phases, LAM[token][2H] (x log2 e)
struct PosP {
  uint4 p[8];        // all inner steps of the projection tile
  uint4 wu;
  float bu0, bu1, bg, bd0, bd1, kc[3][3], lt;
};
__device__ __forceinline__ void pos_fetch(PosP& q, const NetW& W, int l, int tid) {
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2;
#pragma unroll
  for (int i = 0; i < 8; i++) q.p[i] = W.pos[l][((w & 1) * 8 + i) * 32 + lane];
  q.wu = W.wu[l][(w & 3) * 32 + lane];
  const int ch = (w & 3) * 16 + g;
  q.bu0 = W.l[l].bu[ch];
  q.bu1 = W.l[l].bu[ch + 8];
  q.bg = W.l[l].bg[g & 3];
  q.bd0 = W.l[l].bd[(g + 4) & 7];
  q.bd1 = 0.f;
  const int cc = tid & 63;
  const bool row = (cc & 15) < PA;
  const float* cv = W.l[l].conv + cc;
#pragma unroll
  for (int a = 0; a < 3; a++)  // [across + 1][along + 1]
#pragma unroll
    for (int b = 0; b < 3; b++) q.kc[a][b] = cv[(row ? a * 3 + b : b * 3 + a) * PT];
  q.lt = W.l[l].lt[cc];
}
__device__ __forceinline__ void nk_pos(const PosP& pp, char* sm, uint32_t sb, int tid) {
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  {  // P = h . wpos, 2 output tiles x 4 token groups (2 tiles each), scaled by the l2 normaliser
    const int mt = w & 1, t0 = (w >> 1) * 2;
    const float* rp = (const float*)(sm + SM_RN) + c * 24 + 2 * t0;
    float qs[4] = {1e-6f, 1e-6f, 1e-6f, 1e-6f};
#pragma unroll
    for (int k = 0; k < NW; k++)
#pragma unroll
      for (int i = 0; i < 4; i++) qs[i] += rp[k * 96 + i];
    uint32_t acc[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
      const uint32_t a[4] = {pp.p[ks].x, pp.p[ks].y, pp.p[ks].z, pp.p[ks].w};
      uint32_t b[4];
      ldt_x4(sb + SM_H + (ks * 16 + (lane & 15)) * RB + (t0 + (lane >> 4)) * 16, b);
      mmah(acc[0], a, b);
      mmah(acc[1], a, b + 2);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int tok = 8 * (t0 + j) + 2 * c;
      const float r[2] = {rsqrtf(qs[2 * j]), rsqrtf(qs[2 * j + 1])};
      const float2 lo2 = __half22float2(u2h(acc[j][0])), hi2 = __half22float2(u2h(acc[j][1]));
      const float av[4] = {lo2.x, lo2.y, hi2.x, hi2.y};
      if (mt == 0) {
        *(uint32_t*)(sm + SM_P + g * RB + tok * 2) = packh(av[0] * r[0], av[1] * r[1]);
        *(uint32_t*)(sm + SM_P + (g + 8) * RB + tok * 2) = packh(av[2] * r[0], av[3] * r[1]);
      } else {  // columns 0-3 phase gate, 4-11 decay gate
        float* gate = (float*)(sm + SM_GATE);
        float* nl = (float*)(sm + SM_NL);
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const float lo = av[e] * r[e];
          if (g < 4) {
            gate[(tok + e) * 4 + g] = sigmoid_hw(lo + pp.bg);
            nl[(tok + e) * 8 + g + 4] = softplus_hw(-(av[2 + e] * r[e] + pp.bd0));
          } else {
            nl[(tok + e) * 8 + g - 4] = softplus_hw(-(lo + pp.bd0));
          }
        }
      }
    }
  }
  __syncthreads();
  NK_T(3);
  {  // z2 = z1 . wu + bu, 4 channel tiles x 2 token halves
    const int mt = w & 3, t0 = (w >> 2) * 4;
    const uint32_t a[4] = {pp.wu.x, pp.wu.y, pp.wu.z, pp.wu.w};
    const int ch = mt * 16 + g;
    uint32_t b[4][2];
    ld_tokens<4>(sb + SM_P, lane, 0, t0, b);
    float* z2 = (float*)(sm + SM_Z2);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t h[2] = {0u, 0u};
      mmah(h, a, b[j]);
      const float2 lo2 = __half22float2(u2h(h[0])), hi2 = __half22float2(u2h(h[1]));
      const float acc[4] = {lo2.x + pp.bu0, lo2.y + pp.bu0, hi2.x + pp.bu1, hi2.y + pp.bu1};
      const int tok = 8 * (t0 + j) + 2 * c;
      z2[tok * PH_LD + ch] = acc[0];
      z2[(tok + 1) * PH_LD + ch] = acc[1];
      z2[tok * PH_LD + ch + 8] = acc[2];
      z2[(tok + 1) * PH_LD + ch + 8] = acc[3];
    }
    if (tid < 64) {  // decay prefix sums, channel k = h * 2 + axis (0: along the row)
      const int k = tid & 7, ln = tid >> 3, st = k & 1 ? 8 : 1, t = k & 1 ? ln : ln * 8;
      const float* nl = (const float*)(sm + SM_NL) + k;
      float* lam = (float*)(sm + SM_LAM) + k;
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = nl[(t + i * st) * 8];
#pragma unroll
      for (int i = 1; i < 8; i++) v[i] += v[i - 1];
#pragma unroll
      for (int i = 0; i < 8; i++) lam[(t + i * st) * 8] = v[i];
    }
  }
  __syncthreads();
  NK_T(4);
  {  // depthwise 3x3 conv, silu, gate, prefix sums along the channel's axis: thread = channel x 2 lines
    const int ch = tid & 63, l0 = 2 * (tid >> 6), hh = ch >> 4;
    const bool row = (ch & 15) < PA;
    const int ss = row ? 1 : 8, sl = row ? 8 : 1;  // token strides along / across the line
    const float* z2 = (const float*)(sm + SM_Z2) + ch;
    const float* gate = (const float*)(sm + SM_GATE) + hh;
    __half *cs = (__half*)(sm + SM_CS) + ch * CS_LD, *sns = (__half*)(sm + SM_SN) + ch * CS_LD;
    const float(&kc)[3][3] = pp.kc;
    const float sc = __expf(pp.lt);
    float z[4][10], gt[2][8];  // lines l0 - 1 .. l0 + 2, positions -1 .. 8
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int ln = l0 - 1 + i;
      z[i][0] = z[i][9] = 0.f;
#pragma unroll
      for (int p = 0; p < 8; p++) z[i][p + 1] = ln >= 0 && ln < 8 ? z2[(ln * sl + p * ss) * PH_LD] : 0.f;
    }
#pragma unroll
    for (int q = 0; q < 2; q++)
#pragma unroll
      for (int p = 0; p < 8; p++) gt[q][p] = gate[((l0 + q) * sl + p * ss) * 4];
    __half co[2][8], si[2][8];
#pragma unroll
    for (int q = 0; q < 2; q++) {
      float run = 0.f;
#pragma unroll
      for (int p = 0; p < 8; p++) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 3; i++)
#pragma unroll
          for (int k = 0; k < 3; k++) a += z[q + i][p + k] * kc[i][k];
        run += a * sigmoid_hw(a) * gt[q][p];
        float sn, cn;
        fast_sincos(run * sc, &sn, &cn);
        co[q][p] = __float2half(cn);
        si[q][p] = __float2half(sn);
      }
    }
#pragma unroll
    for (int q = 0; q < 2; q++)
#pragma unroll
      for (int p = 0; p < 8; p++) {
        const int t = (l0 + q) * sl + p * ss;
        cs[t] = co[q][p];
        sns[t] = si[q][p];
      }
  }
  __syncthreads();
}

// (lo, hi) = tiles dims 0-15 / 16-31 of head hh: q or k, rotated and scaled by `scale` -> smem
template <int T0, bool SCALE>
__device__ __forceinline__ void nk_store_rot(const AccH& lo, const AccH& hi, const float (&bias)[4], char* dst,
                                             const char* sm, int hh, int g, int c) {
  const __half2 bi[4] = {dup2(bias[0]), dup2(bias[1]), dup2(bias[2]), dup2(bias[3])};
  const __half2 scl = dup2(0.17677669529663687f * LOG2E);  // log2 e / sqrt(DH): S comes out in log2 units
  const __half* cs = (const __half*)(sm + SM_CS) + (hh * NP + g) * CS_LD + 2 * c;
  const __half* sn = (const __half*)(sm + SM_SN) + (hh * NP + g) * CS_LD + 2 * c;
  __half2 rc[8][2], rs[8][2];
  if (T0 < 8)
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        rc[j][e] = *(const __half2*)(cs + e * 8 * CS_LD + 8 * j);
        rs[j][e] = *(const __half2*)(sn + e * 8 * CS_LD + 8 * j);
      }
#pragma unroll
  for (int j = T0; j < NTT; j++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      __half2 u = __hadd2(u2h(lo[j][e]), bi[e]), v = __hadd2(u2h(hi[j][e]), bi[2 + e]);
      if (SCALE) { u = __hmul2(u, scl); v = __hmul2(v, scl); }
      if (j < 8) {
        const __half2 co = rc[j & 7][e], si = rs[j & 7][e];
        const __half2 r1 = __hfma2(u, co, __hneg2(__hmul2(v, si))), r2 = __hfma2(u, si, __hmul2(v, co));
        u = r1;
        v = r2;
      }
      char* d = dst + (g + 8 * e) * RB + j * 16 + 4 * c;
      *(uint32_t*)d = h2u(u);
      *(uint32_t*)(d + 16 * RB) = h2u(v);
    }
}
__device__ __forceinline__ void nk_store(const AccH& x, float b0, float b1, char* dst, int g, int c) {
  const __half2 h0 = dup2(b0), h1 = dup2(b1);
#pragma unroll
  for (int j = 0; j < NTT; j++) {
    *(uint32_t*)(dst + g * RB + j * 16 + 4 * c) = h2u(__hadd2(u2h(x[j][0]), h0));
    *(uint32_t*)(dst + (g + 8) * RB + j * 16 + 4 * c) = h2u(__hadd2(u2h(x[j][1]), h1));
  }
}

// one 16-query tile of head hh: O fragments [4 dim tiles][4]
__device__ __forceinline__ void nk_attn_tile(const char* sm, uint32_t sb, int hh, int rt, int lane,
                                             const uint32_t (&kf)[2][NTT][2], uint32_t (&o)[4][2]) {
  const int g = lane >> 2, c = lane & 3, r = lane & 7, m = lane >> 3;
  float s[NTT][4];
  {
    uint32_t qa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ks++)
      ldt_x4(sb + SM_Q + (hh * DH + ks * 16 + (m >> 1) * 8 + r) * RB + (2 * rt + (m & 1)) * 16, qa[ks]);
    if (rt == 4) qa[0][1] = qa[0][3] = qa[1][1] = qa[1][3] = 0u;
#pragma unroll
    for (int j = 0; j < NTT; j++) {
      uint32_t h[2] = {0u, 0u};
      mmah(h, qa[0], kf[0][j]);
      mmah(h, qa[1], kf[1][j]);
      const float2 lo = __half22float2(u2h(h[0])), hi = __half22float2(u2h(h[1]));
      s[j][0] = lo.x; s[j][1] = lo.y; s[j][2] = hi.x; s[j][3] = hi.y;
    }
  }
  const float2* lam = (const float2*)(sm + SM_LAM) + hh;
  float2 l0 = make_float2(0.f, 0.f), l1 = l0;
  if (rt < 4) { l0 = lam[(rt * 16 + g) * 4]; l1 = lam[(rt * 16 + g + 8) * 4]; }
  float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
  for (int j = 0; j < NTT; j++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float a0 = s[j][e], a1 = s[j][2 + e];
      if (j == 8) {
        if (c) a0 = a1 = -INFINITY;  // tokens 66 ..
      } else if (rt < 4) {
        const float2 lk = lam[(8 * j + 2 * c + e) * 4];
        a0 -= fabsf(l0.x - lk.x) + fabsf(l0.y - lk.y);
        a1 -= fabsf(l1.x - lk.x) + fabsf(l1.y - lk.y);
      }
      s[j][e] = a0;
      s[j][2 + e] = a1;
      m0 = fmaxf(m0, a0);
      m1 = fmaxf(m1, a1);
    }
#pragma unroll
  for (int i = 1; i < 4; i <<= 1) {
    m0 = fmaxf(m0, cuda::device::warp_shuffle_xor(m0, i).data);
    m1 = fmaxf(m1, cuda::device::warp_shuffle_xor(m1, i).data);
  }
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int j = 0; j < NTT; j++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      s0 += s[j][e] = ex2_hw(s[j][e] - m0);
      s1 += s[j][2 + e] = ex2_hw(s[j][2 + e] - m1);
    }
#pragma unroll
  for (int i = 1; i < 4; i <<= 1) {
    s0 += cuda::device::warp_shuffle_xor(s0, i).data;
    s1 += cuda::device::warp_shuffle_xor(s1, i).data;
  }
  const float i0 = __frcp_rn(s0), i1 = __frcp_rn(s1);
#pragma unroll
  for (int n = 0; n < 4; n++) o[n][0] = o[n][1] = 0u;
#pragma unroll
  for (int st = 0; st < 5; st++) {
    uint32_t pa[4] = {packh(s[2 * st][0] * i0, s[2 * st][1] * i0), packh(s[2 * st][2] * i1, s[2 * st][3] * i1), 0u, 0u};
    if (st < 4) {
      pa[2] = packh(s[2 * st + 1][0] * i0, s[2 * st + 1][1] * i0);
      pa[3] = packh(s[2 * st + 1][2] * i1, s[2 * st + 1][3] * i1);
    }
#pragma unroll
    for (int n = 0; n < 4; n += 2) {
      uint32_t v[4];
      const int tt = st < 4 ? 2 * st + (m & 1) : 8;
      ldn_x4(sb + SM_V + (hh * DH + (n + (m >> 1)) * 8 + r) * RB + tt * 16, v);
      if (st == 4) v[1] = v[3] = 0u;
      mmah(o[n], pa, v);
      mmah(o[n + 1], pa, v + 2);
    }
  }
}

template <int NM>
__device__ __forceinline__ void nk_zero(AccH (&a)[NM]) {
#pragma unroll
  for (int m = 0; m < NM; m++)
#pragma unroll
    for (int j = 0; j < NTT; j++) a[m][j][0] = a[m][j][1] = 0u;
}

// x += W . X + bias on the residual (this warp's feature tile)
template <int KS, int PF>
struct ResP {
  const uint4* w[1];
  Frags<1, PF> fr;
  float b0, b1;
  __device__ __forceinline__ void fetch(const uint4* W, const float* __restrict__ bias, int tid) {
    const int wi = tid >> 5, lane = tid & 31, f = wi * 16 + (lane >> 2);
    w[0] = W + wi * KS * 32;
    nk_fetch(fr, w, lane);
    b0 = bias[f];
    b1 = bias[f + 8];
  }
  template <int T0 = 0>  // first token tile (0 or 8)
  __device__ __forceinline__ void run(float (&x)[NTT][4], uint32_t src, int lane) {
    AccH a[1];
    nk_zero(a);
    nk_gemm<KS, T0 ? 1 : 0>(a, fr, w, src, lane);
#pragma unroll
    for (int j = T0; j < NTT; j++) {
      const float2 lo = __half22float2(u2h(a[0][j][0])), hi = __half22float2(u2h(a[0][j][1]));
      x[j][0] += lo.x + b0; x[j][1] += lo.y + b0; x[j][2] += hi.x + b1; x[j][3] += hi.y + b1;
    }
  }
};
template <int PF>
struct OutP {  // fetched before the attention: out-projection and LN2
  ResP<8, PF> out;
  LnP ln2;
  __device__ __forceinline__ void fetch(const NetW& W, int l, int tid) {
    out.fetch(W.out[l], W.l[l].out_b, tid);
    ln2 = ln_fetch(W.l[l].ln2_s, W.l[l].ln2_b, (tid >> 5) * 16 + ((tid & 31) >> 2));
  }
};

// attention output in smem H -> residual, LN2, MLP -> residual. next: called before the down-projection
// T0 = 8: only token tile 8 (VAL, POL); PF: inner steps fetched ahead (few tiles per step need more)
template <int T0, int PF, class F>
__device__ __forceinline__ void nk_out_mlp(const NetW& W, int l, float sc, OutP<PF>& op, float (&x)[NTT][4], char* sm,
                                           uint32_t sb, int tid, F next) {
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint4* const wu[2] = {W.up[l] + 2 * w * 8 * 32, W.up[l] + (2 * w + 1) * 8 * 32};
  Frags<2, PF> fu;
  nk_fetch(fu, wu, lane);
  float bu[4];
#pragma unroll
  for (int i = 0; i < 4; i++) bu[i] = W.l[l].up_b[2 * w * 16 + g + 8 * i];
  op.out.template run<T0>(x, sb + SM_H, lane);
  NK_T(9);
  nk_ln<false>(x, sm, op.ln2, sc, tid);
  NK_T(10);
  ResP<16, PF> dn;
  {
    AccH a[2];
    nk_zero(a);
    if (T0) dn.fetch(W.down[l], W.l[l].down_b, tid);
    nk_gemm<8, T0 ? 2 : 0>(a, fu, wu, sb + SM_H, lane);
    if (!T0) dn.fetch(W.down[l], W.l[l].down_b, tid);
    next();
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const __half2 b0 = dup2(bu[2 * m]), b1 = dup2(bu[2 * m + 1]);
      char* d = sm + SM_Q + ((2 * w + m) * 16 + g) * RB + 4 * c;
#pragma unroll
      for (int j = T0; j < NTT; j++) {
        *(uint32_t*)(d + j * 16) = h2u(gelu2(__hadd2(u2h(a[m][j][0]), b0)));
        *(uint32_t*)(d + 8 * RB + j * 16) = h2u(gelu2(__hadd2(u2h(a[m][j][1]), b1)));
      }
    }
  }
  __syncthreads();
  NK_T(11);
  dn.template run<T0>(x, sb + SM_Q, lane);
  NK_T(12);
}

// The network on one position (obs, or a dense [T, NFP] bf16 observation: tests). FULL: x[8] (lanes
// c = 0: rows VAL, POL of features f, f + 8) ends as the final residual. Otherwise the last MLP is left
// to net_tail_k: x[8] is the residual before it and rows 2 blockIdx + {0, 1} of og get the last
// attention output (fp16).
template <bool FULL>
__device__ __forceinline__ void nk_body(const NetW& W, const chess::ObsC* obs, const bf16* dense, __half* og,
                                        char* sm, float (&x)[NTT][4]) {
  const uint32_t sb = nk_smem(sm);
  const int tid = block_thread(), w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int hh = w >> 1, feat = w * 16 + g;
  ResP<8, 4> emb;
  emb.fetch(W.embed, W.embed_b, tid);
  LnP ln1 = ln_fetch(W.l[0].ln1_s, W.l[0].ln1_b, feat);
  float spc[4] = {0.f, 0.f, 0.f, 0.f};
  if (c == 0) { spc[0] = W.special[feat]; spc[1] = W.special[D + feat]; spc[2] = W.special[feat + 8]; spc[3] = W.special[D + feat + 8]; }
  PosP pp;
  pos_fetch(pp, W, 0, tid);

  // ---- embedding: dense observation [plane][token] in smem, then a GEMM onto the residual
  NK_T(0);
  if (dense) {
    for (int i = tid; i < 128 * NTOK; i += NW * 32) {
      const int f = i / NTOK, t = i % NTOK;
      ((__half*)sm)[i] = __float2half(t < NSQ ? __bfloat162float(dense[t * NFP + f]) : 0.f);
    }
  } else {
#pragma unroll 4
    for (int i = tid; i < SM_Q / 4; i += NW * 32) ((uint32_t*)sm)[i] = 0u;
    const chess::ObsC& o = *obs;
    __syncthreads();
    const __half one = __float2half(1.f);
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const int i = tid + q * NW * 32, slot = i >> 6, t = i & 63, pc = o.boards[slot][(t & 7) * 8 + 7 - (t >> 3)];
      if (pc) ((__half*)sm)[(slot * 14 + (pc > 0 ? pc - 1 : 5 - pc)) * NTOK + t] = one;
    }
    const int rep = o.rep1, cas = o.castling;
    const float col = o.color, stp = (float)o.step / (float)chess::MAX_STEPS, hm = (float)o.halfmove / 100.f;
    for (int i = tid; i < 23 * 32; i += NW * 32) {
      const int p = i >> 5, t = 2 * (i & 31);
      int f;
      float v;
      if (p < 16) { f = (p >> 1) * 14 + 12 + (p & 1); v = (rep >> (p >> 1) & 1) == (p & 1) ? 1.f : 0.f; }
      else {
        f = 96 + p;
        v = f == 112 ? col : f == 113 ? stp : f < 118 ? (float)(cas >> (f - 114) & 1) : hm;
      }
      *(uint32_t*)((__half*)sm + f * NTOK + t) = packh(v, v);
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NTT; j++) x[j][0] = x[j][1] = x[j][2] = x[j][3] = 0.f;
  emb.run(x, sb + SM_H, lane);
  x[8][0] = spc[0]; x[8][1] = spc[1]; x[8][2] = spc[2]; x[8][3] = spc[3];
  __syncthreads();
  NK_T(1);

#pragma unroll 1
  for (int l = 0; l < L; l++) {
    const float sc = rsqrtf((float)(l + 1));
    const bool last = l == L - 1;
    nk_ln<true>(x, sm, ln1, sc, tid);
    NK_T(2);
    // q / k / v tiles of this warp: even warps q and the first half of v; odd k and the second half.
    // Last layer: only the VAL / POL queries are needed (even: q on token tile 8, all of v; odd: k)
    const uint4* wq = W.qkv[l];
    const float* bq = W.l[l].qkv_b;
    auto tile = [&](int m) { return wq + m * 8 * 32; };
    const int part = w & 1;
    char *QK = sm + (part ? SM_K : SM_Q) + hh * DH * RB, *V = sm + SM_V + hh * DH * RB;
    const uint4* const wt[4] = {tile(part * 8 + 2 * hh), tile(part * 8 + 2 * hh + 1), tile(16 + 2 * hh + (last ? 0 : part)), tile(17 + 2 * hh)};
    const uint4* const wt3[3] = {wt[0], wt[1], wt[2]};
    const uint4* const wt2[2] = {wt[0], wt[1]};
    float bqk[4], bv[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      bqk[i] = bq[part * D + hh * DH + g + 8 * i];
      bv[i] = bq[2 * D + hh * DH + g + 8 * i];
    }
    Frags<3, 2> f3;
    Frags<4, 2> f4;
    Frags<2, 2> f2;
    if (!last) nk_fetch(f3, wt3, lane);
    else if (part) nk_fetch(f2, wt2, lane);
    else nk_fetch(f4, wt, lane);
    nk_pos(pp, sm, sb, tid);
    NK_T(6);
    if (!last) {
      AccH a[3];
      nk_zero(a);
      nk_gemm<8>(a, f3, wt3, sb + SM_H, lane);
      if (part) nk_store_rot<0, false>(a[0], a[1], bqk, QK, sm, hh, g, c);
      else nk_store_rot<0, true>(a[0], a[1], bqk, QK, sm, hh, g, c);
      nk_store(a[2], bv[2 * part], bv[2 * part + 1], V + 16 * part * RB, g, c);
    } else if (part) {
      AccH a[2];
      nk_zero(a);
      nk_gemm<8>(a, f2, wt2, sb + SM_H, lane);
      nk_store_rot<0, false>(a[0], a[1], bqk, QK, sm, hh, g, c);
    } else {
      AccH a[4];
      nk_zero(a);
      nk_gemm<8, 2>(a, f4, wt, sb + SM_H, lane);
      nk_store_rot<8, true>(a[0], a[1], bqk, QK, sm, hh, g, c);
      nk_store(a[2], bv[0], bv[1], V, g, c);
      nk_store(a[3], bv[2], bv[3], V + 16 * RB, g, c);
    }
    OutP<4> op;
    if (!last) op.fetch(W, l, tid);
    __syncthreads();
    NK_T(7);

    // ---- attention: warp = (head, half of the query tiles)
    if (!last || !(w & 1)) {
      uint32_t kf[2][NTT][2];
      ld_tokens<NTT>(sb + SM_K + hh * DH * RB, lane, 0, 0, kf[0]);
      ld_tokens<NTT>(sb + SM_K + hh * DH * RB, lane, 1, 0, kf[1]);
      uint32_t o[4][2];
      if (!last) {
        // 3 and 2 tiles: one warp of each kind per sub-core (warp mod 4)
        const int half = (w ^ w >> 2) & 1, nrt = half ? 2 : 3;
#pragma unroll 1
        for (int i = 0; i < nrt; i++) {
          const int rt = i == 2 ? 4 : 2 * half + i;
          nk_attn_tile(sm, sb, hh, rt, lane, kf, o);
          char* d = sm + SM_H + (hh * DH + g) * RB + rt * 32 + 4 * c;
#pragma unroll
          for (int n = 0; n < 4; n++) {
            *(uint32_t*)(d + n * 8 * RB) = nk_movt(o[n][0]);
            const uint32_t hi = nk_movt(o[n][1]);
            if (rt < 4) *(uint32_t*)(d + n * 8 * RB + 16) = hi;
          }
        }
      } else {
        nk_attn_tile(sm, sb, hh, 4, lane, kf, o);
        if constexpr (FULL) {
#pragma unroll
          for (int n = 0; n < 4; n++)
            *(uint32_t*)(sm + SM_H + (hh * DH + g + n * 8) * RB + 128 + 4 * c) = nk_movt(o[n][0]);
        } else if (g < 2) {
#pragma unroll
          for (int n = 0; n < 4; n++) *(uint32_t*)(og + (2l * cuda::block.rank_as<int>(cuda::grid) + g) * D + hh * DH + 8 * n + 2 * c) = o[n][0];
        }
      }
    }
    if (!FULL && last) break;
    __syncthreads();
    NK_T(8);
    if (last) {
      OutP<8> ol;
      ol.fetch(W, l, tid);
      nk_out_mlp<8>(W, l, sc, ol, x, sm, sb, tid, []() {});
      break;
    }
    nk_out_mlp<0>(W, l, sc, op, x, sm, sb, tid, [&]() {
      ln1 = ln_fetch(W.l[l + 1].ln1_s, W.l[l + 1].ln1_b, feat);
      pos_fetch(pp, W, l + 1, tid);
    });
  }
}

// og [2B, D] attention output of the last layer (fp16), xg [2B, D] residual before it (fp32)
__global__ void __launch_bounds__(NW * 32, 1)
    net_k(const NetW W, const chess::ObsC* __restrict__ obs, const bf16* __restrict__ dense, __half* __restrict__ og,
          float* __restrict__ xg) {
  extern __shared__ __align__(128) char nk_sm[];
  char* sm = nk_sm;
  const long b = cuda::block.rank_as<int>(cuda::grid);
  float x[NTT][4];
  nk_body<false>(W, obs + b, dense ? dense + b * T * NFP : nullptr, og, sm, x);
  const int lane = cuda::gpu_thread.rank_as<int>(cuda::warp), g = lane >> 2, c = lane & 3;
  if (c == 0) {
    float* d = xg + 2 * b * D + (block_thread() >> 5) * 16 + g;
    d[0] = x[8][0]; d[D] = x[8][1]; d[8] = x[8][2]; d[D + 8] = x[8][3];
  }
  NK_PROF_END();
}

// last layer's out-projection and MLP on the compact rows, 72 rows (36 positions) per block
__global__ void __launch_bounds__(NW * 32, 1)
    net_tail_k(const NetW W, const __half* __restrict__ og, const float* __restrict__ xg, int B, float* __restrict__ xf) {
  extern __shared__ __align__(128) char nk_sm[];
  char* sm = nk_sm;
  const uint32_t sb = nk_smem(sm);
  const int tid = block_thread(), w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int f = w * 16 + g, row0 = cuda::block.rank_as<int>(cuda::grid) * NTOK;
  float x[NTT][4];
#pragma unroll
  for (int j = 0; j < NTT; j++) {
    const int r = row0 + 8 * j + 2 * c;
    const bool in = r < 2 * B;
    const float* s = xg + (long)r * D + f;
    x[j][0] = in ? s[0] : 0.f; x[j][1] = in ? s[D] : 0.f; x[j][2] = in ? s[8] : 0.f; x[j][3] = in ? s[D + 8] : 0.f;
  }
  for (int i = tid; i < D * NTOK; i += NW * 32) {
    const int t = i / D, k = i % D;
    ((__half*)sm)[k * NTOK + t] = row0 + t < 2 * B ? og[(long)(row0 + t) * D + k] : __float2half(0.f);
  }
  __syncthreads();
  OutP<4> op;
  op.fetch(W, L - 1, tid);
  nk_out_mlp<0>(W, L - 1, rsqrtf((float)L), op, x, sm, sb, tid, []() {});
#pragma unroll
  for (int j = 0; j < NTT; j++) {
    const int r = row0 + 8 * j + 2 * c;
    if (r < 2 * B) {
      float* d = xf + (long)r * D + f;
      d[0] = x[j][0]; d[D] = x[j][1]; d[8] = x[j][2]; d[D + 8] = x[j][3];
    }
  }
}

// ---------------------------------------------------------------- heads on the legal moves only
struct HeadW {
  const float *polT, *polb, *valT, *valb;  // [NA, D], [NA], [3, D], [3]
};
inline HeadW head_w(const Model& m) { return {m.dv.polT, m.p(m.lay.pol_b), m.dv.valT, m.p(m.lay.val_b)}; }

// one warp: policy logit of move `base + lane` (-inf past n); pol: final POL row
__device__ __forceinline__ float move_logits(const HeadW& H, const float* pol, const int16_t* acts, int n, int base,
                                             int lane) {
  float4 xv[DK];
#pragma unroll
  for (int k = 0; k < DK; k++) xv[k] = *(const float4*)(pol + k * 128 + 4 * lane);
  float v[32];
  int mine = 0;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    v[i] = 0.f;
    if (base + i < n) {
      const int a = acts[base + i];
      if (i == lane) mine = a;
#pragma unroll
      for (int k = 0; k < DK; k++) {
        const float4 q = *(const float4*)(H.polT + (long)a * D + k * 128 + 4 * lane);
        v[i] += q.x * xv[k].x + q.y * xv[k].y + q.z * xv[k].z + q.w * xv[k].w;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 5; s++) {  // butterfly reduce-scatter: lane i ends with the sum of v[i]
    const int h = 16 >> s;
    const bool hi = lane & h;
#pragma unroll
    for (int i = 0; i < 16; i++)
      if (i < h) {
        const float lo_v = v[i], hi_v = v[i + h];
        v[i] = (hi ? hi_v : lo_v) + cuda::device::warp_shuffle_xor(hi ? lo_v : hi_v, h).data;
      }
  }
  return base + lane < n ? v[0] + H.polb[mine] : -INFINITY;
}
// one warp: P(win) - P(loss) from the final VAL row
__device__ __forceinline__ float value_head(const HeadW& H, const float* val, int lane) {
  float w[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < DP; k++) a += val[k * 32 + lane] * H.valT[i * D + k * 32 + lane];
    w[i] = warp_sum(a) + H.valb[i];
  }
  const float m = fmaxf(w[0], fmaxf(w[1], w[2]));
  const float a = __expf(w[0] - m), b = __expf(w[1] - m), c = __expf(w[2] - m);
  return (a - c) / (a + b + c);
}

// (re)pack the weights; hooked into Model::refresh
inline void netk_refresh(Model& m) {
  constexpr int NPT = 32;  // position projection columns, padded to two output tiles
  if (!m.netk) {
    const size_t per = (size_t)D * NPT + RK * PT + D * 3 * D + D * D + 2 * (size_t)D * DM;  // weights / layer
    uint4* q = (uint4*)m.mem.alloc<bf16>((size_t)NFP * D + L * per);
    auto w = std::make_shared<NetW>();
    auto take = [&](const uint4*& p, size_t n) { p = q; q += n / 8; };
    take(w->embed, (size_t)NFP * D);
    w->embed_b = m.p(m.lay.embed_b);
    w->special = m.p(m.lay.special);
    for (int l = 0; l < L; l++) {
      take(w->pos[l], D * NPT); take(w->wu[l], RK * PT); take(w->qkv[l], D * 3 * D);
      take(w->out[l], D * D); take(w->up[l], D * DM); take(w->down[l], DM * D);
      const LayerIdx& x = m.lay.ly[l];
      const PosParams pp = m.pos_params(l);
      w->l[l] = {m.p(x.ln1_s), m.p(x.ln1_b), m.p(x.ln2_s), m.p(x.ln2_b), m.p(x.qkv_b), m.p(x.out_b),
                 m.p(x.up_b), m.p(x.down_b), pp.bu, pp.conv, pp.bg, pp.lt, pp.bd};
    }
    m.netk = w;
  }
  const NetW& w = *m.netk;
  auto pack = [&](const float* src, int Ks, int Ns, int K, int N, const uint4* dst) {
    cuda::launch(m.st, cuda::distribute<256>(K / 16 * (N / 16) * 32), pack_frag_k, src, Ks, Ns, Ns, K, N,
                 const_cast<uint4*>(dst));
  };
  pack(m.p(m.lay.embed_k), NF, D, NFP, D, w.embed);
  for (int l = 0; l < L; l++) {
    const LayerIdx& x = m.lay.ly[l];
    pack(m.dv.wpos[l], D, NPOS, D, NPT, w.pos[l]);
    pack(m.p(x.ou_k), RK, PT, RK, PT, w.wu[l]);
    pack(m.p(x.qkv_k), D, 3 * D, D, 3 * D, w.qkv[l]);
    pack(m.p(x.out_k), D, D, D, D, w.out[l]);
    pack(m.p(x.up_k), D, DM, D, DM, w.up[l]);
    pack(m.p(x.down_k), DM, D, DM, D, w.down[l]);
  }
}

// weights for the inference kernels; call once after Model::init
inline void infer_init(Model& m) {
  m.on_refresh = netk_refresh;
  m.refresh();
}

// Inference: obs (compact; null: dense w.obs, tests) -> final VAL / POL rows w.xfs [2B, D]. The heads
// are applied by the consumer (pmcts.cuh write_priors_k: legal moves only) or by infer_heads.
inline void forward_infer(Model& m, Work& w, int B, cuda::stream_ref s, const chess::ObsC* obs) {
  const NetW& nw = *m.netk;
  cuda::launch(s, blocks<NW * 32>(B, shared_bytes<NK_SMEM_ALLOC>()), net_k, nw,
               obs, obs ? nullptr : w.obs, w.og, w.xgf);
  cuda::launch(s,
               blocks<NW * 32>(cdiv(B, TAIL_POS), shared_bytes<NK_SMEM_ALLOC>()),
               net_tail_k, nw, w.og, w.xgf, B, w.xfs);
}

// all policy logits w.pol [B, NA] and w.wdl [B, 3] from w.xfs (tests, benchmarks)
inline void infer_heads(Model& m, Work& w, int B, cuda::stream_ref s) {
  const Layout& lay = m.lay;
  linear_fwd(m.gemm, s, B, D, 3, w.xfs, CUDA_R_32F, 2 * D, m.p(lay.val_k), CUDA_R_32F, w.wdl, CUDA_R_32F, 3,
             m.p(lay.val_b));
  linear_fwd(m.gemm, s, B, D, NA, w.xfs + D, CUDA_R_32F, 2 * D, m.p(lay.pol_k), CUDA_R_32F, w.pol, CUDA_R_32F, NA,
             m.p(lay.pol_b));
}

}  // namespace model
