// CUDA implementation of train/model.py (ChessTransformer), forward + backward + AdamW.
//
// Layout: a batch of B positions is R = 66 * B token rows (64 squares in observation order,
// then VAL, POL). Residual stream fp32; LN outputs, qkv, attention output and MLP activations
// bf16; big matmuls on tensor cores through cublasLt (bf16 in, fp32 accumulate). The Selective
// RoPE module, the heads, LayerNorm and softmax are fp32, as in the JAX model.
#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <mma.h>
#include <type_traits>
#include "chess.cuh"
#include "common.cuh"
#include "gemm.cuh"

namespace model {

// Model size: build with make D=... L=... (must match train/model.py ModelConfig for the JAX tools).
#ifndef PMCTS_D
#define PMCTS_D 128
#endif
#ifndef PMCTS_L
#define PMCTS_L 4
#endif
constexpr int D = PMCTS_D, L = PMCTS_L, DH = 32, H = D / DH, NP = DH / 2, PA = NP / 2, DM = 2 * D, RK = 16;
constexpr int T = 66, NSQ = 64, NA = 4672, NF = 119, NFP = 128;
constexpr int NPOS = RK + H + 2 * H;  // [omega_down | phase_gate | decay_gate] columns
constexpr int DK = D / 128;           // float4 chunks per lane in the warp-per-row kernels
constexpr int DP = D / 32;            // 32-wide column parts
constexpr int PT = H * NP;            // phase channels = threads of pos_fwd_k / pos_bwd_k
static_assert(D % 128 == 0 && D <= 256, "D: 128 or 256 (kernels specialise on these)");
static_assert(NPOS % 4 == 0, "NPOS");
static_assert(PT >= 32 + 2 * H && PT <= 1024, "pos kernels: thread layout");
constexpr float LN_EPS = 1e-6f;

// ============================================================================ parameters

struct Tensor {
  std::string name;
  std::vector<int> shape;
  size_t off, n;
  bool decay;  // AdamW weight decay mask (ndim >= 2, not "special"), as in train.py
};

struct LayerIdx {
  int ln1_s, ln1_b, od_k, ou_k, ou_b, conv_k, pg_k, pg_b, lt, dg_k, dg_b;
  int qkv_k, qkv_b, out_k, out_b, ln2_s, ln2_b, up_k, up_b, down_k, down_b;
};

struct Layout {
  std::vector<Tensor> t;
  size_t total = 0;
  int embed_k, embed_b, special, val_k, val_b, pol_k, pol_b;
  LayerIdx ly[L];

  int add(const std::string& name, std::vector<int> shape) {
    size_t n = 1;
    for (int s : shape) n *= s;
    const bool decay = shape.size() >= 2 && name != "special";
    t.push_back({name, shape, total, n, decay});
    total += (n + 63) / 64 * 64;  // 256-byte aligned tensors
    return (int)t.size() - 1;
  }
  Layout() {
    embed_k = add("embed/kernel", {NF, D});
    embed_b = add("embed/bias", {D});
    special = add("special", {2, D});
    for (int l = 0; l < L; l++) {
      const std::string p = "block" + std::to_string(l) + "/";
      LayerIdx& x = ly[l];
      x.ln1_s = add(p + "ln1/scale", {D});
      x.ln1_b = add(p + "ln1/bias", {D});
      x.od_k = add(p + "pos/omega_down/kernel", {D, RK});
      x.ou_k = add(p + "pos/omega_up/kernel", {RK, H * NP});
      x.ou_b = add(p + "pos/omega_up/bias", {H * NP});
      x.conv_k = add(p + "pos/omega_conv/kernel", {3, 3, 1, H * NP});
      x.pg_k = add(p + "pos/phase_gate/kernel", {D, H});
      x.pg_b = add(p + "pos/phase_gate/bias", {H});
      x.lt = add(p + "pos/log_temp", {H, NP});
      x.dg_k = add(p + "pos/decay_gate/kernel", {D, 2 * H});
      x.dg_b = add(p + "pos/decay_gate/bias", {2 * H});
      x.qkv_k = add(p + "attn/qkv/kernel", {D, 3 * D});
      x.qkv_b = add(p + "attn/qkv/bias", {3 * D});
      x.out_k = add(p + "attn/out/kernel", {D, D});
      x.out_b = add(p + "attn/out/bias", {D});
      x.ln2_s = add(p + "ln2/scale", {D});
      x.ln2_b = add(p + "ln2/bias", {D});
      x.up_k = add(p + "mlp/up/kernel", {D, DM});
      x.up_b = add(p + "mlp/up/bias", {DM});
      x.down_k = add(p + "mlp/down/kernel", {DM, D});
      x.down_b = add(p + "mlp/down/bias", {D});
    }
    val_k = add("val_head/kernel", {D, 3});
    val_b = add("val_head/bias", {3});
    pol_k = add("pol_head/kernel", {D, NA});
    pol_b = add("pol_head/bias", {NA});
  }
  size_t count() const {
    size_t c = 0;
    for (auto& x : t) c += x.n;
    return c;
  }
};

// bf16 copies of the tensor-core weights, rebuilt after every optimizer step
struct Derived {
  bf16* embed;           // [NFP, D], rows >= NF zero
  bf16* qkv[L];          // [D, 3D]
  bf16* out[L];          // [D, D]
  bf16* up[L];           // [D, DM]
  bf16* down[L];         // [DM, D]
  bf16* outT[L];         // [D, D] transposed (fused inference GEMMs)
  bf16* downT[L];        // [D, DM] transposed
  float* wpos[L];        // [D, NPOS] fp32
  bf16* embed_b;         // bf16 bias copies for the fused cublasLt epilogues
  bf16* qkv_b[L];
  bf16* out_b[L];
  bf16* up_b[L];
  bf16* down_b[L];
};

// ============================================================================ small kernels

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.f ? x : log1pf(__expf(x)); }
__device__ __forceinline__ float gelu_tanh(float x) {
  const float k = 0.7978845608028654f;
  return 0.5f * x * (1.f + tanhf(k * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float gelu_tanh_grad(float x) {
  const float k = 0.7978845608028654f;
  const float u = k * (x + 0.044715f * x * x * x), t = tanhf(u);
  return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * k * (1.f + 3.f * 0.044715f * x * x);
}

__global__ void cast_bf16_k(const float* src, bf16* dst, long n, long n_src) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(i < n_src ? src[i] : 0.f);
}

// src [K, N] fp32 -> dst [N, K] bf16
__global__ void transpose_bf16_k(const float* __restrict__ src, bf16* __restrict__ dst, int K, int N) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)K * N) return;
  const int n = (int)(i / K), k = (int)(i % K);
  dst[i] = __float2bfloat16(src[(long)k * N + n]);
}

__global__ void build_wpos_k(const float* od, const float* pg, const float* dg, float* w) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // D * NPOS
  if (i >= D * NPOS) return;
  const int r = i / NPOS, c = i % NPOS;
  w[i] = c < RK ? od[r * RK + c] : c < RK + H ? pg[r * H + c - RK] : dg[r * 2 * H + c - RK - H];
}

__global__ void split_wpos_grad_k(const float* gw, float* god, float* gpg, float* gdg) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D * NPOS) return;
  const int r = i / NPOS, c = i % NPOS;
  if (c < RK) god[r * RK + c] = gw[i];
  else if (c < RK + H) gpg[r * H + c - RK] = gw[i];
  else gdg[r * 2 * H + c - RK - H] = gw[i];
}

// dense observation [B*66, NFP] bf16 from compact observations (rows 64/65 and planes >= 119 zero)
__global__ void encode_obs_k(const chess::ObsC* obs, int B, bf16* out) {
  const int b = blockIdx.x;
  if (b >= B) return;
  __shared__ chess::ObsC o;
  for (int i = threadIdx.x; i < (int)sizeof(chess::ObsC) / 4; i += blockDim.x)
    ((uint32_t*)&o)[i] = ((const uint32_t*)(obs + b))[i];
  __syncthreads();
  for (int i = threadIdx.x; i < T * NFP; i += blockDim.x) {
    const int t = i / NFP, f = i % NFP;
    float v = 0.f;
    if (t < NSQ && f < NF) v = chess::obs_value(o, t >> 3, t & 7, f);
    out[(long)b * T * NFP + i] = __float2bfloat16(v);
  }
}

// dense observation from float PGX observations [B, 8, 8, 119] (tests)
__global__ void encode_obs_float_k(const float* obs, int B, bf16* out) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)B * T * NFP) return;
  const int f = (int)(i % NFP), t = (int)(i / NFP % T);
  const long b = i / ((long)T * NFP);
  out[i] = __float2bfloat16(t < NSQ && f < NF ? obs[(b * NSQ + t) * NF + f] : 0.f);
}

__global__ void set_special_k(float* x, const float* special, int B) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * 2 * D) return;
  const int b = i / (2 * D), j = i % (2 * D);
  x[((long)b * T + NSQ) * D + j] = special[j];
}

// LayerNorm (+ LayerNorm Scaling factor s) over D, one warp per row. Optional fused residual
// add first: x' = x + y (y bf16), written to xo (may alias x). Writes any of: bf16 output, fp32
// output, mean/rstd, rn = rsqrt(sum(out^2) + 1e-6) (the Selective RoPE l2 normaliser).
__global__ void ln_fwd_k(const float* x, const bf16* __restrict__ y, float* xo, int R, const float* __restrict__ g,
                         const float* __restrict__ bta, float s, bf16* hb, float* hf, float* mean_o, float* rstd_o,
                         float* rn_o) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= R) return;
  float4 v[DK];
#pragma unroll
  for (int k = 0; k < DK; k++) {
    const int c = k * 128 + lane * 4;
    v[k] = *(const float4*)(x + (long)row * D + c);
    if (y) {
      const __nv_bfloat162* yy = (const __nv_bfloat162*)(y + (long)row * D + c);
      const float2 a = __bfloat1622float2(yy[0]), b2 = __bfloat1622float2(yy[1]);
      v[k].x += a.x; v[k].y += a.y; v[k].z += b2.x; v[k].w += b2.y;
      *(float4*)(xo + (long)row * D + c) = v[k];
    }
  }
  float sum = 0.f, sq = 0.f;
#pragma unroll
  for (int k = 0; k < DK; k++) {
    sum += v[k].x + v[k].y + v[k].z + v[k].w;
    sq += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
  }
  sum = warp_sum(sum);
  sq = warp_sum(sq);
  const float mean = sum / D, var = fmaxf(sq / D - mean * mean, 0.f), rstd = rsqrtf(var + LN_EPS);
  float o[4 * DK], oo = 0.f;
#pragma unroll
  for (int k = 0; k < DK; k++) {
    const int c = k * 128 + lane * 4;
    const float xs[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      o[k * 4 + j] = ((xs[j] - mean) * rstd * g[c + j] + bta[c + j]) * s;
      oo += o[k * 4 + j] * o[k * 4 + j];
    }
  }
#pragma unroll
  for (int k = 0; k < DK; k++) {
    const int c = k * 128 + lane * 4;
    if (hb) {
      __nv_bfloat162* ob = (__nv_bfloat162*)(hb + (long)row * D + c);
      ob[0] = __floats2bfloat162_rn(o[k * 4], o[k * 4 + 1]);
      ob[1] = __floats2bfloat162_rn(o[k * 4 + 2], o[k * 4 + 3]);
    }
    if (hf) *(float4*)(hf + (long)row * D + c) = make_float4(o[k * 4], o[k * 4 + 1], o[k * 4 + 2], o[k * 4 + 3]);
  }
  if (lane == 0) {
    if (mean_o) mean_o[row] = mean;
    if (rstd_o) rstd_o[row] = rstd;
  }
  if (rn_o) {
    const float tot = warp_sum(oo);
    if (lane == 0) rn_o[row] = rsqrtf(tot + 1e-6f);
  }
}

// x = embed output (bf16) for square rows, special tokens for VAL/POL rows
__global__ void embed_init_k(const bf16* __restrict__ y, const float* __restrict__ special, float* x, int B) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)B * T * D) return;
  const int t = (int)(i / D % T), c = (int)(i % D);
  x[i] = t < NSQ ? __bfloat162float(y[i]) : special[(t - NSQ) * D + c];
}

// final residual add, VAL/POL rows only (all the heads read)
__global__ void final_add_k(const float* x, const bf16* __restrict__ y, float* xo, int B) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * 2 * D) return;
  const long r = (long)(i / (2 * D)) * T * D + NSQ * D + i % (2 * D);
  xo[r] = x[r] + __bfloat162float(y[r]);
}

// LayerNorm backward. dh: gradient w.r.t. the scaled output (fp32 [R,D]); optional pos term:
// g = dh - c[row] * h (h = scaled LN output, recomputed). Adds dx into dx, accumulates dgamma/dbeta.
__global__ void ln_bwd_k(const float* __restrict__ dh, const float* __restrict__ x, const float* __restrict__ mean,
                         const float* __restrict__ rstd, const float* __restrict__ g, const float* __restrict__ bta,
                         float s, const float* __restrict__ cvec, int R, float* dx, float* dg, float* db) {
  const int lane = threadIdx.x & 31;
  const int warps = gridDim.x * (blockDim.x >> 5);
  float acc_g[4 * DK] = {0}, acc_b[4 * DK] = {0};
  for (int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); row < R; row += warps) {
    const float mu = mean[row], rs = rstd[row], cc = cvec ? cvec[row] : 0.f;
    float xh[4 * DK], dy[4 * DK], dxh[4 * DK];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int k = 0; k < DK; k++) {
      const int c = k * 128 + lane * 4;
      const float4 xv = *(const float4*)(x + (long)row * D + c);
      const float4 dv = *(const float4*)(dh + (long)row * D + c);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w}, ds[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = k * 4 + j;
        xh[i] = (xs[j] - mu) * rs;
        float gh = ds[j];
        if (cc != 0.f) gh -= cc * (xh[i] * g[c + j] + bta[c + j]) * s;
        dy[i] = gh * s;
        dxh[i] = dy[i] * g[c + j];
        s1 += dxh[i];
        s2 += dxh[i] * xh[i];
        acc_g[i] += dy[i] * xh[i];
        acc_b[i] += dy[i];
      }
    }
    s1 = warp_sum(s1) / D;
    s2 = warp_sum(s2) / D;
#pragma unroll
    for (int k = 0; k < DK; k++) {
      const int c = k * 128 + lane * 4;
      float4* o = (float4*)(dx + (long)row * D + c);
      float4 ov = *o;
      ov.x += rs * (dxh[k * 4 + 0] - s1 - xh[k * 4 + 0] * s2);
      ov.y += rs * (dxh[k * 4 + 1] - s1 - xh[k * 4 + 1] * s2);
      ov.z += rs * (dxh[k * 4 + 2] - s1 - xh[k * 4 + 2] * s2);
      ov.w += rs * (dxh[k * 4 + 3] - s1 - xh[k * 4 + 3] * s2);
      *o = ov;
    }
  }
#pragma unroll
  for (int k = 0; k < DK; k++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int c = k * 128 + lane * 4 + j;
      atomicAdd(dg + c, acc_g[k * 4 + j]);
      atomicAdd(db + c, acc_b[k * 4 + j]);
    }
}

// column sums of a row-major [R, N] matrix into out[N] (+=). skip_special: ignore token rows 64/65.
template <class TT>
__global__ void colsum_k(const TT* __restrict__ y, int R, int N, int ld, bool skip_special, float* out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= N) return;
  const int rows_per = (R + gridDim.y - 1) / gridDim.y;
  const int r0 = blockIdx.y * rows_per, r1 = min(R, r0 + rows_per);
  float acc = 0.f;
  for (int r = r0; r < r1; r++) {
    if (skip_special && (r % T) >= NSQ) continue;
    acc += (float)y[(long)r * ld + c];
  }
  atomicAdd(out + c, acc);
}

__global__ void to_bf16_k(const float* x, bf16* y, long n) {
  const long i = (blockIdx.x * (long)blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  const float4 v = *(const float4*)(x + i);
  __nv_bfloat162* o = (__nv_bfloat162*)(y + i);
  o[0] = __floats2bfloat162_rn(v.x, v.y);
  o[1] = __floats2bfloat162_rn(v.z, v.w);
}

__global__ void gelu_k(const bf16* u, bf16* a, long n) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) a[i] = __float2bfloat16(gelu_tanh(__bfloat162float(u[i])));
}

__global__ void gelu_bwd_k(const bf16* u, bf16* da, long n) {  // da <- da * gelu'(u)
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) da[i] = __float2bfloat16(__bfloat162float(da[i]) * gelu_tanh_grad(__bfloat162float(u[i])));
}

// ============================================================================ Selective RoPE module

struct PosParams {
  const float *wu, *bu, *conv, *bg, *lt, *bd;
};

// one block per position, thread c = channel h * NP + p. P: [R, NPOS] raw (h @ Wpos), rn: [R].
// Writes phi [B, 64, H*NP] and lam [B, 64, 2H] (lam index h*2 + axis, axis 0 along file/row).
__global__ void __launch_bounds__(PT) pos_fwd_k(const float* __restrict__ P, const float* __restrict__ rn, PosParams pp,
                                                 float* __restrict__ phi, float* __restrict__ lam) {
  const int b = blockIdx.x, c = threadIdx.x, hh = c / NP, p = c % NP;
  __shared__ float z1[NSQ][RK];
  __shared__ float z2[NSQ][H * NP];
  __shared__ float gate[NSQ][H];
  const long row0 = (long)b * T;
  for (int i = c; i < NSQ * RK; i += PT) {
    const int t = i / RK, r = i % RK;
    z1[t][r] = P[(row0 + t) * NPOS + r] * rn[row0 + t];
  }
  for (int i = c; i < NSQ * H; i += PT) {
    const int t = i / H, k = i % H;
    gate[t][k] = sigmoidf(P[(row0 + t) * NPOS + RK + k] * rn[row0 + t] + pp.bg[k]);
  }
  __syncthreads();
  float wu[RK];
#pragma unroll
  for (int r = 0; r < RK; r++) wu[r] = pp.wu[r * H * NP + c];
  const float bu = pp.bu[c];
  for (int t = 0; t < NSQ; t++) {
    float a = bu;
#pragma unroll
    for (int r = 0; r < RK; r++) a += z1[t][r] * wu[r];
    z2[t][c] = a;
  }
  // thread c only touches column c from here on: no sync needed
  float kc[9];
#pragma unroll
  for (int i = 0; i < 9; i++) kc[i] = pp.conv[i * H * NP + c];
  const float sc = __expf(pp.lt[c]);
  float colrun[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 8; i++) {
    float run = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float a = 0.f;
#pragma unroll
      for (int di = -1; di <= 1; di++)
#pragma unroll
        for (int dj = -1; dj <= 1; dj++) {
          const int ii = i + di, jj = j + dj;
          if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) a += z2[ii * 8 + jj][c] * kc[(di + 1) * 3 + dj + 1];
        }
      const float om = a * sigmoidf(a) * gate[i * 8 + j][hh];
      float out;
      if (p < PA) { run += om; out = run; }
      else { colrun[j] += om; out = colrun[j]; }
      phi[((long)b * NSQ + i * 8 + j) * (H * NP) + c] = out * sc;
    }
  }
  if (c < 2 * H) {  // decay: channel k = h * 2 + axis
    const int axis = c & 1;
    float colr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 8; i++) {
      float run = 0.f;
      for (int j = 0; j < 8; j++) {
        const int t = i * 8 + j;
        const float g = P[(row0 + t) * NPOS + RK + H + c] * rn[row0 + t] + pp.bd[c];
        const float nl = softplusf(-g);
        float out;
        if (axis == 0) { run += nl; out = run; }
        else { colr[j] += nl; out = colr[j]; }
        lam[((long)b * NSQ + t) * 2 * H + c] = out;
      }
    }
  }
}

constexpr int POS_BWD_SMEM = (NSQ * RK + NSQ * H * NP + 2 * NSQ * H + NSQ * (NPOS + 1)) * 4;

struct PosGrads {
  float *wu, *bu, *conv, *bg, *lt, *bd;
};

// Backward of pos_fwd_k (recomputes the forward). dphi [B,64,PT], dlam [B,64,2H] ->
// dP [R, NPOS] (gradient w.r.t. raw P = h @ Wpos, i.e. already multiplied by rn), cvec [R]
// (the l2-normalisation term: dh -= cvec * h), and parameter grads (atomics).
__global__ void __launch_bounds__(PT) pos_bwd_k(const float* __restrict__ P, const float* __restrict__ rn, PosParams pp,
                                                 const float* __restrict__ dphi, const float* __restrict__ dlam,
                                                 float* __restrict__ dP, float* __restrict__ cvec, PosGrads gr) {
  const int b = blockIdx.x, c = threadIdx.x, hh = c / NP, p = c % NP;
  extern __shared__ float psm[];
  float(*z1)[RK] = (float(*)[RK])psm;
  float(*z2)[H * NP] = (float(*)[H * NP])(psm + NSQ * RK);  // forward z2, later reused for dz2
  float(*gate)[H] = (float(*)[H])(psm + NSQ * RK + NSQ * H * NP);
  float(*dgate)[H] = (float(*)[H])(psm + NSQ * RK + NSQ * H * NP + NSQ * H);
  float(*dPx)[NPOS + 1] = (float(*)[NPOS + 1])(psm + NSQ * RK + NSQ * H * NP + 2 * NSQ * H);
  const long row0 = (long)b * T;
  for (int i = c; i < NSQ * RK; i += PT) {
    const int t = i / RK, r = i % RK;
    z1[t][r] = P[(row0 + t) * NPOS + r] * rn[row0 + t];
  }
  for (int i = c; i < NSQ * H; i += PT) {
    const int t = i / H, k = i % H;
    gate[t][k] = sigmoidf(P[(row0 + t) * NPOS + RK + k] * rn[row0 + t] + pp.bg[k]);
    dgate[t][k] = 0.f;
  }
  __syncthreads();
  float wu[RK];
#pragma unroll
  for (int r = 0; r < RK; r++) wu[r] = pp.wu[r * H * NP + c];
  const float bu = pp.bu[c];
  for (int t = 0; t < NSQ; t++) {
    float a = bu;
#pragma unroll
    for (int r = 0; r < RK; r++) a += z1[t][r] * wu[r];
    z2[t][c] = a;
  }
  float kc[9];
#pragma unroll
  for (int i = 0; i < 9; i++) kc[i] = pp.conv[i * H * NP + c];
  const float sc = __expf(pp.lt[c]);
  // forward conv output (pre-silu) and omega, kept in registers (64 each)
  float zc[NSQ], om[NSQ];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float a = 0.f;
#pragma unroll
      for (int di = -1; di <= 1; di++)
#pragma unroll
        for (int dj = -1; dj <= 1; dj++) {
          const int ii = i + di, jj = j + dj;
          if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) a += z2[ii * 8 + jj][c] * kc[(di + 1) * 3 + dj + 1];
        }
      zc[i * 8 + j] = a;
      om[i * 8 + j] = a * sigmoidf(a) * gate[i * 8 + j][hh];
    }
  // phi = cumsum(om) * sc. dlt = sum dphi * phi; dcum = dphi * sc; dom = reverse cumsum(dcum)
  float dlt = 0.f;
  float dom[NSQ];
  if (p < PA) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float run = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        run += om[i * 8 + j];
        dlt += dphi[((long)b * NSQ + i * 8 + j) * (H * NP) + c] * run * sc;
      }
      float rrun = 0.f;
#pragma unroll
      for (int j = 7; j >= 0; j--) {
        rrun += dphi[((long)b * NSQ + i * 8 + j) * (H * NP) + c] * sc;
        dom[i * 8 + j] = rrun;
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float run = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        run += om[i * 8 + j];
        dlt += dphi[((long)b * NSQ + i * 8 + j) * (H * NP) + c] * run * sc;
      }
      float rrun = 0.f;
#pragma unroll
      for (int i = 7; i >= 0; i--) {
        rrun += dphi[((long)b * NSQ + i * 8 + j) * (H * NP) + c] * sc;
        dom[i * 8 + j] = rrun;
      }
    }
  }
  // om = silu(zc) * gate: dzc and dgate (reduced over the 16 channels of head hh)
  float dzc[NSQ];
#pragma unroll
  for (int t = 0; t < NSQ; t++) {
    const float sg = sigmoidf(zc[t]), sl = zc[t] * sg, gt = gate[t][hh];
    float dgt = dom[t] * sl;
    dzc[t] = dom[t] * gt * sg * (1.f + zc[t] * (1.f - sg));
#pragma unroll
    for (int o = 8; o; o >>= 1) dgt += __shfl_xor_sync(0xffffffffu, dgt, o, 16);
    if (p == 0) dgate[t][hh] = dgt;
  }
  // conv backward: dK and dz2 (dz2 overwrites z2 after everyone has used it: column c only)
  float dk[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int di = -1; di <= 1; di++)
#pragma unroll
        for (int dj = -1; dj <= 1; dj++) {
          const int ii = i + di, jj = j + dj;
          if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) dk[(di + 1) * 3 + dj + 1] += dzc[i * 8 + j] * z2[ii * 8 + jj][c];
        }
  float dz2[NSQ];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float a = 0.f;
#pragma unroll
      for (int di = -1; di <= 1; di++)
#pragma unroll
        for (int dj = -1; dj <= 1; dj++) {
          const int ii = i - di, jj = j - dj;  // output position whose window covers (i, j)
          if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) a += dzc[ii * 8 + jj] * kc[(di + 1) * 3 + dj + 1];
        }
      dz2[i * 8 + j] = a;
    }
  float dbu = 0.f, dwu[RK];
#pragma unroll
  for (int r = 0; r < RK; r++) dwu[r] = 0.f;
#pragma unroll
  for (int t = 0; t < NSQ; t++) {
    dbu += dz2[t];
#pragma unroll
    for (int r = 0; r < RK; r++) dwu[r] += z1[t][r] * dz2[t];
    z2[t][c] = dz2[t];
  }
  atomicAdd(gr.bu + c, dbu);
#pragma unroll
  for (int r = 0; r < RK; r++) atomicAdd(gr.wu + r * H * NP + c, dwu[r]);
#pragma unroll
  for (int i = 0; i < 9; i++) atomicAdd(gr.conv + i * H * NP + c, dk[i]);
  atomicAdd(gr.lt + c, dlt);
  __syncthreads();
  // dz1[t, r] = sum_c dz2[t, c] * Wu[r, c]
  for (int i = c; i < NSQ * RK; i += PT) {
    const int t = i / RK, r = i % RK;
    float a = 0.f;
    for (int cc = 0; cc < H * NP; cc++) a += z2[t][cc] * pp.wu[r * H * NP + cc];
    dPx[t][r] = a;
  }
  // gate pre-activation
  for (int i = c; i < NSQ * H; i += PT) {
    const int t = i / H, k = i % H;
    const float gt = gate[t][k];
    dPx[t][RK + k] = dgate[t][k] * gt * (1.f - gt);
  }
  // decay: dnl = reverse cumsum(dlam); nl = softplus(-g) -> dg = -dnl * sigmoid(-g)
  if (c < 2 * H) {
    const int axis = c & 1;
    for (int o = 0; o < 8; o++) {
      float rrun = 0.f;
      for (int q = 7; q >= 0; q--) {
        const int t = axis == 0 ? o * 8 + q : q * 8 + o;
        rrun += dlam[((long)b * NSQ + t) * 2 * H + c];
        const float g = P[(row0 + t) * NPOS + RK + H + c] * rn[row0 + t] + pp.bd[c];
        dPx[t][RK + H + c] = -rrun * sigmoidf(-g);
      }
    }
  }
  __syncthreads();
  // bias grads of gate / decay (sum over tokens)
  if (c < H) {
    float a = 0.f;
    for (int t = 0; t < NSQ; t++) a += dPx[t][RK + c];
    atomicAdd(gr.bg + c, a);
  } else if (c >= 32 && c < 32 + 2 * H) {
    float a = 0.f;
    for (int t = 0; t < NSQ; t++) a += dPx[t][RK + H + c - 32];
    atomicAdd(gr.bd + c - 32, a);
  }
  // outputs: dP_raw = dPx * rn; cvec = (sum_k dPx_k * P_raw_k) * rn^3
  for (int i = c; i < T * NPOS; i += PT) {
    const int t = i / NPOS, k = i % NPOS;
    dP[(row0 + t) * NPOS + k] = t < NSQ ? dPx[t][k] * rn[row0 + t] : 0.f;
  }
  for (int t = c; t < T; t += PT) {
    float a = 0.f;
    if (t < NSQ) {
      const float r = rn[row0 + t];
      for (int k = 0; k < NPOS; k++) a += dPx[t][k] * P[(row0 + t) * NPOS + k];
      a *= r * r * r;
    }
    cvec[row0 + t] = a;
  }
}

// ============================================================================ attention


// Register-resident attention forward (flash-attention style, mma.sync m16n8k16 bf16): one warp
// per (position, head). q/k are rotated in registers straight into mma fragment layout (a lane
// holds dims d and d+16 at the same fragment slot of k-steps 0 and 1, exactly the NeoX rotation
// pairs), S and P never leave registers, only V (transposed) and the decay prefix sums use smem.
constexpr int AR_WARPS = 4, AR_VLD = 88;
constexpr int AR_WARP_SMEM = DH * AR_VLD * 2 + 2 * 80 * 4;

// sincos with explicit range reduction to [-pi, pi] then the fast intrinsic: abs error ~1e-6
// for |x| up to ~100 (phases are cumulative sums), far below the bf16 rounding of q/k
__device__ __forceinline__ void fast_sincos(float x, float* sn, float* cs) {
  const float r = x - 6.283185307179586f * rintf(x * 0.15915494309189535f);
  __sincosf(r, sn, cs);
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&v;
}
// rotated q or k of token t at dims {2c, 2c+1, 2c+8, 2c+9} (+16): returns fragments for k-step 0/1
// as (lo pair, hi pair) each.
__device__ __forceinline__ void load_rot(const bf16* __restrict__ qkv, const float* __restrict__ phi, int b, int hh,
                                         int t, int off, int c, uint32_t* ks0, uint32_t* ks1) {
  if (t >= T) { ks0[0] = ks0[1] = ks1[0] = ks1[1] = 0u; return; }
  const bf16* src = qkv + ((long)b * T + t) * 3 * D + off + hh * DH;
  float x1[4], x2[4];
  {
    const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c));
    const float2 bq = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c + 8));
    const float2 cq = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c + 16));
    const float2 dq = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c + 24));
    x1[0] = a.x; x1[1] = a.y; x1[2] = bq.x; x1[3] = bq.y;
    x2[0] = cq.x; x2[1] = cq.y; x2[2] = dq.x; x2[3] = dq.y;
  }
  if (t < NSQ) {
    const float* ph = phi + ((long)b * NSQ + t) * (H * NP) + hh * NP;
    const float2 p0 = *(const float2*)(ph + 2 * c), p1 = *(const float2*)(ph + 2 * c + 8);
    const float pv[4] = {p0.x, p0.y, p1.x, p1.y};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float sn, cs;
      fast_sincos(pv[i], &sn, &cs);
      const float r1 = x1[i] * cs - x2[i] * sn, r2 = x1[i] * sn + x2[i] * cs;
      x1[i] = r1;
      x2[i] = r2;
    }
  }
  ks0[0] = pack2(x1[0], x1[1]);
  ks0[1] = pack2(x1[2], x1[3]);
  ks1[0] = pack2(x2[0], x2[1]);
  ks1[1] = pack2(x2[2], x2[3]);
}

__global__ void __launch_bounds__(32 * AR_WARPS) attn_fwd_reg_k(const bf16* __restrict__ qkv,
                                                                const float* __restrict__ phi,
                                                                const float* __restrict__ lam, bf16* __restrict__ o,
                                                                float* __restrict__ lse, int BH) {
  extern __shared__ __align__(16) char ar_smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int pair = blockIdx.x * AR_WARPS + warp;
  if (pair >= BH) return;  // only __syncwarp below
  const int b = pair / H, hh = pair % H;
  bf16* Vt = (bf16*)(ar_smem + warp * AR_WARP_SMEM);  // [DH][AR_VLD] (dim, key)
  float* lx = (float*)(Vt + DH * AR_VLD);
  float* ly = lx + 80;
  for (int i = lane; i < 80 * DH / 2; i += 32) {
    const int t = i / (DH / 2), d = (i % (DH / 2)) * 2;
    float2 v = make_float2(0.f, 0.f);
    if (t < T) v = __bfloat1622float2(*(const __nv_bfloat162*)(qkv + ((long)b * T + t) * 3 * D + 2 * D + hh * DH + d));
    Vt[d * AR_VLD + t] = __float2bfloat16(v.x);
    Vt[(d + 1) * AR_VLD + t] = __float2bfloat16(v.y);
  }
  for (int t = lane; t < 80; t += 32) {
    lx[t] = t < NSQ ? lam[((long)b * NSQ + t) * 2 * H + hh * 2] : 0.f;
    ly[t] = t < NSQ ? lam[((long)b * NSQ + t) * 2 * H + hh * 2 + 1] : 0.f;
  }
  // K fragments for all 10 key tiles (keys 8j + g)
  uint32_t kf[10][2][2];
#pragma unroll
  for (int j = 0; j < 10; j++) load_rot(qkv, phi, b, hh, 8 * j + g, D, c, kf[j][0], kf[j][1]);
  __syncwarp();
  // V fragments: k-step s (keys 16s..), dim tile n (dims 8n + g)
  uint32_t vf[5][4][2];
#pragma unroll
  for (int st = 0; st < 5; st++)
#pragma unroll
    for (int n = 0; n < 4; n++) {
      const bf16* row = Vt + (8 * n + g) * AR_VLD + 16 * st + 2 * c;
      vf[st][n][0] = *(const uint32_t*)row;
      vf[st][n][1] = *(const uint32_t*)(row + 8);
    }
  const float scale = rsqrtf((float)DH);
  for (int rt = 0; rt < 5; rt++) {
    const int r0 = rt * 16 + g, r1 = r0 + 8;
    uint32_t qa[2][4];
    {
      uint32_t a0[2], a1[2], b0[2], b1[2];
      load_rot(qkv, phi, b, hh, r0, 0, c, a0, a1);
      load_rot(qkv, phi, b, hh, r1, 0, c, b0, b1);
      qa[0][0] = a0[0]; qa[0][1] = b0[0]; qa[0][2] = a0[1]; qa[0][3] = b0[1];
      qa[1][0] = a1[0]; qa[1][1] = b1[0]; qa[1][2] = a1[1]; qa[1][3] = b1[1];
    }
    float sacc[10][4];
#pragma unroll
    for (int j = 0; j < 10; j++) {
      sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0.f;
      mma16816(sacc[j], qa[0], kf[j][0][0], kf[j][0][1]);
      mma16816(sacc[j], qa[1], kf[j][1][0], kf[j][1][1]);
    }
    // scale, decay, mask; row max (rows r0: elements 0,1; r1: elements 2,3)
    const float lx0 = lx[r0 < 80 ? r0 : 0], ly0 = ly[r0 < 80 ? r0 : 0], lx1 = lx[r1], ly1 = ly[r1];
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 10; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = 8 * j + 2 * c + (e & 1), row = e < 2 ? r0 : r1;
        float a = sacc[j][e] * scale;
        if (key >= T) a = -INFINITY;
        else if (row < NSQ && key < NSQ)
          a -= fabsf((e < 2 ? lx0 : lx1) - lx[key]) + fabsf((e < 2 ? ly0 : ly1) - ly[key]);
        sacc[j][e] = a;
        if (e < 2) m0 = fmaxf(m0, a); else m1 = fmaxf(m1, a);
      }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 10; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float x = __expf(sacc[j][e] - (e < 2 ? m0 : m1));
        sacc[j][e] = x;
        if (e < 2) s0 += x; else s1 += x;
      }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    const float i0 = 1.f / s0, i1 = 1.f / s1;
    // O = P V: P accumulators of key tiles 2s, 2s+1 form the A fragment of k-step s
    float oacc[4][4];
#pragma unroll
    for (int n = 0; n < 4; n++) oacc[n][0] = oacc[n][1] = oacc[n][2] = oacc[n][3] = 0.f;
#pragma unroll
    for (int st = 0; st < 5; st++) {
      uint32_t pa[4];
      pa[0] = pack2(sacc[2 * st][0] * i0, sacc[2 * st][1] * i0);
      pa[1] = pack2(sacc[2 * st][2] * i1, sacc[2 * st][3] * i1);
      pa[2] = pack2(sacc[2 * st + 1][0] * i0, sacc[2 * st + 1][1] * i0);
      pa[3] = pack2(sacc[2 * st + 1][2] * i1, sacc[2 * st + 1][3] * i1);
#pragma unroll
      for (int n = 0; n < 4; n++) mma16816(oacc[n], pa, vf[st][n][0], vf[st][n][1]);
    }
#pragma unroll
    for (int n = 0; n < 4; n++) {
      if (r0 < T)
        *(__nv_bfloat162*)(o + ((long)b * T + r0) * D + hh * DH + 8 * n + 2 * c) = __floats2bfloat162_rn(oacc[n][0], oacc[n][1]);
      if (r1 < T)
        *(__nv_bfloat162*)(o + ((long)b * T + r1) * D + hh * DH + 8 * n + 2 * c) = __floats2bfloat162_rn(oacc[n][2], oacc[n][3]);
    }
    if (lse && c == 0) {
      if (r0 < T) lse[((long)b * H + hh) * T + r0] = m0 + __logf(s0);
      if (r1 < T) lse[((long)b * H + hh) * T + r1] = m1 + __logf(s1);
    }
  }
}

// LayerNorm 1 with fused residual add and the Selective RoPE input projection
// P[row, k] = h[row] . Wpos[:, k] (fp32), 40 rows per block. In the projection phase thread
// (k, part) keeps Wpos[part*32 .. +32, k] in registers; the DP parts of a column sit in one warp
// and are reduced with shuffles.
constexpr int LP_ROWS = 40, LP_COLS_W = 32 / DP, LP_THREADS = 32 * ((NPOS + LP_COLS_W - 1) / LP_COLS_W),
              LP_HLD = DP * 33;
template <class XT>
__global__ void __launch_bounds__(LP_THREADS) ln_pos_fwd_k(const XT* x, const bf16* __restrict__ y, XT* xo, int R,
                                                           const float* __restrict__ g, const float* __restrict__ bta,
                                                           float s, const float* __restrict__ wpos, bf16* hb,
                                                           float* mean_o, float* rstd_o, float* rn_o, float* P) {
  __shared__ float hs[LP_ROWS][LP_HLD];  // h[c] at (c / 32) * 33 + c % 32 (conflict-free parts)
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row0 = blockIdx.x * LP_ROWS;
  for (int rr = wid; rr < LP_ROWS; rr += LP_THREADS / 32) {
    const int row = row0 + rr;
    if (row >= R) break;
    float4 v[DK];
#pragma unroll
    for (int k = 0; k < DK; k++) {
      const int cc = k * 128 + lane * 4;
      if constexpr (std::is_same_v<XT, float>) {
        v[k] = *(const float4*)(x + (long)row * D + cc);
      } else {
        const __nv_bfloat162* xx = (const __nv_bfloat162*)(x + (long)row * D + cc);
        const float2 a = __bfloat1622float2(xx[0]), b2 = __bfloat1622float2(xx[1]);
        v[k] = make_float4(a.x, a.y, b2.x, b2.y);
      }
      if (y) {  // fp32 residual only (training path)
        const __nv_bfloat162* yy = (const __nv_bfloat162*)(y + (long)row * D + cc);
        const float2 a = __bfloat1622float2(yy[0]), b2 = __bfloat1622float2(yy[1]);
        v[k].x += a.x; v[k].y += a.y; v[k].z += b2.x; v[k].w += b2.y;
        if constexpr (std::is_same_v<XT, float>) *(float4*)(xo + (long)row * D + cc) = v[k];
      }
    }
    float sum = 0.f, sq = 0.f;
#pragma unroll
    for (int k = 0; k < DK; k++) {
      sum += v[k].x + v[k].y + v[k].z + v[k].w;
      sq += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    }
    sum = warp_sum(sum);
    sq = warp_sum(sq);
    const float mean = sum / D, var = fmaxf(sq / D - mean * mean, 0.f), rstd = rsqrtf(var + LN_EPS);
    float oo = 0.f;
#pragma unroll
    for (int k = 0; k < DK; k++) {
      const int cc = k * 128 + lane * 4;
      const float xs[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        ov[j] = ((xs[j] - mean) * rstd * g[cc + j] + bta[cc + j]) * s;
        oo += ov[j] * ov[j];
        hs[rr][((cc + j) >> 5) * 33 + ((cc + j) & 31)] = ov[j];
      }
      __nv_bfloat162* ob = (__nv_bfloat162*)(hb + (long)row * D + cc);
      ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
      ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
    }
    oo = warp_sum(oo);
    if (lane == 0) {
      if (mean_o) mean_o[row] = mean;
      if (rstd_o) rstd_o[row] = rstd;
      rn_o[row] = rsqrtf(oo + 1e-6f);
    }
  }
  // projection: warp w handles columns k = LP_COLS_W * w + lane / DP; lane = (k_local, part)
  const int part = lane % DP, k = wid * LP_COLS_W + lane / DP;
  const bool kv = k < NPOS;
  float wr[32];
#pragma unroll
  for (int i = 0; i < 32; i++) wr[i] = kv ? wpos[(part * 32 + i) * NPOS + k] : 0.f;
  __syncthreads();
  const int nrows = min(LP_ROWS, R - row0);
  for (int rr = 0; rr < nrows; rr++) {
    const float* hrow = &hs[rr][part * 33];
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) a += hrow[i] * wr[i];
#pragma unroll
    for (int o = 1; o < DP; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (part == 0 && kv) P[(long)(row0 + rr) * NPOS + k] = a;
  }
}

constexpr int ATTN_BWD_SMEM = (6 * T * (DH + 1) + 2 * T * (T + 1) + 3 * T) * 4;

// Backward of attn_fwd_reg_k (SIMT reference for attn_bwd_tc_k). Outputs dqkv (unrotated, bf16),
// dphi [B,64,H*NP], dlam [B,64,2H].
__global__ void __launch_bounds__(128) attn_bwd_k(const bf16* __restrict__ qkv, const float* __restrict__ phi,
                                                  const float* __restrict__ lam, const bf16* __restrict__ o,
                                                  const bf16* __restrict__ dout, const float* __restrict__ lse,
                                                  bf16* __restrict__ dqkv, float* __restrict__ dphi,
                                                  float* __restrict__ dlam) {
  extern __shared__ float sm[];
  const int b = blockIdx.x / H, hh = blockIdx.x % H;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  constexpr int S = DH + 1, SP = T + 1;
  float* q = sm;                 // rotated
  float* k = q + T * S;          // rotated
  float* v = k + T * S;
  float* dO = v + T * S;
  float* dq = dO + T * S;
  float* dk = dq + T * S;
  float* Pm = dk + T * S;        // [T][SP]
  float* dS = Pm + T * SP;
  float* lx = dS + T * SP;
  float* ly = lx + T;
  for (int i = tid; i < T * NP; i += 128) {
    const int t = i / NP, pp = i % NP;
    const long row = (long)b * T + t;
    const bf16* base = qkv + row * 3 * D + hh * DH;
    float q1 = __bfloat162float(base[pp]), q2 = __bfloat162float(base[NP + pp]);
    float k1 = __bfloat162float(base[D + pp]), k2 = __bfloat162float(base[D + NP + pp]);
    v[t * S + pp] = __bfloat162float(base[2 * D + pp]);
    v[t * S + NP + pp] = __bfloat162float(base[2 * D + NP + pp]);
    if (t < NSQ) {
      float sn, cs;
      sincosf(phi[((long)b * NSQ + t) * (H * NP) + hh * NP + pp], &sn, &cs);
      const float a1 = q1 * cs - q2 * sn, a2 = q1 * sn + q2 * cs;
      const float c1 = k1 * cs - k2 * sn, c2 = k1 * sn + k2 * cs;
      q1 = a1; q2 = a2; k1 = c1; k2 = c2;
    }
    // same bf16 rounding of the rotated q/k as attn_fwd_reg_k
    q1 = __bfloat162float(__float2bfloat16(q1)); q2 = __bfloat162float(__float2bfloat16(q2));
    k1 = __bfloat162float(__float2bfloat16(k1)); k2 = __bfloat162float(__float2bfloat16(k2));
    q[t * S + pp] = q1; q[t * S + NP + pp] = q2;
    k[t * S + pp] = k1; k[t * S + NP + pp] = k2;
    dO[t * S + pp] = __bfloat162float(dout[row * D + hh * DH + pp]);
    dO[t * S + NP + pp] = __bfloat162float(dout[row * D + hh * DH + NP + pp]);
  }
  for (int t = tid; t < T; t += 128) {
    lx[t] = t < NSQ ? lam[((long)b * NSQ + t) * 2 * H + hh * 2] : 0.f;
    ly[t] = t < NSQ ? lam[((long)b * NSQ + t) * 2 * H + hh * 2 + 1] : 0.f;
  }
  __syncthreads();
  const float scale = rsqrtf((float)DH);
  // phase 1: rows. P, dS, dq
  for (int i = w; i < T; i += 4) {
    const float l = lse[((long)b * H + hh) * T + i];
    // Delta_i = sum_j P_ij dP_ij computed exactly (using the bf16-rounded O would bias dS)
    float pj[3], dpj[3], delta = 0.f;
#pragma unroll
    for (int jj = 0; jj < 3; jj++) {
      const int j = lane + 32 * jj;
      pj[jj] = 0.f;
      dpj[jj] = 0.f;
      if (j < T) {
        float a = 0.f, dp = 0.f;
#pragma unroll
        for (int d = 0; d < DH; d++) {
          a += q[i * S + d] * k[j * S + d];
          dp += dO[i * S + d] * v[j * S + d];
        }
        a *= scale;
        if (i < NSQ && j < NSQ) a -= fabsf(lx[i] - lx[j]) + fabsf(ly[i] - ly[j]);
        pj[jj] = __expf(a - l);
        dpj[jj] = dp;
        delta += pj[jj] * dp;
      }
    }
    delta = warp_sum(delta);
#pragma unroll
    for (int jj = 0; jj < 3; jj++) {
      const int j = lane + 32 * jj;
      if (j < T) {
        Pm[i * SP + j] = pj[jj];
        dS[i * SP + j] = pj[jj] * (dpj[jj] - delta);
      }
    }
    __syncwarp();
    float acc = 0.f;
    for (int j = 0; j < T; j++) acc += dS[i * SP + j] * k[j * S + lane];
    dq[i * S + lane] = acc * scale;
  }
  __syncthreads();
  // phase 2: columns. dk, dv, dlam
  for (int j = w; j < T; j += 4) {
    float ak = 0.f, av = 0.f;
    for (int i = 0; i < T; i++) {
      ak += dS[i * SP + j] * q[i * S + lane];
      av += Pm[i * SP + j] * dO[i * S + lane];
    }
    dk[j * S + lane] = ak * scale;
    const long row = (long)b * T + j;
    dqkv[row * 3 * D + 2 * D + hh * DH + lane] = __float2bfloat16(av);
    if (j < NSQ) {
      // d/dlam_j of -sum_{i,j'} dec(i,j'): JAX abs' = +1 at 0
      float gx = 0.f, gy = 0.f;
      for (int i = lane; i < NSQ; i += 32) {
        const float a = dS[j * SP + i], bb = dS[i * SP + j];
        const float dxj = lx[j] - lx[i], dyj = ly[j] - ly[i];
        gx += -a * (dxj >= 0.f ? 1.f : -1.f) + bb * (-dxj >= 0.f ? 1.f : -1.f);
        gy += -a * (dyj >= 0.f ? 1.f : -1.f) + bb * (-dyj >= 0.f ? 1.f : -1.f);
      }
      gx = warp_sum(gx);
      gy = warp_sum(gy);
      if (lane == 0) {
        dlam[((long)b * NSQ + j) * 2 * H + hh * 2] = gx;
        dlam[((long)b * NSQ + j) * 2 * H + hh * 2 + 1] = gy;
      }
    }
  }
  __syncthreads();
  // un-rotate dq, dk; dphi
  for (int i = tid; i < T * NP; i += 128) {
    const int t = i / NP, pp = i % NP;
    const long row = (long)b * T + t;
    float dq1 = dq[t * S + pp], dq2 = dq[t * S + NP + pp];
    float dk1 = dk[t * S + pp], dk2 = dk[t * S + NP + pp];
    if (t < NSQ) {
      const float r1q = q[t * S + pp], r2q = q[t * S + NP + pp];
      const float r1k = k[t * S + pp], r2k = k[t * S + NP + pp];
      dphi[((long)b * NSQ + t) * (H * NP) + hh * NP + pp] = -dq1 * r2q + dq2 * r1q - dk1 * r2k + dk2 * r1k;
      float sn, cs;
      sincosf(phi[((long)b * NSQ + t) * (H * NP) + hh * NP + pp], &sn, &cs);
      const float a1 = dq1 * cs + dq2 * sn, a2 = -dq1 * sn + dq2 * cs;
      const float c1 = dk1 * cs + dk2 * sn, c2 = -dk1 * sn + dk2 * cs;
      dq1 = a1; dq2 = a2; dk1 = c1; dk2 = c2;
    }
    bf16* base = dqkv + row * 3 * D + hh * DH;
    base[pp] = __float2bfloat16(dq1);
    base[NP + pp] = __float2bfloat16(dq2);
    base[D + pp] = __float2bfloat16(dk1);
    base[D + NP + pp] = __float2bfloat16(dk2);
  }
}

// Tensor-core version of attn_bwd_k (FlashAttention-2 style, one warp per (position, head), all
// operands in registers). Row pass over 16-row tiles: S = QK^T, dP = dO V^T, Delta, dS, dQ = dS K.
// Column pass over 16-key tiles recomputes S^T and dP^T: dV = P^T dO, dK = dS^T Q. Transposed
// B operands come from movmatrix. P and dS enter the dQ/dK/dV MMAs as bf16 (fp32 accumulate);
// Delta and dlam use the fp32 values. The dphi / dlam contributions of the two passes for token t
// are owned by the same lane, so the column pass adds to what the row pass stored.
constexpr int AB_WARPS = 2;
__device__ __forceinline__ uint32_t movtrans_b16(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ float2 unpack2(uint32_t u) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}
// plain (unrotated) fragment loads, same element layout as load_rot
__device__ __forceinline__ void load_plain(const bf16* __restrict__ src_base, long ld, int t, int c, uint32_t* ks0,
                                           uint32_t* ks1) {
  if (t >= T) { ks0[0] = ks0[1] = ks1[0] = ks1[1] = 0u; return; }
  const bf16* src = src_base + (long)t * ld;
  ks0[0] = *(const uint32_t*)(src + 2 * c);
  ks0[1] = *(const uint32_t*)(src + 2 * c + 8);
  ks1[0] = *(const uint32_t*)(src + 2 * c + 16);
  ks1[1] = *(const uint32_t*)(src + 2 * c + 24);
}

__global__ void __launch_bounds__(32 * AB_WARPS) attn_bwd_tc_k(const bf16* __restrict__ qkv, const float* __restrict__ phi,
                                                               const float* __restrict__ lam,
                                                               const bf16* __restrict__ dout,
                                                               const float* __restrict__ lse, bf16* __restrict__ dqkv,
                                                               float* __restrict__ dphi, float* __restrict__ dlam,
                                                               int BH) {
  __shared__ float wsm[AB_WARPS][4][80];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int pair = blockIdx.x * AB_WARPS + warp;
  if (pair >= BH) return;  // warp-level sync only below
  const int b = pair / H, hh = pair % H;
  float* lxs = wsm[warp][0];
  float* lys = wsm[warp][1];
  float* lses = wsm[warp][2];
  float* dels = wsm[warp][3];
  for (int t = lane; t < 80; t += 32) {
    const bool sq = t < NSQ;
    lxs[t] = sq ? lam[((long)b * NSQ + t) * 2 * H + hh * 2] : 0.f;
    lys[t] = sq ? lam[((long)b * NSQ + t) * 2 * H + hh * 2 + 1] : 0.f;
    lses[t] = t < T ? lse[(long)pair * T + t] : 0.f;
  }
  __syncwarp();
  const float scale = rsqrtf((float)DH);
  const bf16* dob = dout + (long)b * T * D + hh * DH;
  const bf16* vb = qkv + (long)b * T * 3 * D + 2 * D + hh * DH;
  float* dphb = dphi + (long)b * NSQ * (H * NP) + hh * NP;
  float* dlb = dlam + (long)b * NSQ * 2 * H + hh * 2;
  bf16* dqb = dqkv + (long)b * T * 3 * D + hh * DH;

  // writes the un-rotated gradient of a 16-row tile (rows r0, r0 + 8) of q (off 0) or k (off D),
  // and its dphi contribution. acc[n][e]: dims 8n + 2c + (e & 1), row r0 (e < 2) / r1.
  // rot[kk][i]: the rotated input fragments (A layout).
  auto finish_qk = [&](float (&acc)[4][4], const uint32_t (&rot)[2][4], int r0, int off, bool add) {
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int t = r0 + 8 * hf;
      if (t >= T) continue;
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const float2 x1 = unpack2(rot[0][2 * n + hf]), x2 = unpack2(rot[1][2 * n + hf]);
        float d1[2] = {acc[n][2 * hf] * scale, acc[n][2 * hf + 1] * scale};
        float d2[2] = {acc[n + 2][2 * hf] * scale, acc[n + 2][2 * hf + 1] * scale};
        const int p = 8 * n + 2 * c;
        if (t < NSQ) {
          const float r1[2] = {x1.x, x1.y}, r2[2] = {x2.x, x2.y};
          const float2 ph = *(const float2*)(phi + ((long)b * NSQ + t) * (H * NP) + hh * NP + p);
          const float pv[2] = {ph.x, ph.y};
          float dp[2];
#pragma unroll
          for (int e = 0; e < 2; e++) {
            dp[e] = -d1[e] * r2[e] + d2[e] * r1[e];
            float sn, cs;
            fast_sincos(pv[e], &sn, &cs);
            const float a1 = d1[e] * cs + d2[e] * sn, a2 = -d1[e] * sn + d2[e] * cs;
            d1[e] = a1;
            d2[e] = a2;
          }
          float2* dst = (float2*)(dphb + (long)t * (H * NP) + p);
          if (add) {
            const float2 o = *dst;
            dp[0] += o.x;
            dp[1] += o.y;
          }
          *dst = make_float2(dp[0], dp[1]);
        }
        bf16* base = dqb + (long)t * 3 * D + off;
        *(__nv_bfloat162*)(base + p) = __floats2bfloat162_rn(d1[0], d1[1]);
        *(__nv_bfloat162*)(base + p + 16) = __floats2bfloat162_rn(d2[0], d2[1]);
      }
    }
  };

  // ------------------------------------------------------------------ row pass
  {
    uint32_t kf[10][2][2], vf[10][2][2];
#pragma unroll
    for (int j = 0; j < 10; j++) {
      load_rot(qkv, phi, b, hh, 8 * j + g, D, c, kf[j][0], kf[j][1]);
      load_plain(vb, 3 * D, 8 * j + g, c, vf[j][0], vf[j][1]);
    }
    for (int rt = 0; rt < 5; rt++) {
      const int r0 = rt * 16 + g, r1 = r0 + 8;
      uint32_t qa[2][4], da[2][4];
      {
        uint32_t a0[2], a1[2], b0[2], b1[2];
        load_rot(qkv, phi, b, hh, r0, 0, c, a0, a1);
        load_rot(qkv, phi, b, hh, r1, 0, c, b0, b1);
        qa[0][0] = a0[0]; qa[0][1] = b0[0]; qa[0][2] = a0[1]; qa[0][3] = b0[1];
        qa[1][0] = a1[0]; qa[1][1] = b1[0]; qa[1][2] = a1[1]; qa[1][3] = b1[1];
        load_plain(dob, D, r0, c, a0, a1);
        load_plain(dob, D, r1, c, b0, b1);
        da[0][0] = a0[0]; da[0][1] = b0[0]; da[0][2] = a0[1]; da[0][3] = b0[1];
        da[1][0] = a1[0]; da[1][1] = b1[0]; da[1][2] = a1[1]; da[1][3] = b1[1];
      }
      float sa[10][4], dp[10][4];
#pragma unroll
      for (int j = 0; j < 10; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) sa[j][e] = dp[j][e] = 0.f;
        mma16816(sa[j], qa[0], kf[j][0][0], kf[j][0][1]);
        mma16816(sa[j], qa[1], kf[j][1][0], kf[j][1][1]);
        mma16816(dp[j], da[0], vf[j][0][0], vf[j][0][1]);
        mma16816(dp[j], da[1], vf[j][1][0], vf[j][1][1]);
      }
      const float l0 = lses[r0], l1 = lses[r1];
      const float lx0 = lxs[r0], ly0 = lys[r0], lx1 = lxs[r1], ly1 = lys[r1];
      float del0 = 0.f, del1 = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int key = 8 * j + 2 * c + (e & 1), row = e < 2 ? r0 : r1;
          float pr = 0.f;
          if (key < T && row < T) {
            float a = sa[j][e] * scale;
            if (row < NSQ && key < NSQ)
              a -= fabsf((e < 2 ? lx0 : lx1) - lxs[key]) + fabsf((e < 2 ? ly0 : ly1) - lys[key]);
            pr = __expf(a - (e < 2 ? l0 : l1));
          }
          sa[j][e] = pr;
          if (e < 2) del0 += pr * dp[j][e]; else del1 += pr * dp[j][e];
        }
      del0 += __shfl_xor_sync(0xffffffffu, del0, 1);
      del0 += __shfl_xor_sync(0xffffffffu, del0, 2);
      del1 += __shfl_xor_sync(0xffffffffu, del1, 1);
      del1 += __shfl_xor_sync(0xffffffffu, del1, 2);
      if (c == 0) { dels[r0] = del0; dels[r1] = del1; }
      // dS (fp32, into sa) and the row term of dlam: sum_key -dS[t,key] sgn+(lam_t - lam_key)
      float gx0 = 0.f, gy0 = 0.f, gx1 = 0.f, gy1 = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int key = 8 * j + 2 * c + (e & 1);
          const float ds = sa[j][e] * (dp[j][e] - (e < 2 ? del0 : del1));
          sa[j][e] = ds;
          if (key < NSQ) {
            const float dx = (e < 2 ? lx0 : lx1) - lxs[key], dy = (e < 2 ? ly0 : ly1) - lys[key];
            const float sx = dx >= 0.f ? -ds : ds, sy = dy >= 0.f ? -ds : ds;
            if (e < 2) { gx0 += sx; gy0 += sy; } else { gx1 += sx; gy1 += sy; }
          }
        }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        gx0 += __shfl_xor_sync(0xffffffffu, gx0, o);
        gy0 += __shfl_xor_sync(0xffffffffu, gy0, o);
        gx1 += __shfl_xor_sync(0xffffffffu, gx1, o);
        gy1 += __shfl_xor_sync(0xffffffffu, gy1, o);
      }
      if (c == 0) {
        if (r0 < NSQ) *(float2*)(dlb + (long)r0 * 2 * H) = make_float2(gx0, gy0);
        if (r1 < NSQ) *(float2*)(dlb + (long)r1 * 2 * H) = make_float2(gx1, gy1);
      }
      // dQ = dS K
      float acc[4][4];
#pragma unroll
      for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
      for (int st = 0; st < 5; st++) {
        uint32_t pa[4];
        pa[0] = pack2(sa[2 * st][0], sa[2 * st][1]);
        pa[1] = pack2(sa[2 * st][2], sa[2 * st][3]);
        pa[2] = pack2(sa[2 * st + 1][0], sa[2 * st + 1][1]);
        pa[3] = pack2(sa[2 * st + 1][2], sa[2 * st + 1][3]);
#pragma unroll
        for (int n = 0; n < 4; n++)
          mma16816(acc[n], pa, movtrans_b16(kf[2 * st][n >> 1][n & 1]), movtrans_b16(kf[2 * st + 1][n >> 1][n & 1]));
      }
      finish_qk(acc, qa, r0, 0, false);
    }
  }
  __syncwarp();
  // ------------------------------------------------------------------ column pass
  {
    uint32_t qf[10][2][2], df[10][2][2];
#pragma unroll
    for (int j = 0; j < 10; j++) {
      load_rot(qkv, phi, b, hh, 8 * j + g, 0, c, qf[j][0], qf[j][1]);
      load_plain(dob, D, 8 * j + g, c, df[j][0], df[j][1]);
    }
    for (int kt = 0; kt < 5; kt++) {
      const int k0 = kt * 16 + g, k1 = k0 + 8;
      uint32_t ka[2][4], va[2][4];
      {
        uint32_t a0[2], a1[2], b0[2], b1[2];
        load_rot(qkv, phi, b, hh, k0, D, c, a0, a1);
        load_rot(qkv, phi, b, hh, k1, D, c, b0, b1);
        ka[0][0] = a0[0]; ka[0][1] = b0[0]; ka[0][2] = a0[1]; ka[0][3] = b0[1];
        ka[1][0] = a1[0]; ka[1][1] = b1[0]; ka[1][2] = a1[1]; ka[1][3] = b1[1];
        load_plain(vb, 3 * D, k0, c, a0, a1);
        load_plain(vb, 3 * D, k1, c, b0, b1);
        va[0][0] = a0[0]; va[0][1] = b0[0]; va[0][2] = a0[1]; va[0][3] = b0[1];
        va[1][0] = a1[0]; va[1][1] = b1[0]; va[1][2] = a1[1]; va[1][3] = b1[1];
      }
      float sa[10][4], dp[10][4];
#pragma unroll
      for (int j = 0; j < 10; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) sa[j][e] = dp[j][e] = 0.f;
        mma16816(sa[j], ka[0], qf[j][0][0], qf[j][0][1]);
        mma16816(sa[j], ka[1], qf[j][1][0], qf[j][1][1]);
        mma16816(dp[j], va[0], df[j][0][0], df[j][0][1]);
        mma16816(dp[j], va[1], df[j][1][0], df[j][1][1]);
      }
      const float lx0 = lxs[k0], ly0 = lys[k0], lx1 = lxs[k1], ly1 = lys[k1];
      float gx0 = 0.f, gy0 = 0.f, gx1 = 0.f, gy1 = 0.f;
      float pt[10][4];
#pragma unroll
      for (int j = 0; j < 10; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int row = 8 * j + 2 * c + (e & 1), key = e < 2 ? k0 : k1;
          float pr = 0.f;
          if (key < T && row < T) {
            float a = sa[j][e] * scale;
            if (row < NSQ && key < NSQ)
              a -= fabsf(lxs[row] - (e < 2 ? lx0 : lx1)) + fabsf(lys[row] - (e < 2 ? ly0 : ly1));
            pr = __expf(a - lses[row]);
          }
          pt[j][e] = pr;
          const float ds = pr * (dp[j][e] - dels[row]);
          sa[j][e] = ds;
          // column term of dlam: sum_row dS[row,t] sgn+(lam_row - lam_t)
          if (row < NSQ) {
            const float dx = lxs[row] - (e < 2 ? lx0 : lx1), dy = lys[row] - (e < 2 ? ly0 : ly1);
            const float sx = dx >= 0.f ? ds : -ds, sy = dy >= 0.f ? ds : -ds;
            if (e < 2) { gx0 += sx; gy0 += sy; } else { gx1 += sx; gy1 += sy; }
          }
        }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        gx0 += __shfl_xor_sync(0xffffffffu, gx0, o);
        gy0 += __shfl_xor_sync(0xffffffffu, gy0, o);
        gx1 += __shfl_xor_sync(0xffffffffu, gx1, o);
        gy1 += __shfl_xor_sync(0xffffffffu, gy1, o);
      }
      if (c == 0) {
        if (k0 < NSQ) {
          float2* d = (float2*)(dlb + (long)k0 * 2 * H);
          const float2 o = *d;
          *d = make_float2(o.x + gx0, o.y + gy0);
        }
        if (k1 < NSQ) {
          float2* d = (float2*)(dlb + (long)k1 * 2 * H);
          const float2 o = *d;
          *d = make_float2(o.x + gx1, o.y + gy1);
        }
      }
      // dV = P^T dO, dK = dS^T Q
      float av[4][4], ak[4][4];
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) av[n][e] = ak[n][e] = 0.f;
#pragma unroll
      for (int st = 0; st < 5; st++) {
        uint32_t pa[4], sb[4];
        pa[0] = pack2(pt[2 * st][0], pt[2 * st][1]);
        pa[1] = pack2(pt[2 * st][2], pt[2 * st][3]);
        pa[2] = pack2(pt[2 * st + 1][0], pt[2 * st + 1][1]);
        pa[3] = pack2(pt[2 * st + 1][2], pt[2 * st + 1][3]);
        sb[0] = pack2(sa[2 * st][0], sa[2 * st][1]);
        sb[1] = pack2(sa[2 * st][2], sa[2 * st][3]);
        sb[2] = pack2(sa[2 * st + 1][0], sa[2 * st + 1][1]);
        sb[3] = pack2(sa[2 * st + 1][2], sa[2 * st + 1][3]);
#pragma unroll
        for (int n = 0; n < 4; n++) {
          mma16816(av[n], pa, movtrans_b16(df[2 * st][n >> 1][n & 1]), movtrans_b16(df[2 * st + 1][n >> 1][n & 1]));
          mma16816(ak[n], sb, movtrans_b16(qf[2 * st][n >> 1][n & 1]), movtrans_b16(qf[2 * st + 1][n >> 1][n & 1]));
        }
      }
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int t = k0 + 8 * hf;
        if (t >= T) continue;
        bf16* base = dqb + (long)t * 3 * D + 2 * D;
#pragma unroll
        for (int n = 0; n < 4; n++)
          *(__nv_bfloat162*)(base + 8 * n + 2 * c) = __floats2bfloat162_rn(av[n][2 * hf], av[n][2 * hf + 1]);
      }
      finish_qk(ak, ka, k0, D, true);
    }
  }
}

// ============================================================================ loss

// Per sample: policy cross-entropy over legal moves against a sparse target (top-K indices and
// weights, normalised), W/D/L cross-entropy. Writes dlogits (already / B) and accumulates stats:
// stats[0] += pol_loss, [1] += target entropy, [2] += val_loss.
constexpr int POL_K = 64;
__global__ void loss_k(const float* __restrict__ pol, const float* __restrict__ wdl, const uint32_t* __restrict__ legal,
                       const int16_t* __restrict__ pidx, const __half* __restrict__ pval, const int8_t* __restrict__ zl,
                       int B, float* dpol, float* dwdl, float* stats) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const float* lg = pol + (long)b * NA;
  const uint32_t* lm = legal + (long)b * (NA / 32 + 1);
  __shared__ float red[32];
  __shared__ float sh_m, sh_s;
  float m = -INFINITY;
  for (int a = tid; a < NA; a += blockDim.x)
    if (lm[a >> 5] >> (a & 31) & 1) m = fmaxf(m, lg[a]);
  m = warp_max(m);
  if ((tid & 31) == 0) red[tid >> 5] = m;
  __syncthreads();
  if (tid < 32) {
    float x = tid < (int)(blockDim.x >> 5) ? red[tid] : -INFINITY;
    x = warp_max(x);
    if (tid == 0) sh_m = x;
  }
  __syncthreads();
  m = sh_m;
  float s = 0.f;
  for (int a = tid; a < NA; a += blockDim.x)
    if (lm[a >> 5] >> (a & 31) & 1) s += __expf(lg[a] - m);
  s = warp_sum(s);
  __syncthreads();
  if ((tid & 31) == 0) red[tid >> 5] = s;
  __syncthreads();
  if (tid < 32) {
    float x = tid < (int)(blockDim.x >> 5) ? red[tid] : 0.f;
    x = warp_sum(x);
    if (tid == 0) sh_s = x;
  }
  __syncthreads();
  const float lse = m + __logf(sh_s);
  const float invB = 1.f / B;
  for (int a = tid; a < NA; a += blockDim.x)
    dpol[(long)b * NA + a] = (lm[a >> 5] >> (a & 31) & 1) ? __expf(lg[a] - lse) * invB : 0.f;
  __syncthreads();
  if (tid < 32) {
    float tsum = 0.f;
    for (int kk = tid; kk < POL_K; kk += 32) tsum += __half2float(pval[(long)b * POL_K + kk]);
    tsum = fmaxf(warp_sum(tsum), 1e-9f);
    float pl = 0.f, ent = 0.f;
    for (int kk = tid; kk < POL_K; kk += 32) {
      const float t = __half2float(pval[(long)b * POL_K + kk]) / tsum;
      const int a = pidx[(long)b * POL_K + kk];
      if (t > 0.f) {
        pl -= t * (lg[a] - lse);
        ent -= t * __logf(fmaxf(t, 1e-12f));
        dpol[(long)b * NA + a] -= t * invB;
      }
    }
    pl = warp_sum(pl);
    ent = warp_sum(ent);
    if (tid == 0) {
      const float* wl = wdl + b * 3;
      const float mm = fmaxf(wl[0], fmaxf(wl[1], wl[2]));
      const float e0 = __expf(wl[0] - mm), e1 = __expf(wl[1] - mm), e2 = __expf(wl[2] - mm), es = e0 + e1 + e2;
      const int z = zl[b];
      const float pz = (z == 0 ? e0 : z == 1 ? e1 : e2) / es;
      dwdl[b * 3 + 0] = (e0 / es - (z == 0)) * invB;
      dwdl[b * 3 + 1] = (e1 / es - (z == 1)) * invB;
      dwdl[b * 3 + 2] = (e2 / es - (z == 2)) * invB;
      atomicAdd(stats + 0, pl * invB);
      atomicAdd(stats + 1, ent * invB);
      atomicAdd(stats + 2, -__logf(fmaxf(pz, 1e-30f)) * invB);
    }
  }
}

// ============================================================================ optimizer

__global__ void sumsq_k(const float* g, long n, float* out) {
  float a = 0.f;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) a += g[i] * g[i];
  a = warp_sum(a);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, a);
}

// optax: clip_by_global_norm -> adamw(b1, b2, eps=1e-8, weight_decay masked) with lr schedule
__global__ void adamw_k(float* p, const float* g, float* m, float* v, const uint8_t* decay, long n,
                        const float* sumsq, float clip, float lr, float b1, float b2, float wd, float bc1, float bc2) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float norm = sqrtf(*sumsq);
  const float cs = norm < clip ? 1.f : clip / norm;
  const float gi = g[i] * cs;
  const float mi = b1 * m[i] + (1.f - b1) * gi, vi = b2 * v[i] + (1.f - b2) * gi * gi;
  m[i] = mi;
  v[i] = vi;
  float u = (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
  if (decay[i]) u += wd * p[i];
  p[i] -= lr * u;
}

// ============================================================================ model object

struct Model {
  Layout lay;
  float* P = nullptr;   // fp32 master params
  float* G = nullptr;   // grads
  float* M = nullptr;   // Adam m
  float* V = nullptr;   // Adam v
  uint8_t* decay = nullptr;
  Derived dv{};
  bf16* dvbuf = nullptr;
  float* wposbuf = nullptr;
  float* wposgrad = nullptr;  // [D, NPOS] scratch
  float* embgrad = nullptr;   // [NFP, D] scratch
  float* scratch = nullptr;   // device scalars
  Gemm gemm;
  cudaStream_t st = 0;
  long step = 0;

  const float* p(int i) const { return P + lay.t[i].off; }
  float* g(int i) { return G + lay.t[i].off; }

  void init(cudaStream_t s, bool with_optimizer) {
    st = s;
    gemm.init();
    P = dalloc<float>(lay.total);
    CK(cudaMemset(P, 0, lay.total * 4));
    if (with_optimizer) {
      G = dalloc<float>(lay.total);
      M = dalloc<float>(lay.total);
      V = dalloc<float>(lay.total);
      CK(cudaMemset(M, 0, lay.total * 4));
      CK(cudaMemset(V, 0, lay.total * 4));
      std::vector<uint8_t> dm(lay.total, 0);
      for (auto& t : lay.t)
        if (t.decay) std::fill(dm.begin() + t.off, dm.begin() + t.off + t.n, 1);
      decay = dalloc<uint8_t>(lay.total);
      CK(cudaMemcpy(decay, dm.data(), lay.total, cudaMemcpyHostToDevice));
    }
    const size_t nb = (size_t)NFP * D + D + L * ((size_t)D * 3 * D + D * D + D * DM + DM * D + 3 * D + D + DM + D) +
                      (size_t)L * (D * D + DM * D);
    dvbuf = dalloc<bf16>(nb);
    wposbuf = dalloc<float>((size_t)L * D * NPOS);
    wposgrad = dalloc<float>((size_t)D * NPOS);
    embgrad = dalloc<float>((size_t)NFP * D);
    CK(cudaFuncSetAttribute(attn_bwd_k, cudaFuncAttributeMaxDynamicSharedMemorySize, ATTN_BWD_SMEM));
    CK(cudaFuncSetAttribute(pos_bwd_k, cudaFuncAttributeMaxDynamicSharedMemorySize, POS_BWD_SMEM));
    CK(cudaFuncSetAttribute(attn_fwd_reg_k, cudaFuncAttributeMaxDynamicSharedMemorySize, AR_WARPS * AR_WARP_SMEM));
    scratch = dalloc<float>(64);
    bf16* q = dvbuf;
    dv.embed = q; q += NFP * D;
    dv.embed_b = q; q += D;
    for (int l = 0; l < L; l++) {
      dv.qkv_b[l] = q; q += 3 * D;
      dv.out_b[l] = q; q += D;
      dv.up_b[l] = q; q += DM;
      dv.down_b[l] = q; q += D;
      dv.qkv[l] = q; q += D * 3 * D;
      dv.out[l] = q; q += D * D;
      dv.up[l] = q; q += D * DM;
      dv.down[l] = q; q += DM * D;
      dv.outT[l] = q; q += D * D;
      dv.downT[l] = q; q += DM * D;
      dv.wpos[l] = wposbuf + (size_t)l * D * NPOS;
    }
  }

  void refresh() {  // rebuild bf16 / concatenated weights from the fp32 masters
    auto cast = [&](int ti, bf16* dst, long n) {
      cast_bf16_k<<<cdiv(n, 256), 256, 0, st>>>(p(ti), dst, n, (long)lay.t[ti].n);
    };
    cast(lay.embed_k, dv.embed, (long)NFP * D);
    cast(lay.embed_b, dv.embed_b, D);
    for (int l = 0; l < L; l++) {
      const LayerIdx& x = lay.ly[l];
      cast(x.qkv_b, dv.qkv_b[l], 3 * D);
      cast(x.out_b, dv.out_b[l], D);
      cast(x.up_b, dv.up_b[l], DM);
      cast(x.down_b, dv.down_b[l], D);
      cast(x.qkv_k, dv.qkv[l], (long)D * 3 * D);
      cast(x.out_k, dv.out[l], (long)D * D);
      cast(x.up_k, dv.up[l], (long)D * DM);
      cast(x.down_k, dv.down[l], (long)DM * D);
      transpose_bf16_k<<<cdiv(D * D, 256), 256, 0, st>>>(p(x.out_k), dv.outT[l], D, D);
      transpose_bf16_k<<<cdiv(DM * D, 256), 256, 0, st>>>(p(x.down_k), dv.downT[l], DM, D);
      build_wpos_k<<<cdiv(D * NPOS, 256), 256, 0, st>>>(p(x.od_k), p(x.pg_k), p(x.dg_k), dv.wpos[l]);
    }
    CK(cudaGetLastError());
  }

  PosParams pos_params(int l) const {
    const LayerIdx& x = lay.ly[l];
    return PosParams{p(x.ou_k), p(x.ou_b), p(x.conv_k), p(x.pg_b), p(x.lt), p(x.dg_b)};
  }
  PosGrads pos_grads(int l) {
    const LayerIdx& x = lay.ly[l];
    return PosGrads{g(x.ou_k), g(x.ou_b), g(x.conv_k), g(x.pg_b), g(x.lt), g(x.dg_b)};
  }

  // deterministic init close to flax's (lecun_normal kernels, zeros biases, special N(0, .02),
  // zero heads, omega_up bias 1, decay bias 3, conv identity, log_temp linspace)
  long loaded_samples = 0;
  int embed_k_idx() const { return lay.embed_k; }
  void init_params(uint64_t seed);
  bool load(const char* path, bool optimizer_state);
  void save(const char* path, long samples) const;
};

// ============================================================================ workspace / passes

struct Work {
  int Bmax = 0;
  bool train = false;
  // inputs / outputs
  bf16* obs;     // [R, NFP]
  float* pol;    // [B, NA]
  float* wdl;    // [B, 3]
  // per layer (train: L copies; inference: 1)
  float* xs;     // residual snapshots: train [(2L+1), R, D]; inference [1, R, D]
  float *mean1, *rstd1, *mean2, *rstd2, *rn;  // [L or 1, R]
  bf16 *h1, *h2;                              // [L or 1, R, D]
  float* Pp;                                  // [L or 1, R, NPOS]
  float *phi, *lam;                           // [L or 1, B*64, 128 / 16]
  bf16* qkv;                                  // [L or 1, R, 3D]
  bf16* o;                                    // [L or 1, R, D]
  float* lse;                                 // [L, B, H, T] (train)
  bf16* u;                                    // [L or 1, R, DM]
  float* hf;                                  // [R, D] scratch
  bf16* a;                                    // [R, DM] scratch (gelu output)
  bf16* yb;                                   // [R, D] scratch (sub-block outputs before the residual add)
  // fused inference path (fused.cuh): bf16 residual, compact VAL/POL rows of the last layer
  bf16 *xb, *og, *xg, *hg, *ag;
  float* xfs;
  // backward scratch (train)
  float *dx, *dh, *dP, *cvec, *dphi, *dlam, *dpol, *dwdl;
  bf16 *dxb, *da, *dob, *dqkv;
  // loss inputs (train)
  uint32_t* legal;
  int16_t* pidx;
  __half* pval;
  int8_t* z;

  // train: activations for backward (forward + backward). Inference: the fused path (fused.cuh)
  // only; ref adds the buffers of the unfused fp32-residual inference path (forward(), for checks).
  static size_t bytes(int B, bool train, bool ref = false) {
    Work w;
    return w.carve(nullptr, B, train, ref);
  }
  // lay out all buffers in one arena; returns total bytes
  size_t carve(char* base, int B, bool tr, bool ref = false) {
    Bmax = B;
    train = tr;
    const size_t R = (size_t)B * T, Ls = tr ? L : 1;
    const size_t U = tr || ref;  // 0: buffer not used by the fused inference path
    size_t off = 0;
    auto take = [&](auto*& ptr, size_t n) {
      using P = std::remove_reference_t<decltype(*ptr)>;
      off = (off + 255) / 256 * 256;
      ptr = base ? (P*)(base + off) : nullptr;
      off += n * sizeof(P);
    };
    take(obs, R * NFP);
    take(pol, (size_t)B * NA);
    take(wdl, (size_t)B * 3);
    take(xs, U * (tr ? 2 * L + 1 : 1) * R * D);
    take(mean1, U * Ls * R); take(rstd1, U * Ls * R); take(mean2, U * Ls * R); take(rstd2, U * Ls * R);
    take(rn, Ls * R);
    take(h1, Ls * R * D); take(h2, Ls * R * D);
    take(Pp, Ls * R * NPOS);
    take(phi, U * Ls * B * NSQ * H * NP); take(lam, U * Ls * B * NSQ * 2 * H);
    take(qkv, Ls * R * 3 * D);
    take(o, Ls * R * D);
    take(lse, tr ? (size_t)L * B * H * T : 0);
    take(u, U * Ls * R * DM);
    take(hf, U * R * D);
    take(a, R * DM);
    take(yb, R * D);
    take(xb, tr ? 0 : R * D);
    take(og, (size_t)2 * B * D); take(xg, (size_t)2 * B * D); take(hg, (size_t)2 * B * D);
    take(ag, (size_t)2 * B * DM); take(xfs, (size_t)2 * B * D);
    if (tr) {
      take(dx, R * D); take(dh, R * D); take(dP, R * NPOS); take(cvec, R);
      take(dphi, (size_t)B * NSQ * H * NP); take(dlam, (size_t)B * NSQ * 2 * H);
      take(dpol, (size_t)B * NA); take(dwdl, (size_t)B * 3);
      take(dxb, R * D); take(da, R * DM); take(dob, R * D); take(dqkv, R * 3 * D);
      take(legal, (size_t)B * (NA / 32 + 1));
      take(pidx, (size_t)B * POL_K);
      take(pval, (size_t)B * POL_K);
      take(z, (size_t)B);
    }
    return off + 256;
  }
};

// Forward pass on w.obs (B positions). In training mode, saves activations for backward.
// Residual adds are fused into the following LayerNorm: x_mid = x_in + attn(...) inside LN2, and
// x_in(l+1) = x_mid(l) + mlp(...) inside LN1 of the next layer.
inline void forward(Model& m, Work& w, int B) {
  cudaStream_t s = m.st;
  Gemm& g = m.gemm;
  const int R = B * T;
  const bool tr = w.train;
  const Layout& lay = m.lay;
  // embedding (bf16 out, fused bias), then fp32 residual stream with the special tokens
  linear_fwd(g, s, R, NFP, D, w.obs, CUDA_R_16BF, NFP, m.dv.embed, CUDA_R_16BF, w.yb, CUDA_R_16BF, D, m.dv.embed_b);
  embed_init_k<<<cdiv((long)R * D, 256), 256, 0, s>>>(w.yb, m.p(lay.special), w.xs, B);
  const int ln_blocks = cdiv(R, 8);
  for (int l = 0; l < L; l++) {
    const LayerIdx& ix = lay.ly[l];
    const int li = tr ? l : 0;
    const float sc = 1.f / sqrtf((float)(l + 1));
    float* xprev = tr ? (l ? w.xs + (size_t)(2 * l - 1) * R * D : nullptr) : w.xs;
    float* xin = tr ? w.xs + (size_t)(2 * l) * R * D : w.xs;
    float* xmid = tr ? w.xs + (size_t)(2 * l + 1) * R * D : w.xs;
    bf16* h1 = w.h1 + (size_t)li * R * D;
    bf16* h2 = w.h2 + (size_t)li * R * D;
    float* rn = w.rn + (size_t)li * R;
    float* Pp = w.Pp + (size_t)li * R * NPOS;
    float* phi = w.phi + (size_t)li * B * NSQ * H * NP;
    float* lam = w.lam + (size_t)li * B * NSQ * 2 * H;
    bf16* qkv = w.qkv + (size_t)li * R * 3 * D;
    bf16* o = w.o + (size_t)li * R * D;
    bf16* u = w.u + (size_t)li * R * DM;
    // --- attention sub-block (LN1 also adds the previous MLP output)
    ln_pos_fwd_k<<<cdiv(R, LP_ROWS), LP_THREADS, 0, s>>>(l ? xprev : xin, l ? w.yb : nullptr, xin, R, m.p(ix.ln1_s), m.p(ix.ln1_b), sc,
                                           m.dv.wpos[l], h1, tr ? w.mean1 + (size_t)l * R : nullptr,
                                           tr ? w.rstd1 + (size_t)l * R : nullptr, rn, Pp);
    pos_fwd_k<<<B, PT, 0, s>>>(Pp, rn, m.pos_params(l), phi, lam);
    linear_fwd(g, s, R, D, 3 * D, h1, CUDA_R_16BF, D, m.dv.qkv[l], CUDA_R_16BF, qkv, CUDA_R_16BF, 3 * D, m.dv.qkv_b[l]);
    attn_fwd_reg_k<<<cdiv(B * H, AR_WARPS), 32 * AR_WARPS, AR_WARPS * AR_WARP_SMEM, s>>>(
        qkv, phi, lam, o, tr ? w.lse + (size_t)l * B * H * T : nullptr, B * H);
    linear_fwd(g, s, R, D, D, o, CUDA_R_16BF, D, m.dv.out[l], CUDA_R_16BF, w.yb, CUDA_R_16BF, D, m.dv.out_b[l]);
    // --- MLP sub-block (LN2 adds the attention output)
    ln_fwd_k<<<ln_blocks, 256, 0, s>>>(xin, w.yb, xmid, R, m.p(ix.ln2_s), m.p(ix.ln2_b), sc, h2, nullptr,
                                       tr ? w.mean2 + (size_t)l * R : nullptr, tr ? w.rstd2 + (size_t)l * R : nullptr,
                                       nullptr);
    if (tr)
      linear_fwd(g, s, R, D, DM, h2, CUDA_R_16BF, D, m.dv.up[l], CUDA_R_16BF, w.a, CUDA_R_16BF, DM, m.dv.up_b[l], 0.f,
                 Epi::GELU_AUX_BIAS, u);
    else
      linear_fwd(g, s, R, D, DM, h2, CUDA_R_16BF, D, m.dv.up[l], CUDA_R_16BF, w.a, CUDA_R_16BF, DM, m.dv.up_b[l], 0.f,
                 Epi::GELU_BIAS);
    linear_fwd(g, s, R, DM, D, w.a, CUDA_R_16BF, DM, m.dv.down[l], CUDA_R_16BF, w.yb, CUDA_R_16BF, D, m.dv.down_b[l]);
  }
  // last residual add (only the VAL/POL rows feed the heads)
  float* xlast = tr ? w.xs + (size_t)(2 * L - 1) * R * D : w.xs;
  float* xf = tr ? w.xs + (size_t)(2 * L) * R * D : w.xs;
  final_add_k<<<cdiv(B * 2 * D, 256), 256, 0, s>>>(xlast, w.yb, xf, B);
  // heads (fp32): VAL token row 64, POL token row 65 of each position (row stride T*D)
  linear_fwd(g, s, B, D, 3, xf + (size_t)64 * D, CUDA_R_32F, T * D, m.p(lay.val_k), CUDA_R_32F, w.wdl, CUDA_R_32F, 3,
             m.p(lay.val_b));
  linear_fwd(g, s, B, D, NA, xf + (size_t)65 * D, CUDA_R_32F, T * D, m.p(lay.pol_k), CUDA_R_32F, w.pol, CUDA_R_32F, NA,
             m.p(lay.pol_b));
  CK(cudaGetLastError());
}

inline void colsum(cudaStream_t s, const float* y, int R, int N, int ld, bool skip, float* out) {
  dim3 grid(cdiv(N, 128), std::min(256, cdiv(R, 64)));
  colsum_k<float><<<grid, 128, 0, s>>>(y, R, N, ld, skip, out);
}
inline void colsum(cudaStream_t s, const bf16* y, int R, int N, int ld, bool skip, float* out) {
  dim3 grid(cdiv(N, 128), std::min(256, cdiv(R, 64)));
  colsum_k<bf16><<<grid, 128, 0, s>>>(y, R, N, ld, skip, out);
}

// Backward pass (after forward in training mode and loss_k writing w.dpol / w.dwdl). Writes m.G.
inline void backward(Model& m, Work& w, int B) {
  cudaStream_t s = m.st;
  Gemm& g = m.gemm;
  const int R = B * T;
  const Layout& lay = m.lay;
  CK(cudaMemsetAsync(m.G, 0, lay.total * 4, s));
  CK(cudaMemsetAsync(w.dx, 0, (size_t)R * D * 4, s));
  float* xf = w.xs + (size_t)(2 * L) * R * D;
  // heads
  linear_dw(g, s, B, D, 3, xf + (size_t)64 * D, CUDA_R_32F, T * D, w.dwdl, CUDA_R_32F, 3, m.g(lay.val_k));
  linear_dw(g, s, B, D, NA, xf + (size_t)65 * D, CUDA_R_32F, T * D, w.dpol, CUDA_R_32F, NA, m.g(lay.pol_k));
  colsum(s, w.dwdl, B, 3, 3, false, m.g(lay.val_b));
  colsum(s, w.dpol, B, NA, NA, false, m.g(lay.pol_b));
  linear_dx(g, s, B, D, 3, w.dwdl, CUDA_R_32F, 3, m.p(lay.val_k), CUDA_R_32F, w.dx + (size_t)64 * D, CUDA_R_32F, T * D);
  linear_dx(g, s, B, D, NA, w.dpol, CUDA_R_32F, NA, m.p(lay.pol_k), CUDA_R_32F, w.dx + (size_t)65 * D, CUDA_R_32F, T * D);
  const long RD = (long)R * D;
  const int ln_blocks = std::min(cdiv(R, 8), 2048);
  for (int l = L - 1; l >= 0; l--) {
    const LayerIdx& ix = lay.ly[l];
    const float sc = 1.f / sqrtf((float)(l + 1));
    float* xin = w.xs + (size_t)(2 * l) * R * D;
    float* xmid = w.xs + (size_t)(2 * l + 1) * R * D;
    bf16* h1 = w.h1 + (size_t)l * R * D;
    bf16* h2 = w.h2 + (size_t)l * R * D;
    float* rn = w.rn + (size_t)l * R;
    float* Pp = w.Pp + (size_t)l * R * NPOS;
    float* phi = w.phi + (size_t)l * B * NSQ * H * NP;
    float* lam = w.lam + (size_t)l * B * NSQ * 2 * H;
    bf16* qkv = w.qkv + (size_t)l * R * 3 * D;
    bf16* o = w.o + (size_t)l * R * D;
    bf16* u = w.u + (size_t)l * R * DM;
    // --- MLP
    to_bf16_k<<<cdiv(RD / 4, 256), 256, 0, s>>>(w.dx, w.dxb, RD);
    colsum(s, w.dx, R, D, D, false, m.g(ix.down_b));
    gelu_k<<<cdiv((long)R * DM, 256), 256, 0, s>>>(u, w.a, (long)R * DM);
    linear_dw(g, s, R, DM, D, w.a, CUDA_R_16BF, DM, w.dxb, CUDA_R_16BF, D, m.g(ix.down_k));
    linear_dx(g, s, R, DM, D, w.dxb, CUDA_R_16BF, D, m.dv.down[l], CUDA_R_16BF, w.da, CUDA_R_16BF, DM);
    gelu_bwd_k<<<cdiv((long)R * DM, 256), 256, 0, s>>>(u, w.da, (long)R * DM);
    colsum(s, w.da, R, DM, DM, false, m.g(ix.up_b));
    linear_dw(g, s, R, D, DM, h2, CUDA_R_16BF, D, w.da, CUDA_R_16BF, DM, m.g(ix.up_k));
    linear_dx(g, s, R, D, DM, w.da, CUDA_R_16BF, DM, m.dv.up[l], CUDA_R_16BF, w.dh, CUDA_R_32F, D);
    ln_bwd_k<<<ln_blocks, 256, 0, s>>>(w.dh, xmid, w.mean2 + (size_t)l * R, w.rstd2 + (size_t)l * R, m.p(ix.ln2_s),
                                       m.p(ix.ln2_b), sc, nullptr, R, w.dx, m.g(ix.ln2_s), m.g(ix.ln2_b));
    // --- attention
    to_bf16_k<<<cdiv(RD / 4, 256), 256, 0, s>>>(w.dx, w.dxb, RD);
    colsum(s, w.dx, R, D, D, false, m.g(ix.out_b));
    linear_dw(g, s, R, D, D, o, CUDA_R_16BF, D, w.dxb, CUDA_R_16BF, D, m.g(ix.out_k));
    linear_dx(g, s, R, D, D, w.dxb, CUDA_R_16BF, D, m.dv.out[l], CUDA_R_16BF, w.dob, CUDA_R_16BF, D);
    static const bool simt = getenv("PMCTS_ATTN_BWD_SIMT") != nullptr;  // reference kernel, for checks
    if (simt)
      attn_bwd_k<<<B * H, 128, ATTN_BWD_SMEM, s>>>(qkv, phi, lam, o, w.dob, w.lse + (size_t)l * B * H * T, w.dqkv,
                                                   w.dphi, w.dlam);
    else
      attn_bwd_tc_k<<<cdiv(B * H, AB_WARPS), 32 * AB_WARPS, 0, s>>>(qkv, phi, lam, w.dob, w.lse + (size_t)l * B * H * T,
                                                                    w.dqkv, w.dphi, w.dlam, B * H);
    colsum(s, w.dqkv, R, 3 * D, 3 * D, false, m.g(ix.qkv_b));
    linear_dw(g, s, R, D, 3 * D, h1, CUDA_R_16BF, D, w.dqkv, CUDA_R_16BF, 3 * D, m.g(ix.qkv_k));
    linear_dx(g, s, R, D, 3 * D, w.dqkv, CUDA_R_16BF, 3 * D, m.dv.qkv[l], CUDA_R_16BF, w.dh, CUDA_R_32F, D);
    pos_bwd_k<<<B, PT, POS_BWD_SMEM, s>>>(Pp, rn, m.pos_params(l), w.dphi, w.dlam, w.dP, w.cvec, m.pos_grads(l));
    ln_fwd_k<<<cdiv(R, 8), 256, 0, s>>>(xin, nullptr, nullptr, R, m.p(ix.ln1_s), m.p(ix.ln1_b), sc, nullptr, w.hf, nullptr,
                                        nullptr, nullptr);
    linear_dw(g, s, R, D, NPOS, w.hf, CUDA_R_32F, D, w.dP, CUDA_R_32F, NPOS, m.wposgrad);
    split_wpos_grad_k<<<cdiv(D * NPOS, 256), 256, 0, s>>>(m.wposgrad, m.g(ix.od_k), m.g(ix.pg_k), m.g(ix.dg_k));
    linear_dx(g, s, R, D, NPOS, w.dP, CUDA_R_32F, NPOS, m.dv.wpos[l], CUDA_R_32F, w.dh, CUDA_R_32F, D, 1.f);
    ln_bwd_k<<<ln_blocks, 256, 0, s>>>(w.dh, xin, w.mean1 + (size_t)l * R, w.rstd1 + (size_t)l * R, m.p(ix.ln1_s),
                                       m.p(ix.ln1_b), sc, w.cvec, R, w.dx, m.g(ix.ln1_s), m.g(ix.ln1_b));
  }
  // embedding + special tokens
  to_bf16_k<<<cdiv(RD / 4, 256), 256, 0, s>>>(w.dx, w.dxb, RD);
  linear_dw(g, s, R, NFP, D, w.obs, CUDA_R_16BF, NFP, w.dxb, CUDA_R_16BF, D, m.embgrad);
  CK(cudaMemcpyAsync(m.g(lay.embed_k), m.embgrad, (size_t)NF * D * 4, cudaMemcpyDeviceToDevice, s));
  colsum(s, w.dx, R, D, D, true, m.g(lay.embed_b));
  colsum(s, w.dx + (size_t)NSQ * D, B, 2 * D, T * D, false, m.g(lay.special));
  CK(cudaGetLastError());
}

// ============================================================================ init / checkpoints

inline void Model::init_params(uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<float> h(lay.total, 0.f);
  auto normal = [&](int ti, float stdv) {
    std::normal_distribution<float> nd(0.f, stdv);
    for (size_t i = 0; i < lay.t[ti].n; i++) h[lay.t[ti].off + i] = nd(rng);
  };
  auto fill = [&](int ti, float v) {
    for (size_t i = 0; i < lay.t[ti].n; i++) h[lay.t[ti].off + i] = v;
  };
  auto lecun = [&](int ti) { normal(ti, 1.f / sqrtf((float)lay.t[ti].shape[0])); };
  lecun(embed_k_idx());
  normal(lay.special, 0.02f);
  for (int l = 0; l < L; l++) {
    const LayerIdx& x = lay.ly[l];
    fill(x.ln1_s, 1.f);
    fill(x.ln2_s, 1.f);
    lecun(x.od_k);
    lecun(x.ou_k);
    fill(x.ou_b, 1.f);
    for (int c = 0; c < H * NP; c++) h[lay.t[x.conv_k].off + 4 * H * NP + c] = 1.f;  // centre tap
    lecun(x.pg_k);
    for (int hh = 0; hh < H; hh++)
      for (int p = 0; p < NP; p++) {
        const int i = p % PA;
        h[lay.t[x.lt].off + hh * NP + p] = logf(0.25f) + (logf(8.f) - logf(0.25f)) * i / (PA - 1);
      }
    normal(x.dg_k, 0.02f);
    fill(x.dg_b, 3.f);
    lecun(x.qkv_k);
    lecun(x.out_k);
    lecun(x.up_k);
    lecun(x.down_k);
  }
  CK(cudaMemcpy(P, h.data(), lay.total * 4, cudaMemcpyHostToDevice));
  refresh();
}

struct CkptHeader {  // 64 bytes; tools/export_jax.py writes the same header
  char magic[8];
  uint64_t n_floats;
  int64_t step;
  int64_t samples;
  uint64_t has_opt;
  uint64_t reserved[3];
};
static_assert(sizeof(CkptHeader) == 64, "checkpoint header");

inline void Model::save(const char* path, long samples) const {
  const std::string tmp = std::string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", path); return; }
  CkptHeader hd{};
  memcpy(hd.magic, "PMCTSW1", 8);
  hd.n_floats = lay.total;
  hd.step = step;
  hd.samples = samples;
  hd.has_opt = M != nullptr;
  fwrite(&hd, sizeof(hd), 1, f);
  std::vector<float> h(lay.total);
  const float* srcs[3] = {P, M, V};
  for (const float* src : srcs) {
    if (!src) break;
    CK(cudaMemcpy(h.data(), src, lay.total * 4, cudaMemcpyDeviceToHost));
    fwrite(h.data(), 4, lay.total, f);
  }
  fclose(f);
  rename(tmp.c_str(), path);
}

inline bool Model::load(const char* path, bool optimizer_state) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  CkptHeader hd{};
  if (fread(&hd, sizeof(hd), 1, f) != 1 || memcmp(hd.magic, "PMCTSW1", 8) != 0 || hd.n_floats != lay.total) {
    fprintf(stderr, "%s: not a compatible checkpoint\n", path);
    fclose(f);
    return false;
  }
  std::vector<float> h(lay.total);
  float* dst[3] = {P, optimizer_state ? M : nullptr, optimizer_state ? V : nullptr};
  for (int i = 0; i < 3; i++) {
    if (i > 0 && !hd.has_opt) break;
    if (fread(h.data(), 4, lay.total, f) != lay.total) { fclose(f); return false; }
    if (dst[i]) CK(cudaMemcpy(dst[i], h.data(), lay.total * 4, cudaMemcpyHostToDevice));
  }
  if (optimizer_state) step = hd.step;
  loaded_samples = hd.samples;
  fclose(f);
  refresh();
  return true;
}

// one AdamW step on m.G (call after backward)
inline void adamw_step(Model& m, float lr_peak, int warmup, float wd, float clip, float b1 = 0.9f, float b2 = 0.95f) {
  cudaStream_t s = m.st;
  CK(cudaMemsetAsync(m.scratch, 0, 4, s));
  sumsq_k<<<1024, 256, 0, s>>>(m.G, (long)m.lay.total, m.scratch);
  const float lr = lr_peak * (warmup > 0 ? std::min(1.f, (float)m.step / warmup) : 1.f);  // optax: count before increment
  m.step++;
  const float bc1 = 1.f - powf(b1, (float)m.step), bc2 = 1.f - powf(b2, (float)m.step);
  adamw_k<<<cdiv((long)m.lay.total, 256), 256, 0, s>>>(m.P, m.G, m.M, m.V, m.decay, (long)m.lay.total, m.scratch, clip,
                                                       lr, b1, b2, wd, bc1, bc2);
  m.refresh();
}

}  // namespace model
