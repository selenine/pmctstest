// Inference-only fast path of the transformer (self-play and engine): bf16 residual stream and
// GEMMs with the residual add and LayerNorm fused into their epilogue.
//
// Per layer:  qkv GEMM (cuBLASLt) -> attn_pos (Selective RoPE + attention) -> gemm_ln<256>: out-proj + residual + LN2
//             -> up GEMM + GELU (cuBLASLt) -> gemm_ln<512, pos>: down-proj + residual + LN1 of the
//             next layer + rn + the next layer's Selective RoPE projection P (fp32).
// The last layer only needs the VAL/POL rows after attention: out-proj, MLP and the final residual
// run on those 2 rows per position.
// Training keeps the fp32-residual path in model.cuh (it matches the JAX model); this path differs
// from it by the bf16 rounding of the residual stream.
#pragma once
#include "model.cuh"

namespace model {

// 8 warps as GL_WM (rows) x GL_WN (cols) with 64 x 64 warp tiles; a block covers full rows (BN = D)
constexpr int GL_WN = D / 64, GL_WM = 8 / GL_WN, GL_BM = 64 * GL_WM, GL_BN = D, GL_BK = 32, GL_ST = 3,
              GL_THREADS = 256;
constexpr int GL_A_STAGE = GL_BM * GL_BK * 2, GL_B_STAGE = GL_BN * GL_BK * 2;
constexpr int GL_SMEM = GL_ST * (GL_A_STAGE + GL_B_STAGE);  // 72 KB
constexpr int GL_HLD = D + 1;                              // P staging row stride (floats)
constexpr int GL_HS_OFF = GL_BM * GL_WN * 3 * 4;           // after the row reductions
static_assert(GL_HS_OFF + 64 * GL_HLD * 4 <= GL_SMEM, "epilogue staging must fit in the pipeline smem");

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
// byte offset of 16-byte chunk `ch` of row `row` in a tile with 64-byte rows (XOR swizzle: the
// 8 rows an ldmatrix reads hit 8 different bank groups)
__device__ __forceinline__ int swz(int row, int ch) { return row * 64 + ((ch ^ ((row >> 1) & 3)) << 4); }

// x[R, 256] (bf16 residual, in/out) += A[R, KD] . W + bias; h = LN(x) * g + b, times s (bf16).
// Wt is W transposed ([256, KD], bf16). With POS: rn = rsqrt(sum h^2 + 1e-6) and P = h . wpos (fp32).
template <int KD, bool POS>
__global__ void __launch_bounds__(GL_THREADS, 1)
    gemm_ln_k(const bf16* __restrict__ A, const bf16* __restrict__ Wt, const float* __restrict__ bias,
              bf16* __restrict__ x, int R, const float* __restrict__ g, const float* __restrict__ bta, float s,
              bf16* __restrict__ h, const float* __restrict__ wpos, float* __restrict__ rn, float* __restrict__ P) {
  extern __shared__ __align__(128) char gl_smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, cq = lane & 3;
  const int wm = warp / GL_WN, wn = warp % GL_WN;
  const int row0 = blockIdx.x * GL_BM;
  constexpr int KT = KD / GL_BK;
  const uint32_t sbase = smem_u32(gl_smem);
  auto load = [&](int st, int kt) {
    const uint32_t sa = sbase + st * (GL_A_STAGE + GL_B_STAGE), sb = sa + GL_A_STAGE;
    const int k0 = kt * GL_BK;
#pragma unroll
    for (int i = 0; i < GL_BM / 64; i++) {
      const int id = tid + i * GL_THREADS, r = id >> 2, ch = id & 3, gr = row0 + r;
      cp_async16(sa + swz(r, ch), A + (long)min(gr, R - 1) * KD + k0 + ch * 8, gr < R ? 16 : 0);
    }
#pragma unroll
    for (int i = 0; i < GL_BN / 64; i++) {
      const int id = tid + i * GL_THREADS, n = id >> 2, ch = id & 3;
      cp_async16(sb + swz(n, ch), Wt + (long)n * KD + k0 + ch * 8, 16);
    }
  };
  float acc[4][8][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
#pragma unroll
  for (int st = 0; st < GL_ST - 1; st++) {
    load(st, st);
    cp_commit();
  }
  for (int kt = 0; kt < KT; kt++) {
    cp_wait<GL_ST - 2>();
    __syncthreads();
    if (kt + GL_ST - 1 < KT) load((kt + GL_ST - 1) % GL_ST, kt + GL_ST - 1);
    cp_commit();
    const uint32_t sa = sbase + (kt % GL_ST) * (GL_A_STAGE + GL_B_STAGE), sb = sa + GL_A_STAGE;
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      uint32_t af[4][4], bfr[8][2];
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
        ldsm_x4(sa + swz(wm * 64 + mt * 16 + (lane & 15), ks * 2 + (lane >> 4)), af[mt][0], af[mt][1], af[mt][2],
                af[mt][3]);
#pragma unroll
      for (int np = 0; np < 4; np++)
        ldsm_x4(sb + swz(wn * 64 + np * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 2 + ((lane >> 3) & 1)),
                bfr[2 * np][0], bfr[2 * np][1], bfr[2 * np + 1][0], bfr[2 * np + 1][1]);
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int nt = 0; nt < 8; nt++) mma16816(acc[mt][nt], af[mt], bfr[nt][0], bfr[nt][1]);
    }
  }
  cp_wait<0>();
  __syncthreads();  // pipeline smem is free from here on

  // ---- epilogue. Thread holds rows rl = wm*64 + mt*16 + gq + 8*hf, cols wn*64 + nt*8 + 2*cq (+1).
  float* red = (float*)gl_smem;  // [GL_BM rows][GL_WN col-warps][2]
  float bcol[8][2];
#pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    const int col = wn * 64 + nt * 8 + 2 * cq;
    bcol[nt][0] = bias[col];
    bcol[nt][1] = bias[col + 1];
  }
#pragma unroll
  for (int mt = 0; mt < 4; mt++)
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int rl = wm * 64 + mt * 16 + gq + 8 * hf, row = row0 + rl;
      float su = 0.f, sq = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        const int col = wn * 64 + nt * 8 + 2 * cq;
        float2 xo = make_float2(0.f, 0.f);
        if (row < R) xo = __bfloat1622float2(*(const __nv_bfloat162*)(x + (long)row * D + col));
        // the residual stream is bf16: LN sees the stored (rounded) value
        const __nv_bfloat162 nb2 =
            __floats2bfloat162_rn(acc[mt][nt][2 * hf] + bcol[nt][0] + xo.x, acc[mt][nt][2 * hf + 1] + bcol[nt][1] + xo.y);
        const float2 v = __bfloat1622float2(nb2);
        if (row < R) *(__nv_bfloat162*)(x + (long)row * D + col) = nb2;
        acc[mt][nt][2 * hf] = v.x;
        acc[mt][nt][2 * hf + 1] = v.y;
        su += v.x + v.y;
        sq += v.x * v.x + v.y * v.y;
      }
      su += __shfl_xor_sync(0xffffffffu, su, 1);
      su += __shfl_xor_sync(0xffffffffu, su, 2);
      sq += __shfl_xor_sync(0xffffffffu, sq, 1);
      sq += __shfl_xor_sync(0xffffffffu, sq, 2);
      if (cq == 0) {
        red[(rl * GL_WN + wn) * 2] = su;
        red[(rl * GL_WN + wn) * 2 + 1] = sq;
      }
    }
  __syncthreads();
  float gcol[8][2], bbcol[8][2];
#pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    const int col = wn * 64 + nt * 8 + 2 * cq;
    gcol[nt][0] = g[col] * s;
    gcol[nt][1] = g[col + 1] * s;
    bbcol[nt][0] = bta[col] * s;
    bbcol[nt][1] = bta[col + 1] * s;
  }
  float* red2 = red + GL_BM * GL_WN * 2;  // [GL_BM][GL_WN] sum of h^2 (POS)
#pragma unroll
  for (int mt = 0; mt < 4; mt++)
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int rl = wm * 64 + mt * 16 + gq + 8 * hf, row = row0 + rl;
      float su = 0.f, sq = 0.f;
#pragma unroll
      for (int w = 0; w < GL_WN; w++) {
        const float2 r2 = *(const float2*)(red + (rl * GL_WN + w) * 2);
        su += r2.x;
        sq += r2.y;
      }
      const float mean = su / D, var = fmaxf(sq / D - mean * mean, 0.f), rstd = rsqrtf(var + LN_EPS);
      float oo = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        const int col = wn * 64 + nt * 8 + 2 * cq;
        const float o0 = (acc[mt][nt][2 * hf] - mean) * rstd * gcol[nt][0] + bbcol[nt][0];
        const float o1 = (acc[mt][nt][2 * hf + 1] - mean) * rstd * gcol[nt][1] + bbcol[nt][1];
        if (row < R) *(__nv_bfloat162*)(h + (long)row * D + col) = __floats2bfloat162_rn(o0, o1);
        acc[mt][nt][2 * hf] = o0;
        acc[mt][nt][2 * hf + 1] = o1;
        oo += o0 * o0 + o1 * o1;
      }
      if (POS) {
        oo += __shfl_xor_sync(0xffffffffu, oo, 1);
        oo += __shfl_xor_sync(0xffffffffu, oo, 2);
        if (cq == 0) red2[rl * GL_WN + wn] = oo;
      }
    }
  if constexpr (POS) {
    __syncthreads();
    for (int r = tid; r < GL_BM; r += GL_THREADS) {
      if (row0 + r >= R) break;
      float q = 0.f;
#pragma unroll
      for (int w = 0; w < GL_WN; w++) q += red2[r * GL_WN + w];
      rn[row0 + r] = rsqrtf(q + 1e-6f);
    }
    // P = h . wpos in fp32, one row group of 64 at a time staged in smem
    float* hs = (float*)(gl_smem + GL_HS_OFF);
    constexpr int PK = NPOS / 4;  // P columns per thread
    for (int grp = 0; grp < GL_WM; grp++) {
      if (wm == grp) {
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
          for (int hf = 0; hf < 2; hf++) {
            const int rr = mt * 16 + gq + 8 * hf;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
              const int col = wn * 64 + nt * 8 + 2 * cq;
              hs[rr * GL_HLD + col] = acc[mt][nt][2 * hf];
              hs[rr * GL_HLD + col + 1] = acc[mt][nt][2 * hf + 1];
            }
          }
      }
      __syncthreads();
      const int rr = tid >> 2, kg = tid & 3, row = row0 + grp * 64 + rr;
      float pa[PK];
#pragma unroll
      for (int k = 0; k < PK; k++) pa[k] = 0.f;
      const float* hrow = hs + rr * GL_HLD;
      const float* wcol = wpos + kg * PK;
#pragma unroll 4
      for (int c = 0; c < D; c++) {
        const float hv = hrow[c];
#pragma unroll
        for (int k = 0; k < PK; k++) pa[k] += hv * __ldg(wcol + c * NPOS + k);
      }
      if (row < R) {
#pragma unroll
        for (int k = 0; k < PK; k++) P[(long)row * NPOS + kg * PK + k] = pa[k];
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------- fused Selective RoPE + attention
// One block per position, warp = head. Phase 1 is pos_fwd_k with the intermediates in registers
// (phases phi [64][H*NP] and decay prefix sums lam [64][2H] go to smem only); phase 2 is
// attn_fwd_reg_k reading them from smem, with V transposed in registers (movmatrix) instead of
// through smem.
constexpr int AP_THREADS = 32 * H;
constexpr int AP_SMEM = (NSQ * RK + NSQ * H + NSQ * H * NP + NSQ * 2 * H) * 4;  // 42 KB

__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}

__device__ __forceinline__ void load_rot_s(const bf16* __restrict__ qkv, const float* phs, long row0, int hh, int t,
                                           int off, int c, uint32_t* ks0, uint32_t* ks1) {
  if (t >= T) { ks0[0] = ks0[1] = ks1[0] = ks1[1] = 0u; return; }
  const bf16* src = qkv + (row0 + t) * 3 * D + off + hh * DH;
  const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c));
  const float2 bq = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c + 8));
  const float2 cq = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c + 16));
  const float2 dq = __bfloat1622float2(*(const __nv_bfloat162*)(src + 2 * c + 24));
  float x1[4] = {a.x, a.y, bq.x, bq.y}, x2[4] = {cq.x, cq.y, dq.x, dq.y};
  if (t < NSQ) {
    const float* ph = phs + t * (H * NP) + hh * NP;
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

__global__ void __launch_bounds__(AP_THREADS, 2)
    attn_pos_k(const bf16* __restrict__ qkv, const float* __restrict__ P, const float* __restrict__ rn, PosParams pp,
               bf16* __restrict__ o) {
  extern __shared__ __align__(16) float ap_smem[];
  float* z1 = ap_smem;            // [64][RK]
  float* gate = z1 + NSQ * RK;    // [64][H]
  float* phs = gate + NSQ * H;    // [64][H*NP]
  float* lms = phs + NSQ * H * NP;  // [64][2H]
  const int b = blockIdx.x, tid = threadIdx.x;
  const long row0 = (long)b * T;
  for (int i = tid; i < NSQ * RK; i += AP_THREADS) {
    const int t = i / RK, r = i % RK;
    z1[i] = P[(row0 + t) * NPOS + r] * rn[row0 + t];
  }
  for (int i = tid; i < NSQ * H; i += AP_THREADS) {
    const int t = i / H, kk = i % H;
    gate[i] = sigmoidf(P[(row0 + t) * NPOS + RK + kk] * rn[row0 + t] + pp.bg[kk]);
  }
  __syncthreads();
  if (tid < H * NP) {  // phases of channel c
    const int c = tid, hh = c / NP, p = c % NP;
    float wu[RK];
#pragma unroll
    for (int r = 0; r < RK; r++) wu[r] = pp.wu[r * H * NP + c];
    const float bu = pp.bu[c];
    float z2[NSQ];
#pragma unroll
    for (int t = 0; t < NSQ; t++) {
      float a = bu;
#pragma unroll
      for (int r = 0; r < RK; r++) a += z1[t * RK + r] * wu[r];
      z2[t] = a;
    }
    float kc[9];
#pragma unroll
    for (int i = 0; i < 9; i++) kc[i] = pp.conv[i * H * NP + c];
    const float sc = __expf(pp.lt[c]);
    float colrun[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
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
            if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) a += z2[ii * 8 + jj] * kc[(di + 1) * 3 + dj + 1];
          }
        const float om = a * sigmoidf(a) * gate[(i * 8 + j) * H + hh];
        float out;
        if (p < PA) { run += om; out = run; }
        else { colrun[j] += om; out = colrun[j]; }
        phs[(i * 8 + j) * (H * NP) + c] = out * sc;
      }
    }
  } else if (tid < H * NP + 2 * H) {  // decay prefix sums, channel k = h * 2 + axis
    const int c = tid - H * NP, axis = c & 1;
    float colr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 8; i++) {
      float run = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int t = i * 8 + j;
        const float nl = softplusf(-(P[(row0 + t) * NPOS + RK + H + c] * rn[row0 + t] + pp.bd[c]));
        float out;
        if (axis == 0) { run += nl; out = run; }
        else { colr[j] += nl; out = colr[j]; }
        lms[t * 2 * H + c] = out;
      }
    }
  }
  __syncthreads();

  // ---- attention for head hh = warp
  const int hh = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  uint32_t kf[10][2][2];
#pragma unroll
  for (int j = 0; j < 10; j++) load_rot_s(qkv, phs, row0, hh, 8 * j + g, D, c, kf[j][0], kf[j][1]);
  // V^T fragments: tile (8 keys kb, 8 dims n) loaded row-major, transposed with movmatrix
  uint32_t vf[5][4][2];
#pragma unroll
  for (int kb = 0; kb < 10; kb++)
#pragma unroll
    for (int n = 0; n < 4; n++) {
      const int key = 8 * kb + g;
      uint32_t v = 0u;
      if (key < T) v = *(const uint32_t*)(qkv + (row0 + key) * 3 * D + 2 * D + hh * DH + 8 * n + 2 * c);
      vf[kb >> 1][n][kb & 1] = movtrans(v);
    }
  const float scale = rsqrtf((float)DH);
  const float* lxs = lms + hh * 2;  // lam x of token t: lxs[t * 2H], y: lxs[t * 2H + 1]
  for (int rt = 0; rt < 5; rt++) {
    const int r0 = rt * 16 + g, r1 = r0 + 8;
    uint32_t qa[2][4];
    {
      uint32_t a0[2], a1[2], b0[2], b1[2];
      load_rot_s(qkv, phs, row0, hh, r0, 0, c, a0, a1);
      load_rot_s(qkv, phs, row0, hh, r1, 0, c, b0, b1);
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
    const float lx0 = r0 < NSQ ? lxs[r0 * 2 * H] : 0.f, ly0 = r0 < NSQ ? lxs[r0 * 2 * H + 1] : 0.f;
    const float lx1 = r1 < NSQ ? lxs[r1 * 2 * H] : 0.f, ly1 = r1 < NSQ ? lxs[r1 * 2 * H + 1] : 0.f;
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 10; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = 8 * j + 2 * c + (e & 1), row = e < 2 ? r0 : r1;
        float a = sacc[j][e] * scale;
        if (key >= T) a = -INFINITY;
        else if (row < NSQ && key < NSQ)
          a -= fabsf((e < 2 ? lx0 : lx1) - lxs[key * 2 * H]) + fabsf((e < 2 ? ly0 : ly1) - lxs[key * 2 * H + 1]);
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
        const float xv = __expf(sacc[j][e] - (e < 2 ? m0 : m1));
        sacc[j][e] = xv;
        if (e < 2) s0 += xv; else s1 += xv;
      }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    const float i0 = 1.f / s0, i1 = 1.f / s1;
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
        *(__nv_bfloat162*)(o + (row0 + r0) * D + hh * DH + 8 * n + 2 * c) = __floats2bfloat162_rn(oacc[n][0], oacc[n][1]);
      if (r1 < T)
        *(__nv_bfloat162*)(o + (row0 + r1) * D + hh * DH + 8 * n + 2 * c) = __floats2bfloat162_rn(oacc[n][2], oacc[n][3]);
    }
  }
}

// x = embed output for square rows, special tokens for VAL/POL rows (bf16 residual)
__global__ void embed_init_bf16_k(const bf16* __restrict__ y, const float* __restrict__ special, bf16* x, int B) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)B * T * D) return;
  const int t = (int)(i / D % T), c = (int)(i % D);
  x[i] = t < NSQ ? y[i] : __float2bfloat16(special[(t - NSQ) * D + c]);
}

// rows 64, 65 (VAL, POL) of each position: src [B*T, W] -> dst [2B, W]
__global__ void gather_heads_k(const bf16* __restrict__ src, bf16* __restrict__ dst, int B, int W) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)B * 2 * W) return;
  const long r = i / W;
  dst[i] = src[((r >> 1) * T + NSQ + (r & 1)) * W + i % W];
}

__global__ void final_add_bf16_k(const bf16* __restrict__ x, const bf16* __restrict__ y, float* __restrict__ out, long n) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = __bfloat162float(__float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i])));
}

inline void fused_init() {
  CK(cudaFuncSetAttribute(attn_pos_k, cudaFuncAttributeMaxDynamicSharedMemorySize, AP_SMEM));
  CK(cudaFuncSetAttribute(gemm_ln_k<D, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, GL_SMEM));
  CK(cudaFuncSetAttribute(gemm_ln_k<DM, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, GL_SMEM));
}

inline void forward_infer(Model& m, Work& w, int B, cudaStream_t s) {
  static const bool once = (fused_init(), true);
  (void)once;
  Gemm& gm = m.gemm;
  const int R = B * T, R2 = 2 * B;
  const Layout& lay = m.lay;
  linear_fwd(gm, s, R, NFP, D, w.obs, CUDA_R_16BF, NFP, m.dv.embed, CUDA_R_16BF, w.yb, CUDA_R_16BF, D, m.dv.embed_b);
  embed_init_bf16_k<<<cdiv((long)R * D, 256), 256, 0, s>>>(w.yb, m.p(lay.special), w.xb, B);
  ln_pos_fwd_k<<<cdiv(R, LP_ROWS), LP_THREADS, 0, s>>>(w.xb, (const bf16*)nullptr, w.xb, R, m.p(lay.ly[0].ln1_s),
                                                      m.p(lay.ly[0].ln1_b), 1.f, m.dv.wpos[0], w.h1, nullptr, nullptr,
                                                      w.rn, w.Pp);
  for (int l = 0; l < L; l++) {
    const LayerIdx& ix = lay.ly[l];
    const float sc = 1.f / sqrtf((float)(l + 1));
    linear_fwd(gm, s, R, D, 3 * D, w.h1, CUDA_R_16BF, D, m.dv.qkv[l], CUDA_R_16BF, w.qkv, CUDA_R_16BF, 3 * D,
               m.dv.qkv_b[l]);
    attn_pos_k<<<B, AP_THREADS, AP_SMEM, s>>>(w.qkv, w.Pp, w.rn, m.pos_params(l), w.o);
    if (l < L - 1) {
      gemm_ln_k<D, false><<<cdiv(R, GL_BM), GL_THREADS, GL_SMEM, s>>>(w.o, m.dv.outT[l], m.p(ix.out_b), w.xb, R,
                                                                      m.p(ix.ln2_s), m.p(ix.ln2_b), sc, w.h2, nullptr,
                                                                      nullptr, nullptr);
      linear_fwd(gm, s, R, D, DM, w.h2, CUDA_R_16BF, D, m.dv.up[l], CUDA_R_16BF, w.a, CUDA_R_16BF, DM, m.dv.up_b[l],
                 0.f, Epi::GELU_BIAS);
      const LayerIdx& nx = lay.ly[l + 1];
      gemm_ln_k<DM, true><<<cdiv(R, GL_BM), GL_THREADS, GL_SMEM, s>>>(
          w.a, m.dv.downT[l], m.p(ix.down_b), w.xb, R, m.p(nx.ln1_s), m.p(nx.ln1_b), 1.f / sqrtf((float)(l + 2)), w.h1,
          m.dv.wpos[l + 1], w.rn, w.Pp);
    } else {  // last layer: only the VAL/POL rows feed the heads
      gather_heads_k<<<cdiv((long)R2 * D, 256), 256, 0, s>>>(w.o, w.og, B, D);
      gather_heads_k<<<cdiv((long)R2 * D, 256), 256, 0, s>>>(w.xb, w.xg, B, D);
      gemm_ln_k<D, false><<<cdiv(R2, GL_BM), GL_THREADS, GL_SMEM, s>>>(w.og, m.dv.outT[l], m.p(ix.out_b), w.xg, R2,
                                                                       m.p(ix.ln2_s), m.p(ix.ln2_b), sc, w.hg, nullptr,
                                                                       nullptr, nullptr);
      linear_fwd(gm, s, R2, D, DM, w.hg, CUDA_R_16BF, D, m.dv.up[l], CUDA_R_16BF, w.ag, CUDA_R_16BF, DM, m.dv.up_b[l],
                 0.f, Epi::GELU_BIAS);
      linear_fwd(gm, s, R2, DM, D, w.ag, CUDA_R_16BF, DM, m.dv.down[l], CUDA_R_16BF, w.og, CUDA_R_16BF, D,
                 m.dv.down_b[l]);
      final_add_bf16_k<<<cdiv((long)R2 * D, 256), 256, 0, s>>>(w.xg, w.og, w.xfs, (long)R2 * D);
    }
  }
  // heads (fp32) on the compact VAL (even) / POL (odd) rows
  linear_fwd(gm, s, B, D, 3, w.xfs, CUDA_R_32F, 2 * D, m.p(lay.val_k), CUDA_R_32F, w.wdl, CUDA_R_32F, 3,
             m.p(lay.val_b));
  linear_fwd(gm, s, B, D, NA, w.xfs + D, CUDA_R_32F, 2 * D, m.p(lay.pol_k), CUDA_R_32F, w.pol, CUDA_R_32F, NA,
             m.p(lay.pol_b));
  CK(cudaGetLastError());
}

inline void forward_infer(Model& m, Work& w, int B) { forward_infer(m, w, B, m.st); }

}  // namespace model
