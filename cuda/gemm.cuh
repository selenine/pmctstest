// Thin cublasLt wrapper with an algorithm cache, plus row-major "linear layer" helpers.
#pragma once
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cstring>
#include <map>
#include <tuple>
#include "common.cuh"

#define CKB(x)                                                                         \
  do {                                                                                 \
    cublasStatus_t s_ = (x);                                                           \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                 \
      fprintf(stderr, "cuBLAS error %d at %s:%d: %s\n", (int)s_, __FILE__, __LINE__, #x); \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)

typedef __nv_bfloat16 bf16;

// bias has the same type as D
__global__ void add_bias_k(void* D, cudaDataType dt, int m, int n, int ldd, const void* bias) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)m * n) return;
  const int r = (int)(i % m), c = (int)(i / m);
  if (dt == CUDA_R_32F) ((float*)D)[(long)c * ldd + r] += ((const float*)bias)[r];
  else {
    bf16* p = (bf16*)D + (long)c * ldd + r;
    *p = __float2bfloat16(__bfloat162float(*p) + __bfloat162float(((const bf16*)bias)[r]));
  }
}

enum class Epi { NONE = 0, BIAS = 1, GELU_BIAS = 2, GELU_AUX_BIAS = 3 };

__global__ void gelu_fallback_k(bf16* D, bf16* aux, int m, int n, int ldd) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= (long)m * n) return;
  const int r = (int)(i % m), c = (int)(i / m);
  const float x = __bfloat162float(D[(long)c * ldd + r]);
  if (aux) aux[(long)c * ldd + r] = D[(long)c * ldd + r];
  const float k = 0.7978845608028654f;
  D[(long)c * ldd + r] = __float2bfloat16(0.5f * x * (1.f + tanhf(k * (x + 0.044715f * x * x * x))));
}

struct Gemm {
  cublasLtHandle_t lt{};
  size_t wsz = 64ull << 20;
  std::map<cudaStream_t, void*> wss;  // one cuBLASLt workspace per stream (concurrent forwards)
  struct Entry {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
    bool fused;
    bool tuned;
    int ncand;
    cublasLtMatmulAlgo_t cand[8];
  };
  typedef std::tuple<int, int, int, int, int, int, int, int, int, int, int, int, int, int> Key;
  std::map<Key, Entry> cache;

  void init() {
    CKB(cublasLtCreate(&lt));
  }

  // Column-major D[m,n] = op(A)[m,k] * op(B)[k,n] (+ beta * D) (+ bias[m]); all fp32 accumulate.
  // GELU epilogues (bf16 D only): D = gelu(AB + bias); GELU_AUX_BIAS also stores AB + bias to aux.
  void run(cudaStream_t s, bool ta, bool tb, int m, int n, int k, const void* A, cudaDataType at, int lda,
           const void* B, cudaDataType bt, int ldb, void* D, cudaDataType dt, int ldd, float beta,
           const void* bias, Epi epi = Epi::NONE, void* aux = nullptr) {
    if (m == 0 || n == 0) return;
    if (bias && epi == Epi::NONE) epi = Epi::BIAS;
    Key key{ta, tb, m, n, k, lda, ldb, ldd, (int)at, (int)bt, (int)dt, beta != 0.f, (int)epi, 0};
    auto it = cache.find(key);
    if (it == cache.end()) it = cache.emplace(key, make(ta, tb, m, n, k, at, lda, bt, ldb, dt, ldd, epi)).first;
    Entry& e = it->second;
    if (e.fused && bias) CKB(cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    if (e.fused && epi == Epi::GELU_AUX_BIAS)
      CKB(cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &aux, sizeof(aux)));
    const float alpha = 1.f;
    auto wit = wss.find(s);
    if (wit == wss.end()) {
      void* p;
      CK(cudaMalloc(&p, wsz));
      wit = wss.emplace(s, p).first;
    }
    void* ws = wit->second;
    if (!e.tuned) {
      // first use: time the heuristic's candidates on the real operands (only when D is not an
      // accumulator, so the trial runs are harmless) and keep the fastest
      e.tuned = true;
      if (beta == 0.f && e.ncand > 1 && (long)m * n * k > (1l << 26)) {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        float best = 1e30f;
        for (int i = 0; i < e.ncand; i++) {
          if (cublasLtMatmul(lt, e.desc, &alpha, A, e.a, B, e.b, &beta, D, e.c, D, e.c, &e.cand[i], ws, wsz, s) !=
              CUBLAS_STATUS_SUCCESS)
            continue;
          CK(cudaEventRecord(e0, s));
          for (int r = 0; r < 3; r++)
            cublasLtMatmul(lt, e.desc, &alpha, A, e.a, B, e.b, &beta, D, e.c, D, e.c, &e.cand[i], ws, wsz, s);
          CK(cudaEventRecord(e1, s));
          CK(cudaEventSynchronize(e1));
          float ms;
          CK(cudaEventElapsedTime(&ms, e0, e1));
          if (ms < best) { best = ms; e.algo = e.cand[i]; }
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
      }
    }
    CKB(cublasLtMatmul(lt, e.desc, &alpha, A, e.a, B, e.b, &beta, D, e.c, D, e.c, &e.algo, ws, wsz, s));
    if (!e.fused) {
      if (bias) add_bias_k<<<cdiv((long)m * n, 256), 256, 0, s>>>(D, dt, m, n, ldd, bias);
      if (epi == Epi::GELU_BIAS || epi == Epi::GELU_AUX_BIAS)
        gelu_fallback_k<<<cdiv((long)m * n, 256), 256, 0, s>>>((bf16*)D, (bf16*)aux, m, n, ldd);
    }
  }

 private:
  cublasLtMatmulDesc_t make_desc(bool ta, bool tb, Epi epi, int ldd, cudaDataType bty) {
    cublasLtMatmulDesc_t d;
    CKB(cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, opb = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    CKB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
    CKB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
    if (epi != Epi::NONE) {
      cublasLtEpilogue_t e = epi == Epi::BIAS ? CUBLASLT_EPILOGUE_BIAS
                             : epi == Epi::GELU_BIAS ? CUBLASLT_EPILOGUE_GELU_BIAS
                                                     : CUBLASLT_EPILOGUE_GELU_AUX_BIAS;
      CKB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
      CKB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bty, sizeof(bty)));
      if (epi == Epi::GELU_AUX_BIAS) {
        int64_t ld = ldd;
        cudaDataType aty = CUDA_R_16BF;
        CKB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &ld, sizeof(ld)));
        CKB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, &aty, sizeof(aty)));
      }
    }
    return d;
  }

  Entry make(bool ta, bool tb, int m, int n, int k, cudaDataType at, int lda, cudaDataType bt, int ldb,
             cudaDataType dt, int ldd, Epi epi) {
    Entry e{};
    CKB(cublasLtMatrixLayoutCreate(&e.a, at, ta ? k : m, ta ? m : k, lda));
    CKB(cublasLtMatrixLayoutCreate(&e.b, bt, tb ? n : k, tb ? k : n, ldb));
    CKB(cublasLtMatrixLayoutCreate(&e.c, dt, m, n, ldd));
    cublasLtMatmulPreference_t pref;
    CKB(cublasLtMatmulPreferenceCreate(&pref));
    CKB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t res[8] = {};
    int found = 0;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (epi != Epi::NONE) {
      e.desc = make_desc(ta, tb, epi, ldd, dt);
      st = cublasLtMatmulAlgoGetHeuristic(lt, e.desc, e.a, e.b, e.c, e.c, pref, 8, res, &found);
      e.fused = st == CUBLAS_STATUS_SUCCESS && found > 0;
      if (!e.fused) cublasLtMatmulDescDestroy(e.desc);
      if (!e.fused && getenv("PMCTS_GEMM_VERBOSE"))
        fprintf(stderr, "gemm: epilogue %d not fused for m=%d n=%d k=%d dt=%d\n", (int)epi, m, n, k, (int)dt);
    } else {
      e.fused = true;
    }
    if (!e.fused || epi == Epi::NONE) {
      e.desc = make_desc(ta, tb, Epi::NONE, ldd, dt);
      found = 0;
      st = cublasLtMatmulAlgoGetHeuristic(lt, e.desc, e.a, e.b, e.c, e.c, pref, 8, res, &found);
    }
    if (st != CUBLAS_STATUS_SUCCESS || !found) {
      fprintf(stderr, "no cublasLt algorithm (status %d) for ta=%d tb=%d m=%d n=%d k=%d lda=%d ldb=%d ldd=%d types %d %d %d\n",
              (int)st, ta, tb, m, n, k, lda, ldb, ldd, at, bt, dt);
      exit(1);
    }
    e.algo = res[0].algo;
    e.ncand = found;
    for (int i = 0; i < found; i++) e.cand[i] = res[i].algo;
    e.tuned = false;
    cublasLtMatmulPreferenceDestroy(pref);
    return e;
  }
};

// Row-major helpers. X[R,K] * W[K,N] -> Y[R,N]; W stored row-major [K,N] (flax kernel layout).
// ldx/ldy are row strides in elements (default dense).
inline void linear_fwd(Gemm& g, cudaStream_t s, int R, int K, int N, const void* X, cudaDataType xt, int ldx,
                       const void* W, cudaDataType wt, void* Y, cudaDataType yt, int ldy, const void* bias,
                       float beta = 0.f, Epi epi = Epi::NONE, void* aux = nullptr) {
  g.run(s, false, false, N, R, K, W, wt, N, X, xt, ldx, Y, yt, ldy, beta, bias, epi, aux);
}
// dX[R,K] = dY[R,N] * W^T
inline void linear_dx(Gemm& g, cudaStream_t s, int R, int K, int N, const void* dY, cudaDataType yt, int ldy,
                      const void* W, cudaDataType wt, void* dX, cudaDataType xt, int ldx, float beta = 0.f) {
  g.run(s, true, false, K, R, N, W, wt, N, dY, yt, ldy, dX, xt, ldx, beta, nullptr);
}
// dW[K,N] = X^T * dY (fp32 out)
inline void linear_dw(Gemm& g, cudaStream_t s, int R, int K, int N, const void* X, cudaDataType xt, int ldx,
                      const void* dY, cudaDataType yt, int ldy, float* dW, float beta = 0.f) {
  g.run(s, false, true, N, K, R, dY, yt, ldy, X, xt, ldx, dW, CUDA_R_32F, N, beta, nullptr);
}
