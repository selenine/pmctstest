#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

template <class T>
T* dalloc(size_t n) {
  T* p = nullptr;
  if (n) CK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

inline int cdiv(long a, long b) { return (int)((a + b - 1) / b); }
