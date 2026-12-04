// Tiny stand-in for the CUDA toolkit headers, so `clang++ -fsyntax-only` can
// parse a .cu file on a machine with no CUDA. It declares only the keywords
// and runtime calls the baselines use; a candidate that uses more of CUDA
// fails this check with "undeclared identifier" even though nvcc would accept
// it. That limit is stated in the check's reply.
#pragma once
#include <cstddef>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __shared__

struct uint3 { unsigned int x, y, z; };
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};
extern const uint3 threadIdx, blockIdx;
extern const dim3 blockDim, gridDim;

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
cudaError_t cudaMalloc(void** pointer, size_t bytes);
cudaError_t cudaFree(void* pointer);
cudaError_t cudaMemcpy(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* pointer, int value, size_t bytes);
cudaError_t cudaDeviceSynchronize();
void __syncthreads();

// `kernel<<<grid, block>>>(args)` is not C++. The check rewrites each launch
// to this call before parsing (see static_llm.py), so the arguments are still
// type-checked against the kernel's signature.
template <typename Kernel, typename... Args>
void akol_cuda_launch(dim3 grid, dim3 block, Kernel kernel, Args... args);
