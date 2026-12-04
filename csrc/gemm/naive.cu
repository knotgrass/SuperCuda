#include "common.cuh"
#include "naive.cuh"

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

/**
 * @brief Single GEneral Matrix Multiply
 *        C = alpha * A @ B + beta * C, row-major
 *        A: M x K, B: K x N, C: M x N
 *        One thread per element of C: x -> row, y -> col
 *
 * @param[in, out] C overwritten with the result
 */
__global__ void naive_gemm(
    const int M, const int N, const int K,
    float alpha, const float *A, const float *B,
    float beta, float *C
) {
    const uint32_t rowIdx = blockIdx.x * blockDim.x + threadIdx.x; // x -> row
    const uint32_t colIdx = blockIdx.y * blockDim.y + threadIdx.y; // y -> col

    if (rowIdx < M && colIdx < N){
        /**
         * k: is colIdx of A and rowIdx of B
         * K: rowDim(num of cols) of matrix A
         * K: colDim(num of rows) of matrix B
         *
         * n & N is index & rowDim(num of col) of matrix B and C
         *
         * A: M x K    A[rowIdx][k]      = A[rowIdx * K + k]
         * B: K x N    B[k][colIdx]      = B[k * N + colIdx]
         * C: M x N    C[rowIdx][colIdx] = C[rowIdx * N + colIdx]
         */

        float c = 0.0f;

        for (int k = 0; k < K; k++) {
            c += A[rowIdx * K + k] * B[k * N + colIdx];
        }

        const uint32_t c_Idx = rowIdx * N + colIdx;
        C[c_Idx] = alpha * c + beta * C[c_Idx];
    }
}

/**
 * @brief const int + device pointer + stream -> cudaError_t
 */
cudaError_t launch_naive_gemm(
    const int M, const int N, const int K,
    float alpha, const float *dA, const float *dB,
    float beta, float *dC, cudaStream_t stream) {

    if (M == 0 || N == 0)
        return cudaSuccess;

    constexpr int BLOCK = 32;
    constexpr size_t smem_size = 0; // naive kernel don't use shared memory
    dim3 block(BLOCK, BLOCK); // 1024 threads
    dim3 grid(CEIL_DIV(M, BLOCK), CEIL_DIV(N, BLOCK)); // x -> rows, y -> cols

    naive_gemm<<<grid, block, smem_size, stream>>>(M, N, K, alpha, dA, dB, beta, dC);

    return cudaGetLastError();
}
