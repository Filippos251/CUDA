#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// --- Step 3: Custom CUDA Kernel για τη σύνθεση των E και F ---
__global__ void combineResultsKernel(float* AC, float* BD, float* AD, float* BC, float* E, float* F, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        int idx = row * N + col;
        // Υπολογισμός πραγματικού (E = AC - BD) και φανταστικού μέρους (F = AD + BC) 
        E[idx] = AC[idx] - BD[idx];
        F[idx] = AD[idx] + BC[idx];
    }
}

// --- Σειριακή υλοποίηση στη CPU για validation ---
void multiplyComplexCPU(float* A, float* B, float* C, float* D, float* E, float* F, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sumE = 0.0f;
            float sumF = 0.0f;
            for (int k = 0; k < N; k++) {
                sumE += A[i * N + k] * C[k * N + j] - B[i * N + k] * D[k * N + j];
                sumF += A[i * N + k] * D[k * N + j] + B[i * N + k] * C[k * N + j];
            }
            E[i * N + j] = sumE;
            F[i * N + j] = sumF;
        }
    }
}

// --- Συνάρτηση ελέγχου σφάλματος ---
void validateResults(float* gpu_res, float* cpu_res, int N, const char* label) {
    float max_error = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float diff = fabsf(gpu_res[i] - cpu_res[i]);
        if (diff > max_error) max_error = diff;
    }
    printf("Maximum error for matrix %s: %e\n", label, max_error); [cite: 73]
}

int main() {
    // Χρήση του macro MATRIX_N που ορίστηκε στο Makefile
    int N = MATRIX_N; 
    size_t size = N * N * sizeof(float);
    
    // --- Step 1: Host Allocation & Initialization [cite: 53] ---
    float *h_A = (float*)malloc(size);
    float *h_B = (float*)malloc(size);
    float *h_C = (float*)malloc(size);
    float *h_D = (float*)malloc(size);
    float *h_E_gpu = (float*)malloc(size);
    float *h_F_gpu = (float*)malloc(size);
    float *h_E_cpu = (float*)malloc(size);
    float *h_F_cpu = (float*)malloc(size);

    for (int i = 0; i < N * N; i++) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
        h_C[i] = (float)rand() / RAND_MAX;
        h_D[i] = (float)rand() / RAND_MAX;
    }

    // --- Device Allocation [cite: 53] ---
    float *d_A, *d_B, *d_C, *d_D, *d_AC, *d_BD, *d_AD, *d_BC, *d_E, *d_F;
    cudaMalloc(&d_A, size); cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size); cudaMalloc(&d_D, size);
    cudaMalloc(&d_AC, size); cudaMalloc(&d_BD, size);
    cudaMalloc(&d_AD, size); cudaMalloc(&d_BC, size);
    cudaMalloc(&d_E, size); cudaMalloc(&d_F, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_D, h_D, size, cudaMemcpyHostToDevice);

    // --- cuBLAS Setup ---
    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f, beta = 0.0f;

    // --- Step 4: Χρονισμός με CUDA Events  ---
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Step 2: 4 κλήσεις cuBLAS GEMM (Row-major trick: C*A αντί για A*C) [cite: 55, 62, 63]
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_C, N, d_A, N, &beta, d_AC, N);
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_D, N, d_B, N, &beta, d_BD, N);
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_D, N, d_A, N, &beta, d_AD, N);
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_C, N, d_B, N, &beta, d_BC, N);

    // Step 3: Combine results με Custom Kernel [cite: 55]
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((N + 15) / 16, (N + 15) / 16);
    combineResultsKernel<<<numBlocks, threadsPerBlock>>>(d_AC, d_BD, d_AD, d_BC, d_E, d_F, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    // --- Υπολογισμός Απόδοσης [cite: 70, 71] ---
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    double seconds = ms / 1000.0;
    double flops = 8.0 * pow(N, 3) + 2.0 * pow(N, 2); // FLOP count 
    double gflops = (flops / seconds) / 1e9;

    printf("N = %d\n", N);
    printf("GPU Execution Time: %.3f ms\n", ms);
    printf("Performance: %.2f GFLOP/s\n", gflops);

    // --- Validation  ---
    cudaMemcpy(h_E_gpu, d_E, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_F_gpu, d_F, size, cudaMemcpyDeviceToHost);
    
    multiplyComplexCPU(h_A, h_B, h_C, h_D, h_E_cpu, h_F_cpu, N);
    validateResults(h_E_gpu, h_E_cpu, N, "E (Real)");
    validateResults(h_F_gpu, h_F_cpu, N, "F (Imaginary)");

    // Cleanup
    cublasDestroy(handle);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_D);
    cudaFree(d_AC); cudaFree(d_BD); cudaFree(d_AD); cudaFree(d_BC);
    cudaFree(d_E); cudaFree(d_F);
    free(h_A); free(h_B); free(h_C); free(h_D);
    return 0;
}