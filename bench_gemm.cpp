// #include <iostream>
// #include <vector>
// #include <chrono>
// #include <numeric>
// #include <random>
//
// template <typename T>
// inline void escape(T* p) {
//     asm volatile("" : : "g"(p) : "memory");
// }
//
// #include <arm_neon.h>
//
// void gemm_neon_8x4(const float* A, const float* B, float* C, int M, int N, int K) {
//     // Stride M by 8 rows, N by 4 columns (1 vector width)
//     for (int i = 0; i < M; i += 8) {
//         for (int j = 0; j < N; j += 4) {
//
//             // 8 vector accumulators pinned to NEON registers (v0 - v7)
//             // Each holds 4 floats -> 32 floats total
//             float32x4_t c0 = vdupq_n_f32(0.0f);
//             float32x4_t c1 = vdupq_n_f32(0.0f);
//             float32x4_t c2 = vdupq_n_f32(0.0f);
//             float32x4_t c3 = vdupq_n_f32(0.0f);
//             float32x4_t c4 = vdupq_n_f32(0.0f);
//             float32x4_t c5 = vdupq_n_f32(0.0f);
//             float32x4_t c6 = vdupq_n_f32(0.0f);
//             float32x4_t c7 = vdupq_n_f32(0.0f);
//
//             for (int k = 0; k < K; ++k) {
//                 // 1. Load 4 contiguous elements of B into a single 128-bit vector register
//                 float32x4_t b_vec = vld1q_f32(&B[k * N + j]);
//
//                 // 2. Broadcast single float from each row of A, multiply with b_vec, and accumulate
//                 c0 = vfmaq_n_f32(c0, b_vec, A[(i + 0) * K + k]);
//                 c1 = vfmaq_n_f32(c1, b_vec, A[(i + 1) * K + k]);
//                 c2 = vfmaq_n_f32(c2, b_vec, A[(i + 2) * K + k]);
//                 c3 = vfmaq_n_f32(c3, b_vec, A[(i + 3) * K + k]);
//                 c4 = vfmaq_n_f32(c4, b_vec, A[(i + 4) * K + k]);
//                 c5 = vfmaq_n_f32(c5, b_vec, A[(i + 5) * K + k]);
//                 c6 = vfmaq_n_f32(c6, b_vec, A[(i + 6) * K + k]);
//                 c7 = vfmaq_n_f32(c7, b_vec, A[(i + 7) * K + k]);
//             }
//
//             // Write back the 8 vectors directly to C in memory (1 store instruction each)
//             vst1q_f32(&C[(i + 0) * N + j], c0);
//             vst1q_f32(&C[(i + 1) * N + j], c1);
//             vst1q_f32(&C[(i + 2) * N + j], c2);
//             vst1q_f32(&C[(i + 3) * N + j], c3);
//             vst1q_f32(&C[(i + 4) * N + j], c4);
//             vst1q_f32(&C[(i + 5) * N + j], c5);
//             vst1q_f32(&C[(i + 6) * N + j], c6);
//             vst1q_f32(&C[(i + 7) * N + j], c7);
//         }
//     }
// }
//
//
// void gemm_baseline(const float* A, const float* B, float* C, int M, int N, int K) {
//     for (int i = 0; i < M; ++i) {
//         for (int j = 0; j < N; ++j) {
//             float sum = 0.0f;
//             for (int k = 0; k < K; ++k) {
//                 sum += A[i * K + k] * B[k * N + j];
//             }
//             C[i * N + j] = sum;
//         }
//     }
// }
//
// void gemm_tiled_4x4(const float* A, const float* B, float* C, int M, int N, int K) {
//     // Process C in blocks of 4 rows and 4 columns
//     for (int i = 0; i < M; i += 4) {
//         for (int j = 0; j < N; j += 4) {
//
//             // 16 accumulators pinned to CPU registers
//             float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
//             float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
//             float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
//             float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
//
//             for (int k = 0; k < K; ++k) {
//                 // Broadcast 4 elements from A (one for each row)
//                 float a0 = A[(i + 0) * K + k];
//                 float a1 = A[(i + 1) * K + k];
//                 float a2 = A[(i + 2) * K + k];
//                 float a3 = A[(i + 3) * K + k];
//
//                 // Load 4 contiguous elements from B row k
//                 float b0 = B[k * N + (j + 0)];
//                 float b1 = B[k * N + (j + 1)];
//                 float b2 = B[k * N + (j + 2)];
//                 float b3 = B[k * N + (j + 3)];
//
//                 // Outer product accumulation (16 FMAs completely in registers)
//                 c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
//                 c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
//                 c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
//                 c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
//             }
//
//             // Write back to C only ONCE at the end
//             C[(i + 0) * N + (j + 0)] = c00; C[(i + 0) * N + (j + 1)] = c01;
//             C[(i + 0) * N + (j + 2)] = c02; C[(i + 0) * N + (j + 3)] = c03;
//
//             C[(i + 1) * N + (j + 0)] = c10; C[(i + 1) * N + (j + 1)] = c11;
//             C[(i + 1) * N + (j + 2)] = c12; C[(i + 1) * N + (j + 3)] = c13;
//
//             C[(i + 2) * N + (j + 0)] = c20; C[(i + 2) * N + (j + 1)] = c21;
//             C[(i + 2) * N + (j + 2)] = c22; C[(i + 2) * N + (j + 3)] = c23;
//
//             C[(i + 3) * N + (j + 0)] = c30; C[(i + 3) * N + (j + 1)] = c31;
//             C[(i + 3) * N + (j + 2)] = c32; C[(i + 3) * N + (j + 3)] = c33;
//         }
//     }
// }
//
//
// void gemm_ikj(const float* A, const float* B, float* C, int M, int N, int K) {
//     std::fill(C, C + M * N, 0.0f);
//     for (int i = 0; i < M; ++i) {
//         for (int k = 0; k < K; ++k) {
//             float r = A[i * K + k];
//             for (int j = 0; j < N; ++j) {
//                 C[i * N + j] += r * B[k * N + j];
//             }
//         }
//     }
// }
//
// int main() {
//     constexpr   int M = 128, K = 784, N = 256, ITERATIONS = 20;
//     constexpr double GFLOPS_TOTAL = (2.0 * M * N * K * ITERATIONS) / 1e9;
//     std::vector<float> A(M * K);
//     std::vector<float> B(K * N);
//     std::vector<float> C(M * N, 0.0f);
//     std::mt19937 gen(1337);
//     std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
//     for (auto& v : A) v = dist(gen);
//     for (auto& v : B) v = dist(gen);
//     gemm_neon_8x4(A.data(), B.data(), C.data(), M, N, K);
//     escape(C.data());
//
//     auto start = std::chrono::steady_clock::now();
//     for (int it = 0; it < ITERATIONS; ++it) {
//         gemm_neon_8x4(A.data(), B.data(), C.data(), M, N, K);
//         escape(C.data());
//     }
//     auto end = std::chrono::steady_clock::now();
//
//     std::chrono::duration<double, std::milli> elapsed = end - start;
//     double avg_ms = elapsed.count() / ITERATIONS;
//     double gflops = GFLOPS_TOTAL / (elapsed.count() / 1000.0);
//
//     std::cout << "Baseline i-j-k Runtime: " << avg_ms << " ms per pass\n";
//     std::cout << "Throughput:             " << gflops << " GFLOP/s\n";
//
//     return 0;
// }
