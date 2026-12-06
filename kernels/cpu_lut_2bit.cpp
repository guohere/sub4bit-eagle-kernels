/*
 * Minimal C++17 Bit-Serial g=4 LUT Micro-Kernel for Sub-4-Bit (2-bit & Ternary) CPU GEMV.
 *
 * Implements the core T-MAC (EuroSys 2025, arXiv:2407.00088) algorithm:
 *   1. Decomposes 2-bit weights q in {0,1,2,3} into 2 bit-planes: q = b0 + 2*b1.
 *   2. Groups g = 4 consecutive activations (a0, a1, a2, a3) into a 16-entry int8 LUT
 *      quantized with a per-K-group scale s_a (Table Quantization), fitting in a single
 *      128-bit SIMD register.
 *   3. Executes 32 output rows x 4 K-elements = 128 1-bit MACs per single AVX2 PSHUFB
 *      (_mm256_shuffle_epi8) or two ARM NEON TBL (vqtbl1q_s8) instructions, with ZERO
 *      floating-point multiplications in the inner loop.
 *   4. Accumulates acc = sum(LUT(b0) + 2*LUT(b1)) in int16 across each K-group (safe from
 *      overflow for group_size <= 256), then applies per-group scale/zero FMA once per group.
 *
 * Build shared library (Linux/Colab):
 *   g++ -O3 -march=native -fopenmp -shared -fPIC kernels/cpu_lut_2bit.cpp -o kernels/libcpu_lut_2bit.so
 * Build shared library (Windows MinGW):
 *   g++ -O3 -march=native -fopenmp -shared kernels/cpu_lut_2bit.cpp -o kernels/libcpu_lut_2bit.dll
 * Build standalone CLI benchmark:
 *   g++ -O3 -march=native -fopenmp -DBUILD_CLI kernels/cpu_lut_2bit.cpp -o cpu_lut_bench
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define EXPORT_API __declspec(dllexport)
#else
#define EXPORT_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int N_TILE = 32;

inline int8_t clamp_i8(float v) {
    int iv = static_cast<int>(std::lrintf(v));
    if (iv > 127) return 127;
    if (iv < -127) return -127;
    return static_cast<int8_t>(iv);
}

/*
 * Precompute 16-entry int8 LUTs for every 4-element K-subblock in a vector x[0..K_pad-1].
 * Cost: O(K), amortized over all N output rows.
 */
void build_activation_luts(
    const float* x,
    int K,
    int K_pad,
    int group_size,
    std::vector<int8_t>& luts,      // [num_groups * (group_size / 4) * 16]
    std::vector<float>& lut_scales, // [num_groups]
    std::vector<float>& group_sums  // [num_groups]
) {
    const int num_groups = K_pad / group_size;
    const int subblocks = group_size / 4;
    luts.resize(static_cast<size_t>(num_groups) * subblocks * 16);
    lut_scales.resize(num_groups);
    group_sums.resize(num_groups);

    for (int g = 0; g < num_groups; ++g) {
        const int k_base = g * group_size;
        float max_abs_sum = 0.0f;
        float g_sum = 0.0f;

        for (int sb = 0; sb < subblocks; ++sb) {
            const int k0 = k_base + sb * 4;
            const float a0 = (k0 + 0 < K) ? x[k0 + 0] : 0.0f;
            const float a1 = (k0 + 1 < K) ? x[k0 + 1] : 0.0f;
            const float a2 = (k0 + 2 < K) ? x[k0 + 2] : 0.0f;
            const float a3 = (k0 + 3 < K) ? x[k0 + 3] : 0.0f;
            g_sum += (a0 + a1 + a2 + a3);
            const float sb_max = std::fabs(a0) + std::fabs(a1) + std::fabs(a2) + std::fabs(a3);
            if (sb_max > max_abs_sum) max_abs_sum = sb_max;
        }

        group_sums[g] = g_sum;
        const float s_a = (max_abs_sum > 1e-12f) ? (max_abs_sum / 127.0f) : 0.0f;
        const float inv_sa = (max_abs_sum > 1e-12f) ? (127.0f / max_abs_sum) : 0.0f;
        lut_scales[g] = s_a;

        for (int sb = 0; sb < subblocks; ++sb) {
            const int k0 = k_base + sb * 4;
            const float a0 = (k0 + 0 < K) ? x[k0 + 0] : 0.0f;
            const float a1 = (k0 + 1 < K) ? x[k0 + 1] : 0.0f;
            const float a2 = (k0 + 2 < K) ? x[k0 + 2] : 0.0f;
            const float a3 = (k0 + 3 < K) ? x[k0 + 3] : 0.0f;

            int8_t* dst = &luts[(static_cast<size_t>(g) * subblocks + sb) * 16];
            // 16 partial sums indexed by 4-bit nibble (b3<<3 | b2<<2 | b1<<1 | b0)
            float t[16];
            t[0] = 0.0f;
            t[1] = a0;
            t[2] = a1;
            t[3] = a0 + a1;
            t[4] = a2;
            t[5] = a2 + a0;
            t[6] = a2 + a1;
            t[7] = a2 + a0 + a1;
            for (int i = 0; i < 8; ++i) {
                t[8 + i] = t[i] + a3;
            }
            for (int i = 0; i < 16; ++i) {
                dst[i] = clamp_i8(t[i] * inv_sa);
            }
        }
    }
}

void gemv_tile_dispatch(
    const uint8_t* tile_q,      // [num_groups, subblocks, 2, 16]
    const float* tile_scales,   // [num_groups, 32]
    const float* tile_zeros,    // [num_groups, 32]
    const int8_t* luts,         // [num_groups, subblocks, 16]
    const float* lut_scales,    // [num_groups]
    const float* group_sums,    // [num_groups]
    float* out_tile,            // [32]
    int num_groups,
    int subblocks
) {
#if defined(__AVX2__)
    __m256 out0 = _mm256_setzero_ps();
    __m256 out1 = _mm256_setzero_ps();
    __m256 out2 = _mm256_setzero_ps();
    __m256 out3 = _mm256_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    const size_t group_q_stride = static_cast<size_t>(subblocks) * 32;

    for (int g = 0; g < num_groups; ++g) {
        __m256i acc_lo16 = _mm256_setzero_si256(); // int16 x 16 for rows 0..15
        __m256i acc_hi16 = _mm256_setzero_si256(); // int16 x 16 for rows 16..31

        const uint8_t* gq = tile_q + static_cast<size_t>(g) * group_q_stride;
        const int8_t* glut = luts + static_cast<size_t>(g) * subblocks * 16;

        for (int sb = 0; sb < subblocks; ++sb) {
            // Broadcast 16-byte LUT into both 128-bit lanes of a 256-bit AVX2 register
            const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(glut + sb * 16));
            const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);

            // Bit-plane 0 (LSB): 16 bytes -> 32 4-bit indices (rows 0..15 in low lane, 16..31 in high lane)
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gq + sb * 32));
            const __m128i idx0_lo = _mm_and_si128(raw0, mask_lo);
            const __m128i idx0_hi = _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo);
            const __m256i idx0 = _mm256_inserti128_si256(_mm256_castsi128_si256(idx0_lo), idx0_hi, 1);
            const __m256i val0 = _mm256_shuffle_epi8(lut256, idx0);

            // Bit-plane 1 (MSB): 16 bytes -> 32 4-bit indices
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gq + sb * 32 + 16));
            const __m128i idx1_lo = _mm_and_si128(raw1, mask_lo);
            const __m128i idx1_hi = _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo);
            const __m256i idx1 = _mm256_inserti128_si256(_mm256_castsi128_si256(idx1_lo), idx1_hi, 1);
            const __m256i val1 = _mm256_shuffle_epi8(lut256, idx1);

            // Widen int8 -> int16 and accumulate val0 + 2 * val1
            const __m256i v0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val0));
            const __m256i v1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val1));
            acc_lo16 = _mm256_add_epi16(acc_lo16, _mm256_add_epi16(v0_lo, _mm256_slli_epi16(v1_lo, 1)));

            const __m256i v0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val0, 1));
            const __m256i v1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val1, 1));
            acc_hi16 = _mm256_add_epi16(acc_hi16, _mm256_add_epi16(v0_hi, _mm256_slli_epi16(v1_hi, 1)));
        }

        // Convert int16 accumulators -> 4 x float32x8 and apply group scale/zero FMA once per group
        const __m256 v_sa = _mm256_set1_ps(lut_scales[g]);
        const __m256 v_suma = _mm256_set1_ps(group_sums[g]);
        const float* sc = tile_scales + static_cast<size_t>(g) * N_TILE;
        const float* zr = tile_zeros + static_cast<size_t>(g) * N_TILE;

        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo16)));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo16, 1)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi16)));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi16, 1)));

        out0 = _mm256_fmadd_ps(_mm256_mul_ps(f0, v_sa), _mm256_loadu_ps(sc + 0),
                               _mm256_fmadd_ps(_mm256_loadu_ps(zr + 0), v_suma, out0));
        out1 = _mm256_fmadd_ps(_mm256_mul_ps(f1, v_sa), _mm256_loadu_ps(sc + 8),
                               _mm256_fmadd_ps(_mm256_loadu_ps(zr + 8), v_suma, out1));
        out2 = _mm256_fmadd_ps(_mm256_mul_ps(f2, v_sa), _mm256_loadu_ps(sc + 16),
                               _mm256_fmadd_ps(_mm256_loadu_ps(zr + 16), v_suma, out2));
        out3 = _mm256_fmadd_ps(_mm256_mul_ps(f3, v_sa), _mm256_loadu_ps(sc + 24),
                               _mm256_fmadd_ps(_mm256_loadu_ps(zr + 24), v_suma, out3));
    }

    _mm256_storeu_ps(out_tile + 0, out0);
    _mm256_storeu_ps(out_tile + 8, out1);
    _mm256_storeu_ps(out_tile + 16, out2);
    _mm256_storeu_ps(out_tile + 24, out3);

#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t out[8];
    for (int i = 0; i < 8; ++i) out[i] = vdupq_n_f32(0.0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const size_t group_q_stride = static_cast<size_t>(subblocks) * 32;

    for (int g = 0; g < num_groups; ++g) {
        int16x8_t acc0 = vdupq_n_s16(0);
        int16x8_t acc1 = vdupq_n_s16(0);
        int16x8_t acc2 = vdupq_n_s16(0);
        int16x8_t acc3 = vdupq_n_s16(0);

        const uint8_t* gq = tile_q + static_cast<size_t>(g) * group_q_stride;
        const int8_t* glut = luts + static_cast<size_t>(g) * subblocks * 16;

        for (int sb = 0; sb < subblocks; ++sb) {
            const int8x16_t lut = vld1q_s8(glut + sb * 16);

            const uint8x16_t raw0 = vld1q_u8(gq + sb * 32);
            const int8x16_t v0_lo = vqtbl1q_s8(lut, vandq_u8(raw0, mask_lo));
            const int8x16_t v0_hi = vqtbl1q_s8(lut, vshrq_n_u8(raw0, 4));

            const uint8x16_t raw1 = vld1q_u8(gq + sb * 32 + 16);
            const int8x16_t v1_lo = vqtbl1q_s8(lut, vandq_u8(raw1, mask_lo));
            const int8x16_t v1_hi = vqtbl1q_s8(lut, vshrq_n_u8(raw1, 4));

            acc0 = vaddq_s16(acc0, vaddq_s16(vmovl_s8(vget_low_s8(v0_lo)), vshlq_n_s16(vmovl_s8(vget_low_s8(v1_lo)), 1)));
            acc1 = vaddq_s16(acc1, vaddq_s16(vmovl_s8(vget_high_s8(v0_lo)), vshlq_n_s16(vmovl_s8(vget_high_s8(v1_lo)), 1)));
            acc2 = vaddq_s16(acc2, vaddq_s16(vmovl_s8(vget_low_s8(v0_hi)), vshlq_n_s16(vmovl_s8(vget_low_s8(v1_hi)), 1)));
            acc3 = vaddq_s16(acc3, vaddq_s16(vmovl_s8(vget_high_s8(v0_hi)), vshlq_n_s16(vmovl_s8(vget_high_s8(v1_hi)), 1)));
        }

        const float32x4_t v_sa = vdupq_n_f32(lut_scales[g]);
        const float32x4_t v_suma = vdupq_n_f32(group_sums[g]);
        const float* sc = tile_scales + static_cast<size_t>(g) * N_TILE;
        const float* zr = tile_zeros + static_cast<size_t>(g) * N_TILE;

        int16x8_t accs[4] = {acc0, acc1, acc2, acc3};
        for (int b = 0; b < 4; ++b) {
            float32x4_t f_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(accs[b])));
            float32x4_t f_hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(accs[b])));
            out[2 * b + 0] = vfmaq_f32(vfmaq_f32(out[2 * b + 0], vld1q_f32(zr + 8 * b + 0), v_suma),
                                       vmulq_f32(f_lo, v_sa), vld1q_f32(sc + 8 * b + 0));
            out[2 * b + 1] = vfmaq_f32(vfmaq_f32(out[2 * b + 1], vld1q_f32(zr + 8 * b + 4), v_suma),
                                       vmulq_f32(f_hi, v_sa), vld1q_f32(sc + 8 * b + 4));
        }
    }

    for (int i = 0; i < 8; ++i) vst1q_f32(out_tile + 4 * i, out[i]);

#else
    // Portable scalar fallback (identical math)
    float out[N_TILE];
    std::memset(out, 0, sizeof(out));
    const size_t group_q_stride = static_cast<size_t>(subblocks) * 32;

    for (int g = 0; g < num_groups; ++g) {
        int32_t acc[N_TILE];
        std::memset(acc, 0, sizeof(acc));
        const uint8_t* gq = tile_q + static_cast<size_t>(g) * group_q_stride;
        const int8_t* glut = luts + static_cast<size_t>(g) * subblocks * 16;

        for (int sb = 0; sb < subblocks; ++sb) {
            const int8_t* lut = glut + sb * 16;
            const uint8_t* p0 = gq + sb * 32;
            const uint8_t* p1 = p0 + 16;
            for (int r = 0; r < 16; ++r) {
                acc[r]      += static_cast<int32_t>(lut[p0[r] & 0x0F]) + 2 * static_cast<int32_t>(lut[p1[r] & 0x0F]);
                acc[r + 16] += static_cast<int32_t>(lut[(p0[r] >> 4) & 0x0F]) + 2 * static_cast<int32_t>(lut[(p1[r] >> 4) & 0x0F]);
            }
        }

        const float sa = lut_scales[g];
        const float suma = group_sums[g];
        const float* sc = tile_scales + static_cast<size_t>(g) * N_TILE;
        const float* zr = tile_zeros + static_cast<size_t>(g) * N_TILE;
        for (int r = 0; r < N_TILE; ++r) {
            out[r] += static_cast<float>(acc[r]) * sa * sc[r] + zr[r] * suma;
        }
    }
    std::memcpy(out_tile, out, sizeof(out));
#endif
}

}  // namespace

extern "C" {

EXPORT_API const char* cpu_lut_get_isa() {
#if defined(__AVX2__)
    return "AVX2";
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return "NEON";
#else
    return "SCALAR";
#endif
}

/*
 * Batched T-MAC Bit-Serial LUT GEMV: Y[M, N] = X[M, K] @ W_2bit^T + bias
 */
EXPORT_API void cpu_lut_gemv_w2(
    const float* x,            // [M, K]
    const uint8_t* bitserial_q,// [num_n_tiles, num_groups, group_size/4, 2, 16]
    const float* scales_tgn,   // [num_n_tiles, num_groups, 32]
    const float* zeros_tgn,    // [num_n_tiles, num_groups, 32]
    const float* bias,         // [N] or nullptr
    float* out,                // [M, N]
    int M,
    int N,
    int N_pad,
    int K,
    int K_pad,
    int group_size
) {
    const int num_n_tiles = N_pad / N_TILE;
    const int num_groups = K_pad / group_size;
    const int subblocks = group_size / 4;
    const size_t tile_q_stride = static_cast<size_t>(num_groups) * subblocks * 32;
    const size_t tile_meta_stride = static_cast<size_t>(num_groups) * N_TILE;

    std::vector<int8_t> luts;
    std::vector<float> lut_scales;
    std::vector<float> group_sums;

    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = out + static_cast<size_t>(m) * N;

        build_activation_luts(xm, K, K_pad, group_size, luts, lut_scales, group_sums);

        #pragma omp parallel for schedule(static)
        for (int t = 0; t < num_n_tiles; ++t) {
            float tile_out[N_TILE];
            gemv_tile_dispatch(
                bitserial_q + static_cast<size_t>(t) * tile_q_stride,
                scales_tgn + static_cast<size_t>(t) * tile_meta_stride,
                zeros_tgn + static_cast<size_t>(t) * tile_meta_stride,
                luts.data(),
                lut_scales.data(),
                group_sums.data(),
                tile_out,
                num_groups,
                subblocks
            );

            const int n_base = t * N_TILE;
            const int n_rem = std::min(N_TILE, N - n_base);
            if (bias != nullptr) {
                for (int r = 0; r < n_rem; ++r) {
                    ym[n_base + r] = tile_out[r] + bias[n_base + r];
                }
            } else {
                std::memcpy(ym + n_base, tile_out, static_cast<size_t>(n_rem) * sizeof(float));
            }
        }
    }
}

/*
 * Naive CPU 2-bit Unpack-then-FMA Baseline ("the unpacking wall").
 * Packed layout: qweight_nk is [N, K_pad / 4] uint8 (4 weights per byte along K).
 */
EXPORT_API void cpu_naive_unpack_gemv_w2(
    const float* x,           // [M, K]
    const uint8_t* qweight_nk,// [N, K_pad / 4]
    const float* scales_ng,   // [N, num_groups]
    const float* zeros_ng,    // [N, num_groups]
    float* out,               // [M, N]
    int M,
    int N,
    int K,
    int K_pad,
    int group_size
) {
    const int num_groups = K_pad / group_size;
    const int k_bytes = K_pad / 4;

    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = out + static_cast<size_t>(m) * N;

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const uint8_t* wrow = qweight_nk + static_cast<size_t>(n) * k_bytes;
            const float* sc = scales_ng + static_cast<size_t>(n) * num_groups;
            const float* zr = zeros_ng + static_cast<size_t>(n) * num_groups;
            float acc = 0.0f;

            for (int g = 0; g < num_groups; ++g) {
                const float s = sc[g];
                const float z = zr[g];
                const int k_start = g * group_size;
                const int b_start = k_start / 4;
                const int b_end = b_start + group_size / 4;
                for (int b = b_start; b < b_end; ++b) {
                    const uint8_t byte = wrow[b];
                    const int k0 = b * 4;
                    if (k0 + 3 < K) {
                        acc += xm[k0 + 0] * (static_cast<float>(byte & 0x3) * s + z);
                        acc += xm[k0 + 1] * (static_cast<float>((byte >> 2) & 0x3) * s + z);
                        acc += xm[k0 + 2] * (static_cast<float>((byte >> 4) & 0x3) * s + z);
                        acc += xm[k0 + 3] * (static_cast<float>((byte >> 6) & 0x3) * s + z);
                    } else {
                        for (int j = 0; j < 4 && (k0 + j) < K; ++j) {
                            const float q = static_cast<float>((byte >> (2 * j)) & 0x3);
                            acc += xm[k0 + j] * (q * s + z);
                        }
                    }
                }
            }
            ym[n] = acc;
        }
    }
}

/*
 * Standard FP32 GEMV Baseline (auto-vectorized by g++ -O3 -march=native).
 */
EXPORT_API void cpu_fp32_gemv(
    const float* x,  // [M, K]
    const float* w,  // [N, K]
    float* out,      // [M, N]
    int M,
    int N,
    int K
) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = out + static_cast<size_t>(m) * N;

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const float* wn = w + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += xm[k] * wn[k];
            }
            ym[n] = acc;
        }
    }
}

}  // extern "C"

#ifdef BUILD_CLI
int main(int argc, char** argv) {
    int N = (argc > 1) ? std::atoi(argv[1]) : 6144;
    int K = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int group_size = (argc > 3) ? std::atoi(argv[3]) : 64;
    int iters = (argc > 4) ? std::atoi(argv[4]) : 200;

    const int N_pad = ((N + N_TILE - 1) / N_TILE) * N_TILE;
    const int K_pad = ((K + group_size - 1) / group_size) * group_size;
    const int num_n_tiles = N_pad / N_TILE;
    const int num_groups = K_pad / group_size;
    const int subblocks = group_size / 4;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qdist(0, 3);

    std::vector<float> x(K);
    for (auto& v : x) v = dist(rng);

    std::vector<uint8_t> q_nk(static_cast<size_t>(N_pad) * K_pad, 0);
    std::vector<float> scales_ng(static_cast<size_t>(N_pad) * num_groups, 0.0f);
    std::vector<float> zeros_ng(static_cast<size_t>(N_pad) * num_groups, 0.0f);
    std::vector<float> w_fp32(static_cast<size_t>(N) * K, 0.0f);
    std::vector<uint8_t> qweight_nk(static_cast<size_t>(N) * (K_pad / 4), 0);

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < num_groups; ++g) {
            float s = 0.02f + 0.01f * std::fabs(dist(rng));
            float z = -1.5f * s;
            scales_ng[static_cast<size_t>(n) * num_groups + g] = s;
            zeros_ng[static_cast<size_t>(n) * num_groups + g] = z;
            for (int j = 0; j < group_size; ++j) {
                int k = g * group_size + j;
                uint8_t q = static_cast<uint8_t>(qdist(rng));
                q_nk[static_cast<size_t>(n) * K_pad + k] = q;
                if (k < K) {
                    w_fp32[static_cast<size_t>(n) * K + k] = static_cast<float>(q) * s + z;
                }
            }
            for (int b = 0; b < subblocks; ++b) {
                int k0 = g * group_size + b * 4;
                uint8_t byte = (q_nk[static_cast<size_t>(n) * K_pad + k0 + 0] & 0x3)
                             | ((q_nk[static_cast<size_t>(n) * K_pad + k0 + 1] & 0x3) << 2)
                             | ((q_nk[static_cast<size_t>(n) * K_pad + k0 + 2] & 0x3) << 4)
                             | ((q_nk[static_cast<size_t>(n) * K_pad + k0 + 3] & 0x3) << 6);
                qweight_nk[static_cast<size_t>(n) * (K_pad / 4) + (k0 / 4)] = byte;
            }
        }
    }

    // Repack into bit-serial LUT format
    std::vector<uint8_t> bitserial_q(static_cast<size_t>(num_n_tiles) * num_groups * subblocks * 32, 0);
    std::vector<float> scales_tgn(static_cast<size_t>(num_n_tiles) * num_groups * N_TILE, 0.0f);
    std::vector<float> zeros_tgn(static_cast<size_t>(num_n_tiles) * num_groups * N_TILE, 0.0f);

    for (int t = 0; t < num_n_tiles; ++t) {
        for (int g = 0; g < num_groups; ++g) {
            for (int r = 0; r < N_TILE; ++r) {
                int n = t * N_TILE + r;
                scales_tgn[(static_cast<size_t>(t) * num_groups + g) * N_TILE + r] = scales_ng[static_cast<size_t>(n) * num_groups + g];
                zeros_tgn[(static_cast<size_t>(t) * num_groups + g) * N_TILE + r] = zeros_ng[static_cast<size_t>(n) * num_groups + g];
            }
            for (int sb = 0; sb < subblocks; ++sb) {
                uint8_t* dst = &bitserial_q[((static_cast<size_t>(t) * num_groups + g) * subblocks + sb) * 32];
                for (int r = 0; r < 16; ++r) {
                    int n_lo = t * N_TILE + r;
                    int n_hi = t * N_TILE + r + 16;
                    uint8_t nib0_lo = 0, nib1_lo = 0, nib0_hi = 0, nib1_hi = 0;
                    for (int j = 0; j < 4; ++j) {
                        int k = g * group_size + sb * 4 + j;
                        uint8_t ql = q_nk[static_cast<size_t>(n_lo) * K_pad + k];
                        uint8_t qh = q_nk[static_cast<size_t>(n_hi) * K_pad + k];
                        nib0_lo |= (ql & 1) << j;
                        nib1_lo |= ((ql >> 1) & 1) << j;
                        nib0_hi |= (qh & 1) << j;
                        nib1_hi |= ((qh >> 1) & 1) << j;
                    }
                    dst[r]      = nib0_lo | (nib0_hi << 4);
                    dst[16 + r] = nib1_lo | (nib1_hi << 4);
                }
            }
        }
    }

    std::vector<float> out_lut(N), out_naive(N), out_fp32(N);
    cpu_lut_gemv_w2(x.data(), bitserial_q.data(), scales_tgn.data(), zeros_tgn.data(), nullptr, out_lut.data(), 1, N, N_pad, K, K_pad, group_size);
    cpu_naive_unpack_gemv_w2(x.data(), qweight_nk.data(), scales_ng.data(), zeros_ng.data(), out_naive.data(), 1, N, K, K_pad, group_size);
    cpu_fp32_gemv(x.data(), w_fp32.data(), out_fp32.data(), 1, N, K);

    // Check cosine similarity & max abs error
    double dot = 0.0, n_lut = 0.0, n_ref = 0.0, max_err = 0.0;
    for (int n = 0; n < N; ++n) {
        dot += static_cast<double>(out_lut[n]) * out_fp32[n];
        n_lut += static_cast<double>(out_lut[n]) * out_lut[n];
        n_ref += static_cast<double>(out_fp32[n]) * out_fp32[n];
        max_err = std::max(max_err, std::fabs(static_cast<double>(out_lut[n]) - out_fp32[n]));
    }
    double cos_sim = dot / (std::sqrt(n_lut) * std::sqrt(n_ref) + 1e-12);

    auto bench = [&](auto&& fn) {
        for (int i = 0; i < 10; ++i) fn();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    double ms_lut = bench([&]() {
        cpu_lut_gemv_w2(x.data(), bitserial_q.data(), scales_tgn.data(), zeros_tgn.data(), nullptr, out_lut.data(), 1, N, N_pad, K, K_pad, group_size);
    });
    double ms_naive = bench([&]() {
        cpu_naive_unpack_gemv_w2(x.data(), qweight_nk.data(), scales_ng.data(), zeros_ng.data(), out_naive.data(), 1, N, K, K_pad, group_size);
    });
    double ms_fp32 = bench([&]() {
        cpu_fp32_gemv(x.data(), w_fp32.data(), out_fp32.data(), 1, N, K);
    });

    double w2_bytes = static_cast<double>(bitserial_q.size()) + (scales_tgn.size() + zeros_tgn.size()) * 4.0;
    double fp32_bytes = static_cast<double>(w_fp32.size()) * 4.0;

    std::printf("ISA: %s | Shape: M=1, N=%d, K=%d, G=%d | Iters: %d\n", cpu_lut_get_isa(), N, K, group_size, iters);
    std::printf("Accuracy vs FP32 ref: cosine_sim=%.6f, max_abs_err=%.5f\n", cos_sim, max_err);
    std::printf("  Bit-Serial LUT (2-bit): %7.3f ms | Eff BW: %6.2f GB/s | vs FP32: %.2fx | vs Naive Unpack: %.2fx\n",
                ms_lut, (w2_bytes / 1e9) / (ms_lut / 1e3), ms_fp32 / ms_lut, ms_naive / ms_lut);
    std::printf("  Naive Unpack   (2-bit): %7.3f ms | Eff BW: %6.2f GB/s\n",
                ms_naive, (w2_bytes / 1e9) / (ms_naive / 1e3));
    std::printf("  FP32 GEMV      (32-bit):%7.3f ms | Eff BW: %6.2f GB/s\n",
                ms_fp32, (fp32_bytes / 1e9) / (ms_fp32 / 1e3));
    return 0;
}
#endif
