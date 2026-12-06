/*
 * Minimal C++17 Multi-Bit (1/2/3/4-Bit) Bit-Serial g=4 LUT Micro-Kernel for CPU GEMV & GEMM.
 *
 * Implements the core T-MAC (EuroSys 2025, arXiv:2407.00088) bit-serial lookup table algorithm:
 *   1. Decomposes b-bit weights (b in {1, 2, 3, 4}, including BitNet ternary at b=2) into b
 *      bit-planes: q = sum_{p=0}^{b-1} 2^p * b_p.
 *   2. Groups g = 4 consecutive activations (a0, a1, a2, a3) into a 16-entry int8 LUT
 *      quantized with a per-K-group scale s_a (Table Quantization), fitting in a single
 *      128-bit SIMD register.
 *   3. Executes 32 output rows x 4 K-elements = 128 1-bit MACs per single AVX2 VPSHUFB
 *      (_mm256_shuffle_epi8) or two ARM NEON TBL (vqtbl1q_s8) instructions, with ZERO
 *      floating-point multiplications in the inner loop.
 *   4. Weight-Stationary Batched Execution (M > 1): streams each packed weight tile ONCE per
 *      micro-batch of up to 4 tokens while looking up L1-resident activation LUTs, capturing
 *      the true CPU memory-bound -> compute-bound crossover for speculative verification.
 *
 * Build shared library (Linux/Colab):
 *   g++ -O3 -std=c++17 -march=native -fopenmp -shared -fPIC kernels/cpu_lut_2bit.cpp -o kernels/libcpu_lut_2bit.so
 * Build standalone CLI benchmark:
 *   g++ -O3 -std=c++17 -march=native -fopenmp -DBUILD_CLI kernels/cpu_lut_2bit.cpp -o cpu_lut_bench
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
 * Precompute 16-entry int8 LUTs for every 4-element K-subblock of a vector x[0..K-1].
 * Cost: O(K), amortized over all N output rows.
 */
void build_activation_luts(
    const float* x,
    int K,
    int K_pad,
    int group_size,
    int8_t* luts,       // [num_groups * (group_size / 4) * 16]
    float* lut_scales,  // [num_groups]
    float* group_sums   // [num_groups]
) {
    const int num_groups = K_pad / group_size;
    const int subblocks = group_size / 4;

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

/*
 * Weight-stationary tile micro-kernel for NBITS in {1, 2, 3, 4} and micro-batch MB in {1..4}.
 * Streams `tile_q` ONCE per MB tokens while reusing L1-resident activation LUTs.
 * Splits bit-planes into lo-pair (p0 + 2*p1) and hi-pair (p2 + 2*p3) in int16, then merges
 * in int32 per group so group_size up to 256 never overflows int16 even at 4-bit.
 */
template <int NBITS>
void gemm_tile_nbit(
    const uint8_t* tile_q,      // [num_groups, subblocks, NBITS, 16]
    const float* tile_scales,   // [num_groups, 32]
    const float* tile_zeros,    // [num_groups, 32]
    const int8_t* luts_base,    // [MB, num_groups, subblocks, 16]
    const float* sa_base,       // [MB, num_groups]
    const float* suma_base,     // [MB, num_groups]
    float* out_tiles,           // [MB, 32]
    int MB,
    int num_groups,
    int subblocks
) {
    const size_t sb_bytes = static_cast<size_t>(NBITS) * 16;
    const size_t group_q_stride = static_cast<size_t>(subblocks) * sb_bytes;
    const size_t lut_m_stride = static_cast<size_t>(num_groups) * subblocks * 16;

#if defined(__AVX2__)
    __m256 out0[4], out1[4], out2[4], out3[4];
    for (int m = 0; m < MB; ++m) {
        out0[m] = _mm256_setzero_ps();
        out1[m] = _mm256_setzero_ps();
        out2[m] = _mm256_setzero_ps();
        out3[m] = _mm256_setzero_ps();
    }
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int g = 0; g < num_groups; ++g) {
        __m256i acc_lo0[4], acc_lo1[4]; // int16x16 for bit-planes 0..1 (rows 0..15, 16..31)
        __m256i acc_hi0[4], acc_hi1[4]; // int16x16 for bit-planes 2..3 (used only if NBITS >= 3)
        for (int m = 0; m < MB; ++m) {
            acc_lo0[m] = _mm256_setzero_si256();
            acc_lo1[m] = _mm256_setzero_si256();
            if constexpr (NBITS >= 3) {
                acc_hi0[m] = _mm256_setzero_si256();
                acc_hi1[m] = _mm256_setzero_si256();
            }
        }

        const uint8_t* gq = tile_q + static_cast<size_t>(g) * group_q_stride;

        for (int sb = 0; sb < subblocks; ++sb) {
            const uint8_t* pq = gq + static_cast<size_t>(sb) * sb_bytes;

            // Unpack 4-bit nibble indices ONCE for all MB tokens (weight-stationary!)
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pq));
            const __m256i idx0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_and_si128(raw0, mask_lo)),
                _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), 1);

            __m256i idx1, idx2, idx3;
            if constexpr (NBITS >= 2) {
                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pq + 16));
                idx1 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw1, mask_lo)),
                    _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo), 1);
            }
            if constexpr (NBITS >= 3) {
                const __m128i raw2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pq + 32));
                idx2 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw2, mask_lo)),
                    _mm_and_si128(_mm_srli_epi16(raw2, 4), mask_lo), 1);
            }
            if constexpr (NBITS >= 4) {
                const __m128i raw3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pq + 48));
                idx3 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw3, mask_lo)),
                    _mm_and_si128(_mm_srli_epi16(raw3, 4), mask_lo), 1);
            }

            const size_t lut_off = (static_cast<size_t>(g) * subblocks + sb) * 16;
            for (int m = 0; m < MB; ++m) {
                const __m128i lut128 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(luts_base + m * lut_m_stride + lut_off));
                const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);

                const __m256i val0 = _mm256_shuffle_epi8(lut256, idx0);
                __m256i v0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val0));
                __m256i v0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val0, 1));

                if constexpr (NBITS >= 2) {
                    const __m256i val1 = _mm256_shuffle_epi8(lut256, idx1);
                    const __m256i v1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val1));
                    const __m256i v1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val1, 1));
                    v0_lo = _mm256_add_epi16(v0_lo, _mm256_slli_epi16(v1_lo, 1));
                    v0_hi = _mm256_add_epi16(v0_hi, _mm256_slli_epi16(v1_hi, 1));
                }
                acc_lo0[m] = _mm256_add_epi16(acc_lo0[m], v0_lo);
                acc_lo1[m] = _mm256_add_epi16(acc_lo1[m], v0_hi);

                if constexpr (NBITS >= 3) {
                    const __m256i val2 = _mm256_shuffle_epi8(lut256, idx2);
                    __m256i v2_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val2));
                    __m256i v2_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val2, 1));
                    if constexpr (NBITS >= 4) {
                        const __m256i val3 = _mm256_shuffle_epi8(lut256, idx3);
                        const __m256i v3_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val3));
                        const __m256i v3_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val3, 1));
                        v2_lo = _mm256_add_epi16(v2_lo, _mm256_slli_epi16(v3_lo, 1));
                        v2_hi = _mm256_add_epi16(v2_hi, _mm256_slli_epi16(v3_hi, 1));
                    }
                    acc_hi0[m] = _mm256_add_epi16(acc_hi0[m], v2_lo);
                    acc_hi1[m] = _mm256_add_epi16(acc_hi1[m], v2_hi);
                }
            }
        }

        const float* sc = tile_scales + static_cast<size_t>(g) * N_TILE;
        const float* zr = tile_zeros + static_cast<size_t>(g) * N_TILE;
        const __m256 sc0 = _mm256_loadu_ps(sc + 0);
        const __m256 sc1 = _mm256_loadu_ps(sc + 8);
        const __m256 sc2 = _mm256_loadu_ps(sc + 16);
        const __m256 sc3 = _mm256_loadu_ps(sc + 24);
        const __m256 zr0 = _mm256_loadu_ps(zr + 0);
        const __m256 zr1 = _mm256_loadu_ps(zr + 8);
        const __m256 zr2 = _mm256_loadu_ps(zr + 16);
        const __m256 zr3 = _mm256_loadu_ps(zr + 24);

        for (int m = 0; m < MB; ++m) {
            const __m256 v_sa = _mm256_set1_ps(sa_base[m * num_groups + g]);
            const __m256 v_suma = _mm256_set1_ps(suma_base[m * num_groups + g]);

            __m256i i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo0[m]));
            __m256i i1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo0[m], 1));
            __m256i i2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo1[m]));
            __m256i i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo1[m], 1));

            if constexpr (NBITS >= 3) {
                i0 = _mm256_add_epi32(i0, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi0[m])), 2));
                i1 = _mm256_add_epi32(i1, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi0[m], 1)), 2));
                i2 = _mm256_add_epi32(i2, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi1[m])), 2));
                i3 = _mm256_add_epi32(i3, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi1[m], 1)), 2));
            }

            out0[m] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i0), v_sa), sc0, _mm256_fmadd_ps(zr0, v_suma, out0[m]));
            out1[m] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i1), v_sa), sc1, _mm256_fmadd_ps(zr1, v_suma, out1[m]));
            out2[m] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i2), v_sa), sc2, _mm256_fmadd_ps(zr2, v_suma, out2[m]));
            out3[m] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i3), v_sa), sc3, _mm256_fmadd_ps(zr3, v_suma, out3[m]));
        }
    }

    for (int m = 0; m < MB; ++m) {
        float* dst = out_tiles + m * N_TILE;
        _mm256_storeu_ps(dst + 0, out0[m]);
        _mm256_storeu_ps(dst + 8, out1[m]);
        _mm256_storeu_ps(dst + 16, out2[m]);
        _mm256_storeu_ps(dst + 24, out3[m]);
    }

#elif defined(__ARM_NEON) || defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t out[4][8];
    for (int m = 0; m < MB; ++m)
        for (int i = 0; i < 8; ++i) out[m][i] = vdupq_n_f32(0.0f);

    for (int g = 0; g < num_groups; ++g) {
        int16x8_t acc_lo[4][4], acc_hi[4][4];
        for (int m = 0; m < MB; ++m) {
            for (int b = 0; b < 4; ++b) {
                acc_lo[m][b] = vdupq_n_s16(0);
                if constexpr (NBITS >= 3) acc_hi[m][b] = vdupq_n_s16(0);
            }
        }

        const uint8_t* gq = tile_q + static_cast<size_t>(g) * group_q_stride;
        for (int sb = 0; sb < subblocks; ++sb) {
            const uint8_t* pq = gq + static_cast<size_t>(sb) * sb_bytes;
            const uint8x16_t raw0 = vld1q_u8(pq);
            const uint8x16_t idx0_lo = vandq_u8(raw0, mask_lo);
            const uint8x16_t idx0_hi = vshrq_n_u8(raw0, 4);

            uint8x16_t idx1_lo, idx1_hi, idx2_lo, idx2_hi, idx3_lo, idx3_hi;
            if constexpr (NBITS >= 2) {
                const uint8x16_t raw1 = vld1q_u8(pq + 16);
                idx1_lo = vandq_u8(raw1, mask_lo);
                idx1_hi = vshrq_n_u8(raw1, 4);
            }
            if constexpr (NBITS >= 3) {
                const uint8x16_t raw2 = vld1q_u8(pq + 32);
                idx2_lo = vandq_u8(raw2, mask_lo);
                idx2_hi = vshrq_n_u8(raw2, 4);
            }
            if constexpr (NBITS >= 4) {
                const uint8x16_t raw3 = vld1q_u8(pq + 48);
                idx3_lo = vandq_u8(raw3, mask_lo);
                idx3_hi = vshrq_n_u8(raw3, 4);
            }

            const size_t lut_off = (static_cast<size_t>(g) * subblocks + sb) * 16;
            for (int m = 0; m < MB; ++m) {
                const int8x16_t lut = vld1q_s8(luts_base + m * lut_m_stride + lut_off);
                const int8x16_t v0_lo = vqtbl1q_s8(lut, idx0_lo);
                const int8x16_t v0_hi = vqtbl1q_s8(lut, idx0_hi);

                int16x8_t t0 = vmovl_s8(vget_low_s8(v0_lo));
                int16x8_t t1 = vmovl_s8(vget_high_s8(v0_lo));
                int16x8_t t2 = vmovl_s8(vget_low_s8(v0_hi));
                int16x8_t t3 = vmovl_s8(vget_high_s8(v0_hi));

                if constexpr (NBITS >= 2) {
                    const int8x16_t v1_lo = vqtbl1q_s8(lut, idx1_lo);
                    const int8x16_t v1_hi = vqtbl1q_s8(lut, idx1_hi);
                    t0 = vaddq_s16(t0, vshlq_n_s16(vmovl_s8(vget_low_s8(v1_lo)), 1));
                    t1 = vaddq_s16(t1, vshlq_n_s16(vmovl_s8(vget_high_s8(v1_lo)), 1));
                    t2 = vaddq_s16(t2, vshlq_n_s16(vmovl_s8(vget_low_s8(v1_hi)), 1));
                    t3 = vaddq_s16(t3, vshlq_n_s16(vmovl_s8(vget_high_s8(v1_hi)), 1));
                }
                acc_lo[m][0] = vaddq_s16(acc_lo[m][0], t0);
                acc_lo[m][1] = vaddq_s16(acc_lo[m][1], t1);
                acc_lo[m][2] = vaddq_s16(acc_lo[m][2], t2);
                acc_lo[m][3] = vaddq_s16(acc_lo[m][3], t3);

                if constexpr (NBITS >= 3) {
                    const int8x16_t v2_lo = vqtbl1q_s8(lut, idx2_lo);
                    const int8x16_t v2_hi = vqtbl1q_s8(lut, idx2_hi);
                    int16x8_t h0 = vmovl_s8(vget_low_s8(v2_lo));
                    int16x8_t h1 = vmovl_s8(vget_high_s8(v2_lo));
                    int16x8_t h2 = vmovl_s8(vget_low_s8(v2_hi));
                    int16x8_t h3 = vmovl_s8(vget_high_s8(v2_hi));
                    if constexpr (NBITS >= 4) {
                        const int8x16_t v3_lo = vqtbl1q_s8(lut, idx3_lo);
                        const int8x16_t v3_hi = vqtbl1q_s8(lut, idx3_hi);
                        h0 = vaddq_s16(h0, vshlq_n_s16(vmovl_s8(vget_low_s8(v3_lo)), 1));
                        h1 = vaddq_s16(h1, vshlq_n_s16(vmovl_s8(vget_high_s8(v3_lo)), 1));
                        h2 = vaddq_s16(h2, vshlq_n_s16(vmovl_s8(vget_low_s8(v3_hi)), 1));
                        h3 = vaddq_s16(h3, vshlq_n_s16(vmovl_s8(vget_high_s8(v3_hi)), 1));
                    }
                    acc_hi[m][0] = vaddq_s16(acc_hi[m][0], h0);
                    acc_hi[m][1] = vaddq_s16(acc_hi[m][1], h1);
                    acc_hi[m][2] = vaddq_s16(acc_hi[m][2], h2);
                    acc_hi[m][3] = vaddq_s16(acc_hi[m][3], h3);
                }
            }
        }

        const float* sc = tile_scales + static_cast<size_t>(g) * N_TILE;
        const float* zr = tile_zeros + static_cast<size_t>(g) * N_TILE;
        for (int m = 0; m < MB; ++m) {
            const float32x4_t v_sa = vdupq_n_f32(sa_base[m * num_groups + g]);
            const float32x4_t v_suma = vdupq_n_f32(suma_base[m * num_groups + g]);
            for (int b = 0; b < 4; ++b) {
                int32x4_t ilo = vmovl_s16(vget_low_s16(acc_lo[m][b]));
                int32x4_t ihi = vmovl_s16(vget_high_s16(acc_lo[m][b]));
                if constexpr (NBITS >= 3) {
                    ilo = vaddq_s32(ilo, vshlq_n_s32(vmovl_s16(vget_low_s16(acc_hi[m][b])), 2));
                    ihi = vaddq_s32(ihi, vshlq_n_s32(vmovl_s16(vget_high_s16(acc_hi[m][b])), 2));
                }
                out[m][2 * b + 0] = vfmaq_f32(vfmaq_f32(out[m][2 * b + 0], vld1q_f32(zr + 8 * b + 0), v_suma),
                                              vmulq_f32(vcvtq_f32_s32(ilo), v_sa), vld1q_f32(sc + 8 * b + 0));
                out[m][2 * b + 1] = vfmaq_f32(vfmaq_f32(out[m][2 * b + 1], vld1q_f32(zr + 8 * b + 4), v_suma),
                                              vmulq_f32(vcvtq_f32_s32(ihi), v_sa), vld1q_f32(sc + 8 * b + 4));
            }
        }
    }

    for (int m = 0; m < MB; ++m)
        for (int i = 0; i < 8; ++i) vst1q_f32(out_tiles + m * N_TILE + 4 * i, out[m][i]);

#else
    std::memset(out_tiles, 0, static_cast<size_t>(MB) * N_TILE * sizeof(float));
    for (int g = 0; g < num_groups; ++g) {
        int32_t acc[4][N_TILE];
        std::memset(acc, 0, sizeof(acc));
        const uint8_t* gq = tile_q + static_cast<size_t>(g) * group_q_stride;

        for (int sb = 0; sb < subblocks; ++sb) {
            const uint8_t* pq = gq + static_cast<size_t>(sb) * sb_bytes;
            const size_t lut_off = (static_cast<size_t>(g) * subblocks + sb) * 16;
            for (int m = 0; m < MB; ++m) {
                const int8_t* lut = luts_base + m * lut_m_stride + lut_off;
                for (int p = 0; p < NBITS; ++p) {
                    const uint8_t* pp = pq + p * 16;
                    const int32_t weight_pow = 1 << p;
                    for (int r = 0; r < 16; ++r) {
                        acc[m][r]      += weight_pow * static_cast<int32_t>(lut[pp[r] & 0x0F]);
                        acc[m][r + 16] += weight_pow * static_cast<int32_t>(lut[(pp[r] >> 4) & 0x0F]);
                    }
                }
            }
        }

        const float* sc = tile_scales + static_cast<size_t>(g) * N_TILE;
        const float* zr = tile_zeros + static_cast<size_t>(g) * N_TILE;
        for (int m = 0; m < MB; ++m) {
            const float sa = sa_base[m * num_groups + g];
            const float suma = suma_base[m * num_groups + g];
            float* dst = out_tiles + m * N_TILE;
            for (int r = 0; r < N_TILE; ++r) {
                dst[r] += static_cast<float>(acc[m][r]) * sa * sc[r] + zr[r] * suma;
            }
        }
    }
#endif
}

template <int NBITS>
void run_lut_gemm_nbit(
    const float* x,
    const uint8_t* bitserial_q,
    const float* scales_tgn,
    const float* zeros_tgn,
    const float* bias,
    float* out,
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
    const size_t tile_q_stride = static_cast<size_t>(num_groups) * subblocks * NBITS * 16;
    const size_t tile_meta_stride = static_cast<size_t>(num_groups) * N_TILE;
    const size_t lut_m_stride = static_cast<size_t>(num_groups) * subblocks * 16;

    // Precompute activation LUTs for all M tokens once (O(M * K))
    std::vector<int8_t> all_luts(static_cast<size_t>(M) * lut_m_stride);
    std::vector<float> all_sa(static_cast<size_t>(M) * num_groups);
    std::vector<float> all_suma(static_cast<size_t>(M) * num_groups);

    for (int m = 0; m < M; ++m) {
        build_activation_luts(
            x + static_cast<size_t>(m) * K,
            K,
            K_pad,
            group_size,
            all_luts.data() + static_cast<size_t>(m) * lut_m_stride,
            all_sa.data() + static_cast<size_t>(m) * num_groups,
            all_suma.data() + static_cast<size_t>(m) * num_groups
        );
    }

    // Weight-stationary micro-batching (MB <= 4): stream each weight tile ONCE per 4 tokens
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mb = std::min(4, M - m0);

        #pragma omp parallel for schedule(static)
        for (int t = 0; t < num_n_tiles; ++t) {
            float tile_out[4 * N_TILE];
            gemm_tile_nbit<NBITS>(
                bitserial_q + static_cast<size_t>(t) * tile_q_stride,
                scales_tgn + static_cast<size_t>(t) * tile_meta_stride,
                zeros_tgn + static_cast<size_t>(t) * tile_meta_stride,
                all_luts.data() + static_cast<size_t>(m0) * lut_m_stride,
                all_sa.data() + static_cast<size_t>(m0) * num_groups,
                all_suma.data() + static_cast<size_t>(m0) * num_groups,
                tile_out,
                mb,
                num_groups,
                subblocks
            );

            const int n_base = t * N_TILE;
            const int n_rem = std::min(N_TILE, N - n_base);
            for (int dm = 0; dm < mb; ++dm) {
                float* ym = out + static_cast<size_t>(m0 + dm) * N;
                const float* src = tile_out + dm * N_TILE;
                if (bias != nullptr) {
                    for (int r = 0; r < n_rem; ++r) {
                        ym[n_base + r] = src[r] + bias[n_base + r];
                    }
                } else {
                    std::memcpy(ym + n_base, src, static_cast<size_t>(n_rem) * sizeof(float));
                }
            }
        }
    }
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

EXPORT_API void cpu_lut_set_num_threads(int num_threads) {
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
}

EXPORT_API int cpu_lut_get_max_threads() {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/*
 * General Multi-Bit (nbits in {1, 2, 3, 4}) Weight-Stationary T-MAC LUT GEMM/GEMV.
 */
EXPORT_API void cpu_lut_gemm_nbit(
    const float* x,
    const uint8_t* bitserial_q,
    const float* scales_tgn,
    const float* zeros_tgn,
    const float* bias,
    float* out,
    int M,
    int N,
    int N_pad,
    int K,
    int K_pad,
    int group_size,
    int nbits
) {
    switch (nbits) {
        case 1:
            run_lut_gemm_nbit<1>(x, bitserial_q, scales_tgn, zeros_tgn, bias, out, M, N, N_pad, K, K_pad, group_size);
            break;
        case 2:
            run_lut_gemm_nbit<2>(x, bitserial_q, scales_tgn, zeros_tgn, bias, out, M, N, N_pad, K, K_pad, group_size);
            break;
        case 3:
            run_lut_gemm_nbit<3>(x, bitserial_q, scales_tgn, zeros_tgn, bias, out, M, N, N_pad, K, K_pad, group_size);
            break;
        case 4:
            run_lut_gemm_nbit<4>(x, bitserial_q, scales_tgn, zeros_tgn, bias, out, M, N, N_pad, K, K_pad, group_size);
            break;
        default:
            break;
    }
}

/*
 * Backwards-compatible 2-bit entrypoint.
 */
EXPORT_API void cpu_lut_gemv_w2(
    const float* x,
    const uint8_t* bitserial_q,
    const float* scales_tgn,
    const float* zeros_tgn,
    const float* bias,
    float* out,
    int M,
    int N,
    int N_pad,
    int K,
    int K_pad,
    int group_size
) {
    run_lut_gemm_nbit<2>(x, bitserial_q, scales_tgn, zeros_tgn, bias, out, M, N, N_pad, K, K_pad, group_size);
}

/*
 * Naive CPU 2-bit Unpack-then-FMA Baseline ("the unpacking wall").
 */
EXPORT_API void cpu_naive_unpack_gemv_w2(
    const float* x,
    const uint8_t* qweight_nk,
    const float* scales_ng,
    const float* zeros_ng,
    float* out,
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
                const int b_start = (g * group_size) / 4;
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
    const float* x,
    const float* w,
    float* out,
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
    int iters = (argc > 4) ? std::atoi(argv[4]) : 150;

    const int N_pad = ((N + N_TILE - 1) / N_TILE) * N_TILE;
    const int K_pad = ((K + group_size - 1) / group_size) * group_size;
    const int num_n_tiles = N_pad / N_TILE;
    const int num_groups = K_pad / group_size;
    const int subblocks = group_size / 4;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(K);
    for (auto& v : x) v = dist(rng);

    std::vector<float> w_fp32(static_cast<size_t>(N) * K);
    for (auto& v : w_fp32) v = 0.05f * dist(rng);
    std::vector<float> out_fp32(N);

    auto bench = [&](auto&& fn) {
        for (int i = 0; i < 8; ++i) fn();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    double ms_fp32 = bench([&]() { cpu_fp32_gemv(x.data(), w_fp32.data(), out_fp32.data(), 1, N, K); });
    std::printf("ISA: %s | Shape: M=1, N=%d, K=%d, G=%d | Iters: %d\n", cpu_lut_get_isa(), N, K, group_size, iters);
    std::printf("  FP32 GEMV (32-bit): %7.3f ms | Eff BW: %6.2f GB/s\n",
                ms_fp32, (static_cast<double>(w_fp32.size()) * 4.0 / 1e9) / (ms_fp32 / 1e3));

    for (int nbits : {1, 2, 3, 4}) {
        std::vector<uint8_t> bitserial_q(static_cast<size_t>(num_n_tiles) * num_groups * subblocks * nbits * 16, 0x5A);
        std::vector<float> scales_tgn(static_cast<size_t>(num_n_tiles) * num_groups * N_TILE, 0.02f);
        std::vector<float> zeros_tgn(static_cast<size_t>(num_n_tiles) * num_groups * N_TILE, -0.02f);
        std::vector<float> out_lut(N);

        double ms_lut = bench([&]() {
            cpu_lut_gemm_nbit(x.data(), bitserial_q.data(), scales_tgn.data(), zeros_tgn.data(),
                              nullptr, out_lut.data(), 1, N, N_pad, K, K_pad, group_size, nbits);
        });
        double bytes = static_cast<double>(bitserial_q.size()) + (scales_tgn.size() + zeros_tgn.size()) * 4.0;
        std::printf("  Bit-Serial LUT (%d-bit): %7.3f ms | Eff BW: %6.2f GB/s | vs FP32: %5.2fx\n",
                    nbits, ms_lut, (bytes / 1e9) / (ms_lut / 1e3), ms_fp32 / ms_lut);
    }
    return 0;
}
#endif
