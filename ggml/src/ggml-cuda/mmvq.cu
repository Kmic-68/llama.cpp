#include "mmvq.cuh"
#include "moe-lru.cuh"
#include "mmvq-f16.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "vecdotq-p100.cuh"
#include "active-tokens.cuh"

#include <cstdint>
#include <algorithm>
#include <array>
#include <type_traits>
#include <unordered_map>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1_p100;
#else
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1_p100;
#else
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1_p100;
#else
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1_p100;
#else
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1_p100;
#else
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
#endif
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        // P100: weight halves fed straight to the XMADs, min/bias folded in, vdr 4 (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600 // sm_60-only build (GGML_CUDA_MMVQ_PASCAL is defined below)
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1_p100;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1_p100;
#else
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
#endif
        // P100: quant halves fed straight to the XMADs, vdr 4, exact integer sums (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1_p100;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1_p100;
#else
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
#endif
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1_p100;
#else
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
#endif
        // P100: halves fed straight to the XMADs, fewer table PRMTs (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1_p100;
#else
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
#endif
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
#endif
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
#endif
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600 // sm_60-only build (GGML_CUDA_MMVQ_PASCAL is defined below)
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ_P100;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
#endif
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ_P100;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
#endif
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        // P100: one lane per block (vdr = qi), aligned loads + funnel shift (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
#endif
        // P100: halves fed straight to the XMADs, fewer table PRMTs (vecdotq-p100.cuh)
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ_P100;
#else
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
#endif
        default:                return 1;
    }
}

// Byte size of one quantization block, needed to turn the per-row block index that
// vec_dot would otherwise re-multiply on every call into a plain pointer.
static constexpr __host__ __device__ int get_block_byte_size(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return sizeof(block_q1_0);
        case GGML_TYPE_Q2_0:    return sizeof(block_q2_0);
        case GGML_TYPE_Q4_0:    return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1:    return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0:    return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1:    return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0:    return sizeof(block_q8_0);
        case GGML_TYPE_MXFP4:   return sizeof(block_mxfp4);
        case GGML_TYPE_NVFP4:   return sizeof(block_nvfp4);
        case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
        case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        default:                return 0;
    }
}

// Launch geometry for mul_mat_vec_q on Pascal, measured on 2x Tesla P100 (sm_60).
//
// Pascal falls through to MMVQ_PARAMETERS_GENERIC, which Ampere and later also use, so these
// values are applied only when the build targets sm_60 exclusively. __CUDA_ARCH_LIST__ is the
// right test because it is visible to both the host and the device pass: calc_nwarps feeds both
// __launch_bounds__ and the host-side launch configuration, and the two must agree.
//
// These supersede the older -DP100_NWARPS/-DP100_ROWS build flags, which are no longer read --
// carrying the tuning in the source means a plain build cannot silently miss it.
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
#define GGML_CUDA_MMVQ_PASCAL 1
// output rows per block for q4_K/q5_K at one column (see calc_rows_per_block)
#define P100_KQ45_ROWS 4
#define P100_KQ45_NWARPS 1
// warps per block for the multi-column (speculative decoding / small batch) path
#define P100_MMVQ_NWARPS_N 4
// output rows per block on the multi-column path: the activation is re-read by every block,
// so its total traffic scales as 1/rows
#define P100_MMVQ_ROWS_N   16
// whether the multi-column path also stages the activation (it costs shared memory that rows want)
#endif

#ifdef GGML_CUDA_MMVQ_PASCAL
// single-column geometry for the 32-value types (one lane per block, see vecdotq-p100.cuh).
// small_m: few output rows (e.g. 512), where the grid has too few warps to hide latency.
static constexpr __host__ __device__ bool p100_leg_type(ggml_type type) {
    return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
           type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS;
}
#define P100_LEG_SMALL_M 2048
#ifndef P100_IQ3S_ROWS
#define P100_IQ3S_ROWS 2
#endif
#ifndef P100_IQ3S_NWARPS
#define P100_IQ3S_NWARPS 2
#endif
static constexpr __host__ __device__ int p100_leg_nwarps1(ggml_type type, bool small_m) {
    switch (type) {
        case GGML_TYPE_Q4_0:   return small_m ? 4 : 1;
        case GGML_TYPE_Q5_0:   return small_m ? 4 : 1;
        case GGML_TYPE_Q5_1:   return small_m ? 2 : 1;
        case GGML_TYPE_IQ4_NL: return small_m ? 4 : 1;
        case GGML_TYPE_IQ4_XS: return small_m ? 2 : 1;
        // q8_0 few rows (Flash-Next's hyper-connection projections: 160 rows x 10240 per GPU): 4 warps on 1 row split the long K
        case GGML_TYPE_Q8_0:   return small_m ? 4 : 2;
        case GGML_TYPE_IQ3_S:  return P100_IQ3S_NWARPS;
        default:               return 2; // q4_1: measured best at the default
    }
}
static constexpr __host__ __device__ int p100_leg_rows1(ggml_type type, bool small_m) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: return small_m ? 2 : 4;
        case GGML_TYPE_Q8_0:   return small_m ? 1 : 2;
        case GGML_TYPE_IQ3_S:  return P100_IQ3S_ROWS;
        default:               return 2;
    }
}
#endif

bool ggml_cuda_ab_alt();

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

#ifdef GGML_CUDA_MMVQ_PASCAL
// q2_K/q3_K single-column geometry (vecdotq-p100.cuh runs them at vdr 4 over qi 16, so one warp
// already takes 8 blocks per trip; a second warp would make it 16 and waste 3/8 of the lanes on
// the last trip of a K = 5120 row). small_m: few output rows, where more warps hide latency.
static constexpr __host__ __device__ bool p100_kq23_type(ggml_type type) {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K;
}
#define P100_KQ23_ROWS 4
static constexpr __host__ __device__ int p100_kq23_nwarps1(bool small_m) { return small_m ? 2 : 1; }
// rows: q2_K's activation is 3.4x its weight bytes, so 4 rows share each staged copy; q3_K
// (2.6x, and more registers) measured best at 2
static constexpr __host__ __device__ int p100_kq23_rows1(ggml_type type, bool small_m) {
    return small_m ? 2 : (type == GGML_TYPE_Q2_K ? P100_KQ23_ROWS : 2);
}
#endif

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
#ifdef GGML_CUDA_MMVQ_PASCAL
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        if (ncols_dst == 1) {
            if (p100_kq23_type(type)) {
                return p100_kq23_nwarps1(small_k);
            }
            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                return small_k ? 4 : P100_KQ45_NWARPS; // small_k: few rows, see the dispatch
            }
            return p100_leg_nwarps1(type, small_k);
        }
        if (ncols_dst <= 8) {
            return P100_MMVQ_NWARPS_N;
        }
    }
#endif
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
#ifdef GGML_CUDA_MMVQ_PASCAL
                if (p100_kq23_type(type)) {
                    return p100_kq23_rows1(type, small_k);
                }
                // q4_K/q5_K: the q8_1 activation is 2x/1.6x the weight bytes; more rows share each
                // copy and its unpack (the shared-load count per weight byte is what bounds them)
                if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                    return small_k ? 2 : P100_KQ45_ROWS;
                }
                return p100_leg_rows1(type, small_k);
#else
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
#endif
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
#ifdef GGML_CUDA_MMVQ_PASCAL
                // small_k here means few rows (see the dispatch): 1 row per block, so the warps
                // split K instead of owning rows, and a 24-row matrix gets 24 blocks instead of 2
                return small_k ? 1 : P100_MMVQ_ROWS_N;
#else
                return 2;
#endif
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    // Give each warp its own output rows and let every warp walk the whole of K, instead of the
    // warps splitting K and sharing every row. The activation is re-read by every block of the
    // grid, so letting a block cover more rows divides that traffic -- and doing it this way keeps
    // the per-thread accumulator count, and so the register pressure, unchanged. It also removes
    // the cross-warp reduction at the end.
    constexpr bool split_rows = ncols_dst > 1 && !has_fusion && rows_per_cuda_block % nwarps == 0;
    constexpr int  rows_per_warp = split_rows ? rows_per_cuda_block/nwarps : rows_per_cuda_block;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;

    mmvq_stage_grid<type>(tid, nwarps*warp_size);

    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_warp] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_warp] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int warp_row0  = split_rows ? row0 + int(threadIdx.y)*rows_per_warp : row0;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + warp_row0*stride_row_x;

    // Cooperative staging of x through shared memory.
    //
    // This kernel is load-ISSUE bound on sm_60: measured throughput tracks the number of bytes
    // fetched per load *instruction*, not bandwidth (the card streams 605 GB/s but this kernel
    // reaches 236). Reading the quant fields straight from global costs ~7 load instructions per
    // block -- every ggml block size is 2 mod 4 (block_q6_K is 210 bytes) because each block
    // carries a 2-byte ggml_half, so get_int_b2 must issue two 16-bit loads for each quant word,
    // and the scales and block scale cost a load apiece. That is ~26 bytes per load instruction.
    //
    // Instead the warp pulls its whole contiguous run of blocks in with a few fully coalesced
    // 32-bit loads issued from the 4-byte-aligned base below the data, and the per-thread field
    // extraction then re-reads from shared memory, where the odd alignment is free. Crucially the
    // misalignment is *preserved* in shared memory rather than removed, which is what keeps the
    // global side aligned without having to repack or pad the weights.
    //
    // Modelled on sm_60 for q6_K this lifts the fetch from 259 GB/s to 491 GB/s.
    constexpr int blck_size       = get_block_byte_size(type);
    static_assert(blck_size > 0, "get_block_byte_size is missing an entry for this type");
    constexpr int blocks_per_warp = blocks_per_iter / nwarps; // == vdr*warp_size/qi
    // Stage in 16-byte units. The warp's run of blocks is contiguous, so the only thing that
    // stops a uint4 load is alignment -- and shared memory already tolerates an arbitrary byte
    // offset (see mis[] below), so the run can simply be fetched from the 16-byte-aligned
    // address below it and the offset carried into the extraction. One uint4 instruction moves
    // 512 bytes per warp against 128 for a 32-bit one, which cuts both the global load count
    // and the shared store count by 4x on a kernel bound by the number of memory instructions
    // it issues.
    constexpr int stage_u4     = (blocks_per_warp*blck_size + 15 + 15)/16; // + slack for misalignment
    constexpr int stage_rounds = (stage_u4 + warp_size - 1) / warp_size;

    __shared__ uint4 x_stage[nwarps][rows_per_warp][stage_u4];

    // Cooperative staging of the q8_1 activation.
    //
    // The activation reads are 32-bit and badly coalesced: within a warp consecutive lanes land
    // 16 bytes apart inside a 36-byte block_q8_1 and then jump to the next block, so one load
    // instruction fans out into many transactions. Every block of the grid reads the same
    // activation, so it is L2-resident and this costs request throughput rather than bandwidth --
    // replacing the activation with a constant makes the kernel 13.5% faster, while deleting the
    // whole dot product is worth under 1%. Pulling the warp's contiguous run of q8_1 blocks in
    // with coalesced uint4 loads and reading it back from shared memory removes the fan-out.
    constexpr int y_blocks_per_warp = blocks_per_warp * (qk/QK8_1);
    constexpr int y_stage_bytes     = y_blocks_per_warp * (int) sizeof(block_q8_1);
#ifdef GGML_CUDA_MMVQ_PASCAL
    // One column, staged per warp: each warp walks its own slice of K.
    // q2_K/q3_K at vdr 4 need 2304 bytes (8 blocks x 8 q8_1); measured worth keeping staged.
    constexpr int  y_stage_max   = (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) ? 2304 : 2048;
    constexpr bool stage_y_warp  = ncols_dst == 1 && y_stage_bytes <= y_stage_max;
    // Several columns, staged once for the whole block: with split_rows every warp walks the same
    // K, so a single copy serves them all. The activation is 44% of this kernel and its main
    // register consumer (removing it takes REG 168 -> 71), and at this geometry occupancy is capped
    // by registers rather than shared memory, so the stage is effectively free.
    constexpr bool stage_y_block = split_rows && y_stage_bytes <= y_stage_max;
    constexpr bool stage_y       = stage_y_warp || stage_y_block;
    constexpr int  y_slots       = stage_y_block ? ncols_dst : nwarps;
#else
    constexpr bool stage_y = false;
#endif
    constexpr int y_stage_u4     = stage_y ? (y_stage_bytes + 15 + 15)/16 : 1;
    constexpr int y_stage_rounds = (y_stage_u4 + nwarps*warp_size - 1) / (nwarps*warp_size);
    constexpr int y_stage_rounds_warp = (y_stage_u4 + warp_size - 1) / warp_size;

    __shared__ uint4 y_stage[y_slots][y_stage_u4];

    const int sub = threadIdx.x / (qi/vdr);  // which of the warp's blocks this thread reads
    const int kqs = vdr * (tid % (qi/vdr));  // x block quant index when casting the quants to int

    int mis[rows_per_warp];   // byte offset of the block run inside its staged copy
    int irows[rows_per_warp]; // clamped row index actually addressed, per staged row

    // One column (solo decode): addresses advance per trip instead of being recomputed. Several columns
    // keep the original loop, which measured faster there (q4_0 n=5, q4_1 n=2 and 8: 3-7%). Same results.
    if constexpr (ncols_dst == 1) {
        // Address math hoisted out of the staging loop: each row's clamped index and global pointer
        // are computed once, and the pointer advances by a constant per trip.
        constexpr int kb_stride = split_rows ? blocks_per_warp : blocks_per_iter;
        int kbw0 = split_rows ? 0 : int(threadIdx.y)*blocks_per_warp;
        const char * xcur[rows_per_warp];
    #pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            // Clamp the row used for addressing: a block covers rows_per_cuda_block rows whether or
            // not the tensor has that many left, and the results for the surplus rows are dropped at
            // write-back. Without this the staging reads off the end of the weights.
            const int arow = min(warp_row0 + i, int(nrows_x) - 1);
            irows[i] = arow;
            xcur[i]  = (const char *) vx + size_t(kbx_offset + (arow - warp_row0)*stride_row_x + kbw0)*blck_size;
        }
        const int ylane = (int) threadIdx.x;
        // bytes of weights / q8_1 activation left in this warp's walk, so the per-trip run lengths
        // are a min() against a running count instead of a multiply (block sizes are not powers of 2)
        constexpr int y_blk_bytes = (qk/QK8_1) * (int) sizeof(block_q8_1);
        int xleft = (blocks_per_row_x - kbw0) * blck_size;
        int yleft = (blocks_per_row_x - kbw0) * y_blk_bytes;
        [[maybe_unused]] const char * ycur[ncols_dst];
    #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            ycur[j] = (const char *) (y + j*stride_col_y + kbw0*(qk/QK8_1));
        }

        // The whole warp must iterate together for the staging barriers, so loop over the warp's
        // base block and bound the per-thread work with a guard rather than the loop condition.
        for (int kbw = kbw0; kbw < blocks_per_row_x; kbw += kb_stride) {
            const int nbytes  = min(blocks_per_warp*blck_size, xleft);
            const int nybytes = min(y_blocks_per_warp*(int) sizeof(block_q8_1), yleft);
            xleft -= kb_stride*blck_size;
            yleft -= kb_stride*y_blk_bytes;

            // previous iteration's readers must finish before we overwrite the stage
            if constexpr (stage_y_block) { __syncthreads(); } else { __syncwarp(); }
    #pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                const char *   gsrc   = xcur[i];
                xcur[i] += kb_stride*blck_size;
                const int      m      = (int) ((uintptr_t) gsrc & 15);
                const uint4 *  gsrc16 = (const uint4 *) (gsrc - m);
                const int      nu4    = (m + nbytes + 15) >> 4;
                mis[i]   = m;
                // Compile-time trip count and an explicit __ldg: with a runtime loop bound ptxas
                // emits predicated *generic* loads (LD.E) for the staging reads instead of LDG,
                // which throws away the whole point of staging.
                uint4 * dstage = x_stage[threadIdx.y][i] + ylane;
                const uint4 * g = gsrc16 + ylane;
    #pragma unroll
                for (int r = 0; r < stage_rounds; ++r) {
                    if (r*warp_size + ylane < nu4) {
                        dstage[r*warp_size] = __ldg(g + r*warp_size);
                    }
                }
            }

            int ymis[y_slots] = { 0 }; // byte offset of each staged run inside its copy
            if constexpr (stage_y_warp) {
                const char *  ysrc   = ycur[0];
                ycur[0] += kb_stride*y_blk_bytes;
                ymis[0] = (int) ((uintptr_t) ysrc & 15);
                const uint4 * ysrc16 = (const uint4 *) ((uintptr_t) ysrc - ymis[0]);
                const int     nyu4   = (ymis[0] + nybytes + 15) >> 4;
    #pragma unroll
                for (int r = 0; r < y_stage_rounds_warp; ++r) {
                    const int k = r*warp_size + threadIdx.x;
                    if (k < nyu4) {
                        y_stage[threadIdx.y][k] = __ldg(ysrc16 + k);
                    }
                }
                __syncwarp();
            } else if constexpr (stage_y_block) {
                // Every warp is on the same kbw here, so the whole block fetches one copy per column.
    #pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char *  ysrc   = ycur[j];
                    ycur[j] += kb_stride*y_blk_bytes;
                    const int     m      = (int) ((uintptr_t) ysrc & 15);
                    const uint4 * ysrc16 = (const uint4 *) ((uintptr_t) ysrc - m);
                    const int     nyu4   = (m + nybytes + 15) >> 4;
                    ymis[j] = m;
    #pragma unroll
                    for (int r = 0; r < y_stage_rounds; ++r) {
                        const int k = r*nwarps*warp_size + tid;
                        if (k < nyu4) {
                            y_stage[j][k] = __ldg(ysrc16 + k);
                        }
                    }
                }
                __syncthreads();
            } else {
                __syncwarp();
            }

            const int kbx = kbw + sub;
            if (kbx < blocks_per_row_x) {
                const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10
            // start the next iterations' weight loads early
            if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
                const int kbx_pf = kbx + pf_dist*blocks_per_iter;
                if (kbx_pf < blocks_per_row_x) {
    #pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                        ggml_cuda_prefetch_l2((const char *) vx + off);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_prefetch_l2((const char *) vgate + off);
                            }
                        }
                    }
                }
            }
    #endif

    #pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
    #pragma unroll
                    for (int i = 0; i < rows_per_warp; ++i) {
                        const char * xs = (const char *) x_stage[threadIdx.y][i] + mis[i] + sub*blck_size;
                        if constexpr (stage_y) {
                            // Derived with char* arithmetic from the shared array itself: a uintptr_t
                            // round trip loses the shared window and ptxas silently emits generic loads.
                            const int    slot = stage_y_block ? j : int(threadIdx.y);
                            const char * ys = (const char *) y_stage[slot] + ymis[stage_y_block ? j : 0]
                                            + sub*(qk/QK8_1)*(int) sizeof(block_q8_1);
                            tmp[j][i] += vec_dot_q_cuda(xs, (const block_q8_1 *) ys, 0, kqs);
                        } else {
                            tmp[j][i] += vec_dot_q_cuda(
                                xs, &y[j*stride_col_y + kby], 0, kqs);
                        }
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q_cuda(
                                    vgate, &y[j*stride_col_y + kby],
                                    kbx_offset + (irows[i] - warp_row0)*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
        }
    } else {
        // The whole warp must iterate together for the staging barriers, so loop over the warp's
        // base block and bound the per-thread work with a guard rather than the loop condition.
        constexpr int kb_stride = split_rows ? blocks_per_warp : blocks_per_iter;
        for (int kbw = split_rows ? 0 : int(threadIdx.y)*blocks_per_warp; kbw < blocks_per_row_x; kbw += kb_stride) {
            const int nblk = min(blocks_per_warp, blocks_per_row_x - kbw);

            // previous iteration's readers must finish before we overwrite the stage
            if constexpr (stage_y_block) { __syncthreads(); } else { __syncwarp(); }
    #pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                // Clamp the row used for addressing: a block covers rows_per_cuda_block rows whether or
                // not the tensor has that many left, and the results for the surplus rows are dropped at
                // write-back. Without this the staging reads off the end of the weights, which the
                // original two-row geometry got away with but eight rows would not.
                const int      arow   = min(warp_row0 + i, int(nrows_x) - 1);
                const int      irow   = arow - warp_row0;
                const char *   gsrc   = (const char *) vx + size_t(kbx_offset + irow*stride_row_x + kbw)*blck_size;
                const int      m      = (int) ((uintptr_t) gsrc & 15);
                const uint4 *  gsrc16 = (const uint4 *) ((uintptr_t) gsrc - m);
                const int      nu4    = (m + nblk*blck_size + 15) / 16;
                mis[i]   = m;
                irows[i] = arow;
                // Compile-time trip count and an explicit __ldg: with a runtime loop bound ptxas
                // emits predicated *generic* loads (LD.E) for the staging reads instead of LDG,
                // which throws away the whole point of staging.
    #pragma unroll
                for (int r = 0; r < stage_rounds; ++r) {
                    const int k = r*warp_size + threadIdx.x;
                    if (k < nu4) {
                        x_stage[threadIdx.y][i][k] = __ldg(gsrc16 + k);
                    }
                }
            }

            int ymis[y_slots] = { 0 }; // byte offset of each staged run inside its copy
            if constexpr (stage_y_warp) {
                const char *  ysrc   = (const char *) (y + kbw*(qk/QK8_1));
                ymis[0] = (int) ((uintptr_t) ysrc & 15);
                const uint4 * ysrc16 = (const uint4 *) ((uintptr_t) ysrc - ymis[0]);
                const int     nyu4   = (ymis[0] + nblk*(qk/QK8_1)*(int) sizeof(block_q8_1) + 15) / 16;
    #pragma unroll
                for (int r = 0; r < y_stage_rounds_warp; ++r) {
                    const int k = r*warp_size + threadIdx.x;
                    if (k < nyu4) {
                        y_stage[threadIdx.y][k] = __ldg(ysrc16 + k);
                    }
                }
                __syncwarp();
            } else if constexpr (stage_y_block) {
                // Every warp is on the same kbw here, so the whole block fetches one copy per column.
    #pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char *  ysrc   = (const char *) (y + j*stride_col_y + kbw*(qk/QK8_1));
                    const int     m      = (int) ((uintptr_t) ysrc & 15);
                    const uint4 * ysrc16 = (const uint4 *) ((uintptr_t) ysrc - m);
                    const int     nyu4   = (m + nblk*(qk/QK8_1)*(int) sizeof(block_q8_1) + 15) / 16;
                    ymis[j] = m;
    #pragma unroll
                    for (int r = 0; r < y_stage_rounds; ++r) {
                        const int k = r*nwarps*warp_size + tid;
                        if (k < nyu4) {
                            y_stage[j][k] = __ldg(ysrc16 + k);
                        }
                    }
                }
                __syncthreads();
            } else {
                __syncwarp();
            }

            const int kbx = kbw + sub;
            if (kbx < blocks_per_row_x) {
                const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10
            // start the next iterations' weight loads early
            if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
                const int kbx_pf = kbx + pf_dist*blocks_per_iter;
                if (kbx_pf < blocks_per_row_x) {
    #pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                        ggml_cuda_prefetch_l2((const char *) vx + off);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_prefetch_l2((const char *) vgate + off);
                            }
                        }
                    }
                }
            }
    #endif

    #pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
    #pragma unroll
                    for (int i = 0; i < rows_per_warp; ++i) {
                        const char * xs = (const char *) x_stage[threadIdx.y][i] + mis[i] + sub*blck_size;
                        if constexpr (stage_y) {
                            // Derived with char* arithmetic from the shared array itself: a uintptr_t
                            // round trip loses the shared window and ptxas silently emits generic loads.
                            const int    slot = stage_y_block ? j : int(threadIdx.y);
                            const char * ys = (const char *) y_stage[slot] + ymis[stage_y_block ? j : 0]
                                            + sub*(qk/QK8_1)*(int) sizeof(block_q8_1);
                            tmp[j][i] += vec_dot_q_cuda(xs, (const block_q8_1 *) ys, 0, kqs);
                        } else {
                            tmp[j][i] += vec_dot_q_cuda(
                                xs, &y[j*stride_col_y + kby], 0, kqs);
                        }
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q_cuda(
                                    vgate, &y[j*stride_col_y + kby],
                                    kbx_offset + (irows[i] - warp_row0)*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (split_rows) {
        // Each warp owns its rows outright, so it reduces and writes them itself.
        float * dst_warp = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + warp_row0;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                const float sum = warp_reduce_sum<warp_size>(tmp[j][i]);
                if (threadIdx.x == i && uint32_t(warp_row0 + i) < nrows_x) {
                    dst_warp[j*stride_col_dst + i] = sum;
                }
            }
        }
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu,
                         gate_bias, x_bias, x_scale, gate_scale, tmp_gate, x_scales, gate_scales);
        return;
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_warp][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_warp][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    mmvq_stage_grid<type>(threadIdx.y*warp_size + threadIdx.x, blockDim.x*blockDim.y);

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }
#ifdef GGML_CUDA_MMVQ_PASCAL
        // the 32-value types use small_k on the single-column path to mean "few rows" instead
        if (c_ncols_dst == 1 && (p100_leg_type(type) || p100_kq23_type(type) || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            use = nrows_x < P100_LEG_SMALL_M;
            // on by default (+3% decode at 128K, hc down 10240 -> 320); =0: off; =ab: follows GGML_CUDA_AB_FILE (on while the file exists)
            static const int q8_small = [] { const char * e = getenv("GGML_CUDA_Q8_SMALLM"); return !e ? 1 : strcmp(e, "ab") == 0 ? 2 : atoi(e) != 0; }();
            if (type == GGML_TYPE_Q8_0 && !(q8_small == 2 ? ggml_cuda_ab_alt() : q8_small != 0)) {
                use = false;
            }
        }
#endif

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    // 2..8 columns. On Pascal a small matrix (the GDN alpha/beta projections are 24 rows per GPU)
    // would get 2 blocks at the 16-rows-per-block multi-column geometry and leave the GPU idle
    // while each walks the whole K alone; small_k selects 1 row per block and a K split instead.
    // Measured per matrix at 5 columns: 24 rows 35 -> 10.7 us; at 512 rows the default wins.
    // Only q6_K is instantiated that way, to keep the library (loaded into VRAM) from growing.
    const auto mul_mat_vec_q_launch_multi_impl = [&](auto ncols_tag, auto small_tag) {
        constexpr int  c_ncols_dst = decltype(ncols_tag)::value;
        constexpr bool c_small     = decltype(small_tag)::value;
        std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, c_small);
        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, (uint32_t) nrows_x, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
             dims.first, dims.second, 0, ids_stride, stream);
    };
    static const bool small_rows_enabled = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_SMALL_ROWS");
        return !e || atoi(e) != 0;
    }();
    [[maybe_unused]] const bool small_rows = small_rows_enabled && nrows_x <= 256;
    const auto mul_mat_vec_q_launch_multi_n = [&](auto ncols_tag) {
#ifdef GGML_CUDA_MMVQ_PASCAL
        if constexpr (type == GGML_TYPE_Q6_K) {
            if (small_rows) {
                mul_mat_vec_q_launch_multi_impl(ncols_tag, std::true_type{});
                return;
            }
        }
#endif
        mul_mat_vec_q_launch_multi_impl(ncols_tag, std::false_type{});
    };

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, (uint32_t) nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 2>{}); break;
        case 3: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 3>{}); break;
        case 4: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 4>{}); break;
        case 5: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 5>{}); break;
        case 6: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 6>{}); break;
        case 7: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 7>{}); break;
        case 8: mul_mat_vec_q_launch_multi_n(std::integral_constant<int, 8>{}); break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// MoE expert matvec for very short rows (Flash-Next's down projection under the 2-GPU tensor split: iq4_nl, K = 320 per GPU =
// 10 blocks = 180 bytes per row). The general kernel gives a row a warp and leaves most lanes idle there (~115 GB/s). Here a warp
// stages 32 consecutive rows of its expert (contiguous) with coalesced 4-byte loads and each lane computes one row; the integer
// block sums are the same as vec_dot_iq4_nl_q8_1's and each is scaled the same way, only the order of the per-block float adds
// differs. GGML_CUDA_MOE_SMALLK=0: the general kernel.
bool ggml_cuda_ab_alt();

// a warp stages nw words of its rows into shared memory, all loads in flight before the stores (a load-store pair per trip
// serialised the latencies). 16-byte loads when src and nw allow (4x the bytes in flight: these kernels run one or two blocks
// per SM, so the bytes in flight per load bound them). GGML_CUDA_SK_V16=0: 4-byte loads only, =ab: follows GGML_CUDA_AB_FILE.
static __device__ __forceinline__ void sk_stage(const uint32_t * __restrict__ src, uint32_t * xs, const int nw, const int lane, const bool v16) {
    int i = lane;
    if (v16 && ((uintptr_t) src & 15) == 0 && (nw & 3) == 0) {
        const uint4 * s4 = (const uint4 *) src;
        uint4 * x4 = (uint4 *) xs;
        const int nw4 = nw/4;
        constexpr int U = 8;
        for (; i + 32*(U - 1) < nw4; i += 32*U) {
            uint4 r[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                r[u] = __ldg(s4 + i + 32*u);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                x4[i + 32*u] = r[u];
            }
        }
        {
            uint4 r[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (i + 32*u < nw4) {
                    r[u] = __ldg(s4 + i + 32*u);
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (i + 32*u < nw4) {
                    x4[i + 32*u] = r[u];
                }
            }
        }
        return;
    }
    constexpr int U = 8;
    for (; i + 32*(U - 1) < nw; i += 32*U) {
        uint32_t r[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            r[u] = __ldg(src + i + 32*u);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            xs[i + 32*u] = r[u];
        }
    }
    for (; i < nw; i += 32) {
        xs[i] = __ldg(src + i);
    }
}

static bool sk_v16_on() {
    static const int env = [] { const char * e = getenv("GGML_CUDA_SK_V16"); return !e ? 1 : strcmp(e, "ab") == 0 ? 2 : atoi(e) != 0; }();
    return env == 2 ? ggml_cuda_ab_alt() : env != 0;
}

#define MOE_SK_WARPS 4
#define MOE_SK_MAXB  16   // up to 16 blocks (K <= 512) per row: 4 warps x 32 rows x 16 x 18 B of shared memory
static __constant__ int8_t moe_sk_kvalues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// FX: the activation is SWIGLU(x, g) of the f32 inputs (rows of 32*nblk values, row = t*nchannels_y + c % nchannels_y), applied
// and quantized to q8_1 in the kernel with exactly the operations of unary_gated_op_kernel<op_silu> and quantize_q8_1
// (bit-identical): the routed experts' SWIGLU -> down projection in one launch instead of three.
template <bool FX>
static __global__ void __launch_bounds__(MOE_SK_WARPS*32, 4) k_moe_iq4nl_smallk(
        const char * __restrict__ vx, const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nblk, const int nrows, const size_t nb01, const size_t nb02,
        const int64_t stride_col_y, const int64_t stride_channel_y, const int nchannels_y,
        const int64_t stride_col_dst, const int64_t stride_channel_dst, const int64_t ids_stride, const bool v16,
        const float * __restrict__ xg = nullptr, const float * __restrict__ gg = nullptr, const int64_t o0 = 0, const int64_t o1 = 0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int c = blockIdx.y, t = blockIdx.z;
    const int32_t e = ids[t*ids_stride + c];
    if (e < 0) {
        return;   // host-computed miss (slot -1)
    }
    extern __shared__ uint32_t moe_sk_smem[];
    const int wwords = (int) (32*nb01/4);                     // one warp's 32 rows
    uint32_t * xs = moe_sk_smem + warp*wwords;
    uint32_t * ys = moe_sk_smem + MOE_SK_WARPS*wwords;        // the activation, nblk q8_1 blocks
    __shared__ int kv[16];
    if (threadIdx.x < 16) {
        kv[threadIdx.x] = moe_sk_kvalues[threadIdx.x];
    }
    if constexpr (FX) {
        block_q8_1 * yq = (block_q8_1 *) ys;
        const int64_t arow = (int64_t) t*nchannels_y + c % nchannels_y;
        for (int b = warp; b < nblk; b += MOE_SK_WARPS) {
            const int64_t col = 32*b + lane;
            const float xi = ggml_cuda_op_silu_single(xg[arow*o0 + col]) * gg[arow*o1 + col];
            float amax = fabsf(xi);
            float sum  = xi;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float d = amax / 127.0f;
            yq[b].qs[lane] = amax == 0.0f ? 0 : roundf(xi / d);
            if (lane == 0) {
                yq[b].ds = make_half2(d, sum);
            }
        }
    } else {
        const block_q8_1 * y = vy + (c % nchannels_y)*stride_channel_y + t*stride_col_y;
        for (int i = threadIdx.x; i < nblk*(int) (sizeof(block_q8_1)/4); i += blockDim.x) {
            ys[i] = ((const uint32_t *) y)[i];
        }
    }
    const int r0 = (blockIdx.x*MOE_SK_WARPS + warp)*32;
    const uint32_t * src = (const uint32_t *) (vx + (size_t) e*nb02 + (size_t) r0*nb01);
    const int nw = r0 + 32 <= nrows ? wwords : (int) ((nrows - r0 > 0 ? nrows - r0 : 0)*nb01/4);
    sk_stage(src, xs, nw, lane, v16);
    __syncthreads();
    const int row = r0 + lane;
    if (row >= nrows) {
        return;
    }
    const block_q8_1 * yb = (const block_q8_1 *) ys;
    const uint8_t * xr = (const uint8_t *) xs + (size_t) lane*nb01;   // 180-byte rows: 2-byte aligned blocks
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint16_t * bx = (const uint16_t *) (xr + b*18);
        const float dx = __half2float(__ushort_as_half(bx[0]));
        const int * q8 = (const int *) yb[b].qs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t w2 = bx[1 + j];                       // 2 bytes = 4 nibbles: values j*2, j*2+1 (low) and +16 (high)
            const int lo0 = kv[w2 & 0xF], hi0 = kv[(w2 >> 4) & 0xF], lo1 = kv[(w2 >> 8) & 0xF], hi1 = kv[(w2 >> 12) & 0xF];
            const char4 a = *(const char4 *) ((const int8_t *) q8 + 0 + 0) ; (void) a;
            const int8_t * q = (const int8_t *) q8;
            sumi += lo0*q[2*j] + lo1*q[2*j + 1] + hi0*q[2*j + 16] + hi1*q[2*j + 17];
        }
        acc += dx * __low2float(yb[b].ds) * (float) sumi;
    }
    dst[t*stride_col_dst + c*stride_channel_dst + row] = acc;
}

// q8_0 matvec for short rows (K <= 640): Flash-Next's hyper-connection up projection (q8_0, 320 -> 10240, replicated), the shared
// expert's down projection and the Q8_0 expert down projection under the 2-GPU tensor split. The general kernel gives a row a warp
// and leaves most lanes idle there (~105-125 GB/s). As k_moe_iq4nl_smallk: a warp stages 32 consecutive rows (coalesced 4-byte
// loads), each lane computes one row with the same integer block sums as vec_dot_q8_0_q8_1, scaled the same way; only the order
// of the per-block float adds differs. Plain MUL_MAT (ids == nullptr: one expert, channel 0) or MUL_MAT_ID.
// GGML_CUDA_Q8_SMALLK=0: the general kernel.
#define Q8_SK_MAXB 10   // K <= 320 (at K = 640 only 2 warps fit and the general kernel is faster)
// FX: the activation is f32 x and the kernel applies silu(scale*x + bias) and quantizes it to q8_1 itself, with exactly the
// operations of scale_silu_f32 and quantize_q8_1 (bit-identical result): the hyper-connection SCALE -> SILU -> MUL_MAT in one
// launch instead of three.
template <bool FX>
static __global__ void __launch_bounds__(128, 4) k_q8_0_smallk(
        const char * __restrict__ vx, const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nblk, const int nrows, const size_t nb01, const size_t nb02,
        const int64_t stride_col_y, const int64_t stride_channel_y, const int nchannels_y,
        const int64_t stride_col_dst, const int64_t stride_channel_dst, const int64_t ids_stride, const bool v16,
        const float * __restrict__ xf = nullptr, const float scale = 0.0f, const float bias = 0.0f) {
    const int nwarps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int c = blockIdx.y, t = blockIdx.z;
    const int32_t e = ids ? ids[t*ids_stride + c] : 0;
    if (e < 0) {
        return;   // host-computed miss (slot -1)
    }
    extern __shared__ uint32_t q8_sk_smem[];
    const int wwords = (int) (32*nb01/4);                     // one warp's 32 rows
    uint32_t * xs = q8_sk_smem + warp*wwords;
    uint32_t * ys = q8_sk_smem + nwarps*wwords;               // the activation, nblk q8_1 blocks
    if constexpr (FX) {
        block_q8_1 * yq = (block_q8_1 *) ys;
        for (int b = warp; b < nblk; b += nwarps) {
            const float tv = scale == 0.0f ? bias : scale * xf[32*b + lane] + bias;
            const float xi = ggml_cuda_op_silu_single(tv);
            float amax = fabsf(xi);
            float sum  = xi;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float d = amax / 127.0f;
            yq[b].qs[lane] = amax == 0.0f ? 0 : roundf(xi / d);
            if (lane == 0) {
                yq[b].ds = make_half2(d, sum);
            }
        }
    } else {
        const block_q8_1 * y = vy + (ids ? (c % nchannels_y)*stride_channel_y : 0) + t*stride_col_y;
        for (int i = threadIdx.x; i < nblk*(int) (sizeof(block_q8_1)/4); i += blockDim.x) {
            ys[i] = ((const uint32_t *) y)[i];
        }
    }
    const int r0 = (blockIdx.x*nwarps + warp)*32;
    const uint32_t * src = (const uint32_t *) (vx + (size_t) e*nb02 + (size_t) r0*nb01);
    const int nw = r0 + 32 <= nrows ? wwords : (int) ((nrows - r0 > 0 ? nrows - r0 : 0)*nb01/4);
    sk_stage(src, xs, nw, lane, v16);
    __syncthreads();
    const int row = r0 + lane;
    if (row >= nrows) {
        return;
    }
    const block_q8_1 * yb = (const block_q8_1 *) ys;
    const uint8_t * xr = (const uint8_t *) xs + (size_t) lane*nb01;   // 34-byte blocks: 2-byte aligned
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint16_t * bx = (const uint16_t *) (xr + b*sizeof(block_q8_0));
        const float dx = __half2float(__ushort_as_half(bx[0]));
        const int * q8 = (const int *) yb[b].qs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int xq = (int) ((uint32_t) bx[1 + 2*j] | ((uint32_t) bx[2 + 2*j] << 16));
            sumi = ggml_cuda_dp4a(xq, q8[j], sumi);
        }
        acc += dx * __low2float(yb[b].ds) * (float) sumi;
    }
    dst[t*stride_col_dst + c*stride_channel_dst + row] = acc;
}

// quantize_q8_1 of SWIGLU(x, g) (rows of ne00 values, padded with zeros to ne0): the operations of unary_gated_op_kernel<op_silu>
// then quantize_q8_1, so the q8_1 blocks are bit-identical to the unfused pair
static __global__ void quantize_q8_1_swiglu(const float * __restrict__ x, const float * __restrict__ g, block_q8_1 * __restrict__ y,
        const int64_t o0, const int64_t o1, const int64_t ne00, const int64_t ne0) {
    const int64_t i0 = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    const int64_t row = blockIdx.y;
    const float xi = i0 < ne00 ? ggml_cuda_op_silu_single(x[row*o0 + i0]) * g[row*o1 + i0] : 0.0f;
    float amax = fabsf(xi);
    float sum  = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);
    const float d = amax / 127.0f;
    const int64_t i_cont = row*ne0 + i0;
    y[i_cont / QK8_1].qs[i_cont % QK8_1] = amax == 0.0f ? 0 : roundf(xi / d);
    if (i_cont % QK8_1 == 0) {
        y[i_cont / QK8_1].ds = make_half2(d, sum);
    }
}

// the q8_1 activation does not depend on src0's type (quantize_row_q8_1_cuda ignores it): a matmul of another weight type
// over the same src1 reuses it (the shared expert's and the routed experts' gate/up). GGML_CUDA_Q8_1_ANYTYPE=0: off, =ab
static bool q8_1_any_type() {
    static const int env = [] { const char * e = getenv("GGML_CUDA_Q8_1_ANYTYPE"); return !e ? 1 : strcmp(e, "ab") == 0 ? 2 : atoi(e) != 0; }();
    return env == 2 ? ggml_cuda_ab_alt() : env != 0;
}

static bool moe_smallk_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MOE_SMALLK"); return !e || atoi(e) != 0; }();
    return on;
}

// p100-series: SWIGLU -> MUL_MAT_ID handover (one host thread per device under the meta backend: thread-local)
static thread_local ggml_tensor * mmvq_glu_tl          = nullptr;
static thread_local bool          mmvq_glu_consumed_tl = false;

void ggml_cuda_mmvq_set_glu(ggml_tensor * glu) {
    mmvq_glu_tl          = glu;
    mmvq_glu_consumed_tl = false;
}

bool ggml_cuda_mmvq_take_glu_consumed() {
    const bool r = mmvq_glu_consumed_tl;
    mmvq_glu_tl          = nullptr;
    mmvq_glu_consumed_tl = false;
    return r;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    // p100-series MoE expert cache (moe-lru.cu): wait for an expert pool the copy engines are still filling (also the fused
    // gate of a gate/up matvec); a tail assembly is only understood by the tile GEMM
    GGML_ASSERT(!(src0->op == GGML_OP_LRU_ASSEMBLE && ggml_get_op_params_i32(src0, 5) != 0) &&
                "tail LRU assembly reached mmvq (only the tile MUL_MAT_ID path handles it)");
    if (ids) {
        ggml_cuda_lru_ce_pending_wait(ctx, src0->data);
        if (fusion && fusion->gate) {
            ggml_cuda_lru_ce_pending_wait(ctx, fusion->gate->data);
        }
    }

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    const void    *  src1_d =                            src1->data;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    // a fixed-width verify graph may have only the first columns real (active-tokens.cuh)
    const int64_t ne11a = ids ? ne11 : ggml_cuda_active_cols(ne11);
    const int64_t ne1a  = ids ? ne1  : (ne11a < ne11 ? ne11a : ne1);

    // Pascal: fp16 path for the verify widths where it is faster (mmvq-f16.cu)
    if (!ids && !fusion && ggml_cuda_mmvq_f16_try(ctx, src0, src1, dst, ne11a)) {
        return;
    }

    // a SWIGLU handed over by ggml_cuda_try_fuse (ggml_cuda_mmvq_set_glu): applied inside the IQ4_NL short-row kernel when that
    // runs, else computed here before anything reads src1
    ggml_tensor * glu_q = nullptr;
    if (mmvq_glu_tl != nullptr) {
        ggml_tensor * glu = mmvq_glu_tl;
        mmvq_glu_tl = nullptr;
        mmvq_glu_consumed_tl = true;
        const ggml_tensor * g0 = glu->src[0];
        const ggml_tensor * g1 = glu->src[1];
        if (src1 == glu && ids && !fusion && moe_smallk_on() && src0->type == GGML_TYPE_IQ4_NL && ne00 % QK4_NL == 0 &&
                ne00/QK4_NL <= MOE_SK_MAXB && src0->nb[1] == (size_t) (ne00/QK4_NL)*18 && src0->nb[1] % 4 == 0 &&
                src0->nb[2] % 4 == 0 && (uintptr_t) src0->data % 4 == 0 && ne2 == 1 && ne10 == ne00 &&
                g0->type == GGML_TYPE_F32 && (!g1 || g1->type == GGML_TYPE_F32) && ggml_is_contiguous(glu) &&
                ggml_cuda_info().devices[ggml_cuda_get_device()].cc < GGML_CUDA_CC_VOLTA) {
            const float * xg = (const float *) g0->data;
            const float * gg = g1 ? (const float *) g1->data : xg;
            const int32_t swapped = ((const int32_t *) glu->op_params)[1];
            if (!g1) {
                const int64_t nc = g0->ne[0]/2;
                xg += swapped ? nc : 0;
                gg += swapped ? 0 : nc;
            }
            const int64_t o0 = g0->nb[1]/sizeof(float);
            const int64_t o1 = g1 ? g1->nb[1]/sizeof(float) : o0;
            const dim3 grid((unsigned) ((ne01 + 32*MOE_SK_WARPS - 1)/(32*MOE_SK_WARPS)), (unsigned) ne1, 1);
            const size_t smem = (size_t) MOE_SK_WARPS*32*src0->nb[1] + (size_t) (ne00/QK4_NL)*sizeof(block_q8_1);
            k_moe_iq4nl_smallk<true><<<grid, MOE_SK_WARPS*32, smem, stream>>>((const char *) src0->data, nullptr, ids_d, dst_d,
                (int) (ne00/QK4_NL), (int) ne01, src0->nb[1], src0->nb[2], 0, 0, (int) ne11,
                (int64_t) (dst->nb[2]/ts_dst), (int64_t) (dst->nb[1]/ts_dst), (int64_t) (ids->nb[1]/ggml_type_size(ids->type)),
                sk_v16_on(), xg, gg, o0, o1);
            return;
        }
        if (src1 == glu && g0->type == GGML_TYPE_F32 && (!g1 || g1->type == GGML_TYPE_F32) && ggml_is_contiguous(glu) &&
                ne12 == 1 && ne13 == 1 && ne11a == ne11) {
            glu_q = glu;   // quantized from its inputs below
        } else {
            ggml_cuda_op_swiglu(ctx, glu);
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_1_bytes  = ne13*ne12 * ne11a*ne10_padded * sizeof(block_q8_1)/QK8_1;

    // Reuse the quantized activation when consecutive matmuls share it. In a transformer block
    // q/k/v read one normed input and gate/up read another, so this removes roughly two fifths
    // of all quantize_q8_1 launches. The key covers everything the quantization depends on, and
    // the cache is invalidated at the start of each graph evaluation.
    const int dev = ggml_cuda_get_device();

    // a reshape / whole view of the cached node has the same contents (Flash-Next: the routed experts read the shared expert's
    // input as [K, 1, T]); contents are fixed within a graph evaluation, so the root node + data pointer identify them
    auto q8_root = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] && t->data == t->src[0]->data &&
               ggml_nbytes(t) == ggml_nbytes(t->src[0]) && ggml_is_contiguous(t) && ggml_is_contiguous(t->src[0])) {
            t = t->src[0];
        }
        return t;
    };
    const bool q8_1_hit = (ctx.mmvq_q8_1_src1[dev] == src1 ||
                           (ctx.mmvq_q8_1_src1[dev] != nullptr && q8_root(ctx.mmvq_q8_1_src1[dev]) == q8_root(src1))) &&
                          ctx.mmvq_q8_1_data[dev] == src1_d &&
                          (ctx.mmvq_q8_1_type[dev] == src0->type || q8_1_any_type()) &&
                          ctx.mmvq_q8_1_need[dev] == q8_1_bytes &&
                          ctx.mmvq_q8_1_ptr [dev] != nullptr;

    // the fused swiglu quantization (a down projection's input, read once) goes to its own buffer: in the main slot it evicted the
    // cached activation that the next matmuls share (Flash-Next: the shared expert's down sat between the shared expert's and the
    // routed experts' gate/up, so the routed experts quantized the same input again)
    char * q8_1_glu = nullptr;
    if (glu_q) {
        if (ctx.mmvq_q8_1_glu_cap[dev] < q8_1_bytes) {
            // no cudaFree mid-graph (a device sync: deadlocks against moe-lru copy-engine fills); the old buffer is kept
            CUDA_CHECK(cudaMalloc(&ctx.mmvq_q8_1_glu_ptr[dev], q8_1_bytes + 16));
            ctx.mmvq_q8_1_glu_cap[dev] = q8_1_bytes;
            ctx.mmvq_q8_1_epoch++;
        }
        q8_1_glu = (char *) ctx.mmvq_q8_1_glu_ptr[dev];
    }
    if (!q8_1_hit || glu_q) {
        if (!glu_q && ctx.mmvq_q8_1_cap[dev] < q8_1_bytes) {
            // no cudaFree mid-graph (see above): the outgrown buffer is kept
            // + 16: the Pascal staging reads whole 16-byte units and can run up to 15 bytes past
            // the last block. q8_1_bytes has no slack of its own when ne10 is already a multiple
            // of MATRIX_ROW_PADDING, so without this the read leaves the allocation.
            CUDA_CHECK(cudaMalloc(&ctx.mmvq_q8_1_ptr[dev], q8_1_bytes + 16));
            ctx.mmvq_q8_1_cap[dev] = q8_1_bytes;
            // the pointer just moved; any CUDA graph captured against the old one must be
            // re-captured rather than replayed (see ggml_cuda_graph::mmvq_q8_1_epoch)
            ctx.mmvq_q8_1_epoch++;
        }

        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        if (glu_q) {
            const ggml_tensor * g0 = glu_q->src[0];
            const ggml_tensor * g1 = glu_q->src[1];
            const float * xg = (const float *) g0->data;
            const float * gg = g1 ? (const float *) g1->data : xg;
            if (!g1) {
                const int32_t swapped = ((const int32_t *) glu_q->op_params)[1];
                xg += swapped ? ne10 : 0;
                gg += swapped ? 0 : ne10;
            }
            const int64_t o0 = g0->nb[1]/sizeof(float);
            const int64_t o1 = g1 ? g1->nb[1]/sizeof(float) : o0;
            const dim3 nb((unsigned) ((ne10_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1)/CUDA_QUANTIZE_BLOCK_SIZE), (unsigned) ne11a, 1);
            quantize_q8_1_swiglu<<<nb, CUDA_QUANTIZE_BLOCK_SIZE, 0, stream>>>(xg, gg, (block_q8_1 *) q8_1_glu, o0, o1, ne10, ne10_padded);
        } else {
            quantize_row_q8_1_cuda(src1_d, src1->type, (char *) ctx.mmvq_q8_1_ptr[dev], ne10, s11, s12, s13, ne10_padded, ne11a, ne12, ne13, stream);
            ctx.mmvq_q8_1_src1[dev] = src1;
            ctx.mmvq_q8_1_data[dev] = src1_d;
            ctx.mmvq_q8_1_type[dev] = src0->type;
            ctx.mmvq_q8_1_need[dev] = q8_1_bytes;
        }
    }

    struct { char * get() const { return p; } char * p; } src1_q8_1 { glu_q ? q8_1_glu : (char *) ctx.mmvq_q8_1_ptr[dev] };

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11a*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1a;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (moe_smallk_on() && ids && !fusion && src0->type == GGML_TYPE_IQ4_NL && ne00 % QK4_NL == 0 && ne00/QK4_NL <= MOE_SK_MAXB &&
            src0->nb[1] == (size_t) (ne00/QK4_NL)*18 && src0->nb[1] % 4 == 0 && src0->nb[2] % 4 == 0 && (uintptr_t) src0->data % 4 == 0 &&
            ggml_cuda_info().devices[dev].cc < GGML_CUDA_CC_VOLTA) {
        const dim3 grid((unsigned) ((ne01 + 32*MOE_SK_WARPS - 1)/(32*MOE_SK_WARPS)), (unsigned) nchannels_dst, (unsigned) ncols_dst);
        const size_t smem = (size_t) MOE_SK_WARPS*32*src0->nb[1] + (size_t) (ne00/QK4_NL)*sizeof(block_q8_1);
        k_moe_iq4nl_smallk<false><<<grid, MOE_SK_WARPS*32, smem, stream>>>((const char *) src0->data, (const block_q8_1 *) src1_q8_1.get(), ids_d, dst_d,
            (int) (ne00/QK4_NL), (int) ne01, src0->nb[1], src0->nb[2], stride_col_y, stride_channel_y, (int) nchannels_y,
            stride_col_dst, stride_channel_dst, ids_stride, sk_v16_on());
        return;
    }
    static const bool q8_smallk = [] { const char * e = getenv("GGML_CUDA_Q8_SMALLK"); return !e || atoi(e) != 0; }();
    if (q8_smallk && !fusion && src0->type == GGML_TYPE_Q8_0 && ne00 % QK8_0 == 0 && ne00/QK8_0 <= Q8_SK_MAXB &&
            src0->nb[1] == (size_t) (ne00/QK8_0)*sizeof(block_q8_0) && src0->nb[1] % 4 == 0 && src0->nb[2] % 4 == 0 &&
            (uintptr_t) src0->data % 4 == 0 && ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
            (ids || (ne02 == 1 && ne03 == 1 && ne2 == 1 && ne3 == 1)) &&
            ggml_cuda_info().devices[dev].cc < GGML_CUDA_CC_VOLTA) {
        // 4 warps of 32 staged rows while that fits in 44 KB of shared memory (K <= 320), else fewer
        const int nwarps = (int) std::max<size_t>(1, std::min<size_t>(4, (size_t) 45056 / (32*src0->nb[1])));
        const dim3 grid((unsigned) ((ne01 + 32*nwarps - 1)/(32*nwarps)), (unsigned) (ids ? nchannels_dst : 1), (unsigned) ncols_dst);
        const size_t smem = (size_t) nwarps*32*src0->nb[1] + (size_t) (ne00/QK8_0)*sizeof(block_q8_1);
        k_q8_0_smallk<false><<<grid, nwarps*32, smem, stream>>>((const char *) src0->data, (const block_q8_1 *) src1_q8_1.get(), ids_d, dst_d,
            (int) (ne00/QK8_0), (int) ne01, src0->nb[1], src0->nb[2], stride_col_y, stride_channel_y, (int) nchannels_y,
            stride_col_dst, stride_channel_dst, ids_stride, sk_v16_on());
    } else
    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1.get(), ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);

    if (!ids && ne1a < ne1) {
        // columns [ne1a, ne1) were never written above and hold stale compute-buffer bytes; zero
        // them so ops downstream that read the full width (GDN, conv1d) do not see garbage
        const size_t pad_bytes = (size_t) (ne1 - ne1a) * s1 * ts_dst;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                CUDA_CHECK(cudaMemsetAsync((char *) dst_d + (i3*s3 + i2*s2 + ne1a*s1) * ts_dst, 0, pad_bytes, stream));
            }
        }
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

// Pascal, 17..GGML_CUDA_MMVQ_CHUNK_MAX (default 28) columns of q6_K or q5_K weights (9..16 columns are
// taken first by mmvq-f16.cu's single-launch kernels, see ggml_cuda_mul_mat): short prompts
// and chat turns appended to a cached context. Instead of dequantizing each weight matrix to f16 for
// a 128-column GEMM tile (a flat ~430 ms per pass of this model below 64 columns), run the fp16
// mat-vec kernels of mmvq-f16.cu over balanced column chunks of at most 5, so each chunk computes
// exactly what an MTP verify of that width does. The cost then grows with the column count instead.
// The fold GEMM's planners (gemm-fold.cu) ask ggml_cuda_mmvq_chunked_ok too, so they never plan a
// fusion or prefetch for a matmul this path takes. GGML_CUDA_MMVQ_CHUNK_ALL=1 also chunks the other
// MMVQ types (8 wide, integer q8_1 path: faster, but measurably less accurate than the fold GEMM).
// Above 28 columns the fold GEMM's 32/64-column tiles are faster (pp32 93.3 -> 104.3) and as accurate.
static constexpr int64_t MMVQ_CHUNK_MAX_CHUNKS = 32;

static int64_t ggml_cuda_mmvq_chunk_width(const ggml_type type) {
    return type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K ? 5 : MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmvq_chunked_ok(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const int64_t max_cols = [] {
        const char * s = getenv("GGML_CUDA_MMVQ_CHUNK_MAX");
        return std::min(s ? (int64_t) atoi(s) : (int64_t) 28, 5*MMVQ_CHUNK_MAX_CHUNKS);
    }();
    static const bool all_types = [] { const char * s = getenv("GGML_CUDA_MMVQ_CHUNK_ALL"); return s && atoi(s) != 0; }();
    const int64_t n = src1->ne[1];
    return (all_types || ggml_cuda_mmvq_chunk_width(src0->type) == 5) && n > MMVQ_MAX_BATCH_SIZE && n <= max_cols &&
        GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA &&
        ggml_is_quantized(src0->type) && ggml_cuda_should_use_mmvq(src0->type, cc, 1) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        dst->ne[2] == 1 && dst->ne[3] == 1 && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float);
}

static void ggml_cuda_mul_mat_vec_q_chunks(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cuda_mul_mat_vec_q_chunked(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                     const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_cuda_mmvq_chunked_ok(ggml_cuda_info().devices[ctx.device].cc, src0, src1, dst)) {
        return false;
    }
    ggml_cuda_mul_mat_vec_q_chunks(ctx, src0, src1, dst);
    return true;
}

// A quantized src0 whose rows are a view (non-contiguous) with no non-contiguous fp16 converter cannot
// take the cuBLAS path; the mat-vec kernels read strided rows, so run it as mat-vec column chunks.
bool ggml_cuda_mul_mat_vec_q_chunked_strided(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                             const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t n = src1->ne[1];
    if (!ggml_is_quantized(src0->type) || ggml_is_contiguously_allocated(src0) ||
            !ggml_cuda_should_use_mmvq(src0->type, ggml_cuda_info().devices[ctx.device].cc, 1) ||
            n > ggml_cuda_mmvq_chunk_width(src0->type)*MMVQ_CHUNK_MAX_CHUNKS ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    ggml_cuda_mul_mat_vec_q_chunks(ctx, src0, src1, dst);
    return true;
}

static void ggml_cuda_mul_mat_vec_q_chunks(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t n      = src1->ne[1];
    const int64_t wmax   = ggml_cuda_mmvq_chunk_width(src0->type);
    const int64_t nchunk = (n + wmax - 1)/wmax;
    GGML_ASSERT(nchunk <= MMVQ_CHUNK_MAX_CHUNKS);
    // Both mat-vec paths cache the prepared activation keyed on the src1 tensor's address and data
    // pointer, so each (node, chunk) view gets a fixed address of its own that no other activation reuses.
    static thread_local std::unordered_map<const ggml_tensor *, std::array<ggml_tensor, MMVQ_CHUNK_MAX_CHUNKS>> views;
    auto & v = views[src1];
    int64_t c0 = 0;
    for (int64_t c = 0; c < nchunk; ++c) {
        const int64_t w = (n - c0)/(nchunk - c); // balanced widths, e.g. 16 -> 4+4+4+4
        ggml_tensor & s1 = v[c];
        s1 = *src1;
        s1.ne[1]    = w;
        s1.data     = (char *) src1->data + c0*src1->nb[1];
        s1.view_src = nullptr;
        ggml_tensor d = *dst;
        d.ne[1] = w;
        d.data  = (char *) dst->data + c0*dst->nb[1];
        ggml_cuda_mul_mat_vec_q(ctx, src0, &s1, nullptr, &d);
        c0 += w;
    }
}

// p100-series: SCALE -> SILU -> MUL_MAT (q8_0, K <= 320, one column) in one launch (k_q8_0_smallk<true>); false when not eligible.
bool ggml_cuda_q8_smallk_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * sc, const ggml_tensor * silu, ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * x    = sc->src[0];
    const int dev = ggml_cuda_get_device();
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != silu || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            src0->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(silu) || !ggml_is_contiguous(mm) ||
            silu->ne[1] != 1 || silu->ne[2] != 1 || silu->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src0->ne[0] != silu->ne[0] || src0->ne[0] % QK8_0 != 0 || src0->ne[0]/QK8_0 > Q8_SK_MAXB ||
            src0->nb[1] != (size_t) (src0->ne[0]/QK8_0)*sizeof(block_q8_0) || src0->nb[1] % 4 != 0 || (uintptr_t) src0->data % 4 != 0 ||
            ggml_cuda_info().devices[dev].cc >= GGML_CUDA_CC_VOLTA) {
        return false;
    }
    float scale, bias;
    memcpy(&scale, (const float *) sc->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) sc->op_params + 1, sizeof(float));
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1];
    const int nwarps = (int) std::max<size_t>(1, std::min<size_t>(4, (size_t) 45056 / (32*src0->nb[1])));
    const dim3 grid((unsigned) ((ne01 + 32*nwarps - 1)/(32*nwarps)), 1, 1);
    const size_t smem = (size_t) nwarps*32*src0->nb[1] + (size_t) (ne00/QK8_0)*sizeof(block_q8_1);
    k_q8_0_smallk<true><<<grid, nwarps*32, smem, ctx.stream()>>>((const char *) src0->data, nullptr, nullptr, (float *) mm->data,
        (int) (ne00/QK8_0), (int) ne01, src0->nb[1], src0->nb[2], 0, 0, 1, 0, 0, 0, sk_v16_on(), (const float *) x->data, scale, bias);
    return true;
}

// p100-series: a producer (rms_norm_mul_q8) writes the q8_1 activation of the next one-column MUL_MAT straight into the
// quantized-activation cache; mmvq then finds it (same keys as its own quantization would set)
static size_t mmvq_q8_1_bytes_for(const ggml_tensor * src1) {
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    return src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
}

block_q8_1 * ggml_cuda_mmvq_q8_1_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const int dev = ggml_cuda_get_device();
    const size_t q8_1_bytes = mmvq_q8_1_bytes_for(src1);
    if (ctx.mmvq_q8_1_cap[dev] < q8_1_bytes) {
        // no cudaFree mid-graph (a device sync: deadlocks against moe-lru copy-engine fills): the outgrown buffer is kept
        CUDA_CHECK(cudaMalloc(&ctx.mmvq_q8_1_ptr[dev], q8_1_bytes + 16));
        ctx.mmvq_q8_1_cap[dev] = q8_1_bytes;
        ctx.mmvq_q8_1_epoch++;
    }
    ctx.mmvq_q8_1_src1[dev] = nullptr;   // invalid until marked
    return (block_q8_1 *) ctx.mmvq_q8_1_ptr[dev];
}

void ggml_cuda_mmvq_q8_1_mark(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0) {
    const int dev = ggml_cuda_get_device();
    ctx.mmvq_q8_1_src1[dev] = src1;
    ctx.mmvq_q8_1_data[dev] = (const float *) src1->data;
    ctx.mmvq_q8_1_type[dev] = type_src0;
    ctx.mmvq_q8_1_need[dev] = mmvq_q8_1_bytes_for(src1);
}
