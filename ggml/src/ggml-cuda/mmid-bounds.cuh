#pragma once
#include "common.cuh"

// expert-bounds variant of ggml_cuda_launch_mm_ids_helper (mmid-bounds.cu), used by the tile GEMM
void ggml_cuda_launch_mm_ids_helper_bounds(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream);
