#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
#include "mmvq-f16.cuh"
#include "active-tokens.cuh"
#include "gemm-fold.cuh"
#include "cpy-batch.cuh"
#include "moe-lru.cuh"
#include "ar-rank.cuh"
#include "tile-mm.cuh"
#include "hc-mix.cuh"
#include "concat.cuh"
#include "scale.cuh"
#include "getrows.cuh"
#include "cpy.cuh"

#include <cstring>
#include <atomic>
#include <unordered_set>
#include <unistd.h>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal; the MoE gate/up/GLU (MUL_MAT_ID) is tried there with
    // GGML_CUDA_PASCAL_FUSE_MMID=1 (dense MUL_MAT stays unfused)
    static const bool pascal_mmid = [] { const char * e = getenv("GGML_CUDA_PASCAL_FUSE_MMID"); return e && atoi(e) != 0; }();
    static const bool pascal_mm = [] { const char * e = getenv("GGML_CUDA_PASCAL_FUSE_MM"); return e && atoi(e) != 0; }();
    if (cc <= GGML_CUDA_CC_PASCAL && !(pascal_mmid && tensor->op == GGML_OP_MUL_MAT_ID) && !(pascal_mm && tensor->op == GGML_OP_MUL_MAT)) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}


static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// p100-series #18 (p100-optimizations 316e911e8 / 5ea43a7d9): the GDN decode pre-ops in its kernel
static bool ggml_cuda_gdn_state_rows_ok(const ggml_tensor * rows, const ggml_tensor * gdn) {
    const ggml_tensor * s = gdn->src[5];
    return rows->op == GGML_OP_GET_ROWS && rows->type == GGML_TYPE_F32 && rows->src[0]->type == GGML_TYPE_F32 &&
        rows->src[1]->type == GGML_TYPE_I32 && ggml_nrows(rows) == 1 && rows->src[0]->nb[0] == sizeof(float) &&
        gdn->op == GGML_OP_GATED_DELTA_NET && gdn->type == GGML_TYPE_F32 && s->view_src == rows && s->view_offs == 0 &&
        ggml_is_contiguous(s) && ggml_nelements(s) == ggml_nelements(rows) && gdn->src[2]->ne[3] == 1 &&
        gdn->src[2]->ne[2] <= 32;
}

static void ggml_cuda_gdn_set_state_rows(ggml_cuda_gated_delta_net_fused_cache & cache, const ggml_tensor * rows) {
    cache.state_src        = (const float *) rows->src[0]->data;
    cache.state_ids        = (const int *) rows->src[1]->data;
    cache.state_row_stride = rows->src[0]->nb[1] / sizeof(float);
}

// true if nodes[idx] is not a graph output and all its uses are by nodes[lo..hi]
static bool ggml_cuda_uses_within(const ggml_cgraph * cgraph, int idx, int lo, int hi) {
    const ggml_tensor * t = cgraph->nodes[idx];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int n = 0;
    for (int j = lo; j <= hi; ++j) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            n += cgraph->nodes[j]->src[s] == t;
        }
    }
    return n == ggml_node_get_use_count(cgraph, idx);
}

// indices of the next n nodes after node_idx that are not views/no-ops (in a small window)
static int ggml_cuda_next_real_nodes(const ggml_cgraph * cgraph, int node_idx, int * idx, int n) {
    int found = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j <= node_idx + 32 && found < n; ++j) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            idx[found++] = j;
        }
    }
    return found;
}

// the memory of a and b overlaps
static bool ggml_cuda_memory_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// The decode pre-ops of gated_delta_net (S_v = 128, one sequence, up to 32 tokens) run inside its kernel:
//   q, k: scale(rms_norm(x)) (build_gdn_l2_norm), state = get_rows(cache)
// RMS_NORM(q) SCALE RMS_NORM(k) SCALE GET_ROWS GATED_DELTA_NET, views between. The gate and beta are computed before
// the chain on their usual path (the models build them first, where the gate/beta mat-vec fusion takes both), so the
// only arithmetic moved into the kernel is the l2 norm, done in the order of the rms_norm kernel (bit-identical).
// GGML_CUDA_FUSE_GDN_PRE=0 disables.
//
// The submitted version also folded the gate and sigmoid(beta) and ran the alpha and b mat-vecs ahead of the plan.
// The allocator had put b in alpha's buffer (free again after the skipped ADD), so b overwrote alpha before the
// kernel read it: KLD 0.09-0.22 at decode, invisible to prefill perplexity and to a test whose alpha and b are inputs.
// The kernel output still runs ahead of the plan, so it must not overlap anything the kernel reads.
static int ggml_cuda_try_gdn_fusion(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_FUSE_GDN_PRE");
        return !s || atoi(s) != 0;
    }();
    if (!enabled || cgraph->nodes[i]->op != GGML_OP_RMS_NORM || ggml_cuda_info().devices[cuda_ctx->device].warp_size != 32) {
        return 0;
    }
    constexpr int n_win = 8;
    int idx[n_win];
    idx[0] = i;
    const int n = 1 + ggml_cuda_next_real_nodes(cgraph, i, idx + 1, n_win - 1);
    auto at = [&](int p) { return p < n ? cgraph->nodes[idx[p]] : nullptr; };

    const ggml_tensor * rq   = at(0);
    const ggml_tensor * sq   = at(1);
    const ggml_tensor * rk   = at(2);
    const ggml_tensor * sk   = at(3);
    const ggml_tensor * rows = at(4);
    ggml_tensor *       gdn  = at(5);
    if (!gdn || !rows) {
        return 0;
    }
    const int last = idx[5];

    if (!ggml_cuda_gdn_state_rows_ok(rows, gdn) || gdn->src[2]->ne[0] != 128 || gdn->src[3]->ne[0] != 1) {
        return 0;
    }

    // q and k: scale(rms_norm(x), 1/sqrt(128)) over 128 columns, same eps and scale
    const ggml_tensor * q = rq->src[0];
    const ggml_tensor * k = rk->src[0];
    if (rk->op != GGML_OP_RMS_NORM || sq->op != GGML_OP_SCALE || sk->op != GGML_OP_SCALE || sq->src[0] != rq ||
        sk->src[0] != rk || gdn->src[0] != sq || gdn->src[1] != sk || rq->type != GGML_TYPE_F32 ||
        rk->type != GGML_TYPE_F32 || sq->type != GGML_TYPE_F32 || sk->type != GGML_TYPE_F32 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || q->ne[0] != 128 || !ggml_are_same_shape(q, k) ||
        !ggml_are_same_stride(q, k) || !ggml_is_contiguous_rows(q) ||
        ggml_get_op_params_f32(rq, 0) != ggml_get_op_params_f32(rk, 0) ||
        ggml_get_op_params_f32(sq, 0) != ggml_get_op_params_f32(sk, 0) ||
        ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f) {
        return 0;
    }

    for (int j = i; j < last; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, last)) {
            return 0;
        }
    }

    // the kernel output is written ahead of the plan: disjoint from q, k, v, g and beta
    for (int r = 0; r < 5; ++r) {
        const ggml_tensor * t = r == 0 ? q : r == 1 ? k : gdn->src[r];
        if (ggml_cuda_memory_overlaps(gdn, t)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, last, cache);
    ggml_cuda_gdn_set_state_rows(cache, rows);
    cache.q        = q;
    cache.k        = k;
    cache.l2_eps   = ggml_get_op_params_f32(rq, 0);
    cache.l2_scale = ggml_get_op_params_f32(sq, 0);
    ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
    return last - i + skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// p100-series: the fused top-k MoE router rounds differently from the unfused softmax / argsort / get_rows / norm chain, and for
// batches of more than TOPK_MOE_ROWS_PER_BLOCK rows the fusion was refused whenever its outputs overlapped a live input -- so which
// path ran depended on where the allocator put the router logits. Flash-Next's output then changed with buffer placement (first
// request after load != later ones; upstream #31243 moved the layout). Instead of falling back, stage the outputs in pool memory and
// copy them into place after the kernel has read everything: always fused, placement-independent. GGML_CUDA_TOPK_MOE_STAGE=0 = old
// fallback.
static bool ggml_cuda_topk_moe_fused_or_staged(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx, int n_ops,
                                               const int * out_nodes, const ggml_tensor * logits, ggml_tensor * weights, ggml_tensor * ids,
                                               const ggml_tensor * denom, const ggml_tensor * scale, const ggml_tensor * bias,
                                               const ggml_cuda_topk_moe_args & args) {
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, n_ops, out_nodes, 2, /*is_topk_moe=*/true)) {
        ggml_cuda_op_topk_moe(ctx, logits, weights, ids, denom, scale, bias, args);
        return true;
    }
    static const bool stage = [] { const char * e = getenv("GGML_CUDA_TOPK_MOE_STAGE"); return !e || atoi(e) != 0; }();
    if (!stage) {
        return false;
    }
    // ids is a view into the argsort-shaped buffer (row stride n_expert): copy its whole span, which the unfused argsort writes too
    const size_t nb_w = ggml_nbytes(weights);
    const size_t nb_i = ggml_nbytes(ids);
    ggml_cuda_pool_alloc<char> w_tmp(ctx.pool(), nb_w);
    ggml_cuda_pool_alloc<char> i_tmp(ctx.pool(), nb_i);
    ggml_tensor w_staged = *weights;
    ggml_tensor i_staged = *ids;
    w_staged.data = w_tmp.ptr;
    i_staged.data = i_tmp.ptr;
    ggml_cuda_op_topk_moe(ctx, logits, &w_staged, &i_staged, denom, scale, bias, args);
    CUDA_CHECK(cudaMemcpyAsync(weights->data, w_tmp.ptr, nb_w, cudaMemcpyDeviceToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(ids->data,     i_tmp.ptr, nb_i, cudaMemcpyDeviceToDevice, ctx.stream()));
    return true;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            // an in-place MUL (prefill) is itself a view: ggml then points its views at the MUL's source with the offsets added
            const ggml_tensor * vsrc = weighted->view_src ? weighted->view_src : weighted;
            const size_t        voff = weighted->view_src ? weighted->view_offs : 0;
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != vsrc ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != voff + (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    // in place: the views' source is the expert products themselves (outside the subgraph), which the fused kernel reads anyway; the
    // generic check refuses any outside view source, so check the rest of it here (no outside uses, no graph outputs inside)
    bool fusable = false;
    if (first->view_src == experts && mul_count == 1) {
        fusable = true;
        for (int k = 0; k < node_count && fusable; ++k) {
            const ggml_tensor * nd = cgraph->nodes[node_idx + k];
            if (nd->op != ops[k] || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { fusable = false; break; }
            if (k == node_count - 1) break;
            if (nd->flags & GGML_TENSOR_FLAG_OUTPUT) { fusable = false; break; }
            int uses = 0;
            for (int j = k + 1; j < node_count; ++j)
                for (int q = 0; q < GGML_MAX_SRC; ++q) uses += cgraph->nodes[node_idx + j]->src[q] == nd;
            if (uses != ggml_node_get_use_count(cgraph, node_idx + k)) fusable = false;
        }
    } else {
        fusable = ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1);
    }
    if (!fusable) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    // p100-series: SCALE -> SILU (ggml_cuda_op_scale_silu checks types and contiguity)
    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        return ggml_get_unary_op(cgraph->nodes[node_idx + 1]) == GGML_UNARY_OP_SILU;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
// GET_ROWS that gathers recurrent states whose only consumer, through reshape views, is a gated delta
// net's state input: skip it and let the kernel read the rows in place (gated_delta_net.cuh).
// GGML_CUDA_GDN_GATHER=0 turns it off.
bool ggml_cuda_try_gdn_state_gather(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_GDN_GATHER");
        return !s || atoi(s) != 0;
    }();
    const ggml_tensor * node = cgraph->nodes[i];
    if (!enabled || node->op != GGML_OP_GET_ROWS || (node->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            node->type != GGML_TYPE_F32 || node->src[0]->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_I32 ||
            node->src[0]->nb[0] != sizeof(float) || !ggml_is_contiguous(node) || !ggml_is_contiguous(node->src[1]) ||
            node->ne[2] != 1 || node->ne[3] != 1 || node->src[0]->ne[2] != 1 || node->src[0]->ne[3] != 1 ||
            node->src[1]->ne[0] != node->ne[1]) {
        static const bool dbg = getenv("GGML_CUDA_GDN_GATHER_DEBUG") != nullptr;
        if (dbg && node->op == GGML_OP_GET_ROWS && strstr(node->src[0]->name, "cache_s")) {
            fprintf(stderr, "gdn gather %s: shape/type checks fail (flags %d, ne %lld %lld %lld, src0 ne2 %lld)\n", node->name, node->flags,
                    (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->src[0]->ne[2]);
        }
        return false;
    }
    // one sequence only: with several, the delta net's blocks for one sequence can read a state row
    // that another sequence's blocks write (the gather's source rows are cache cells, and the new states
    // go back into the cache), which the chunked kernel does. Multi-slot prefill read wrong states:
    // KLD 0.044 against one sequence at a time, 0.0019 with the copy (OPTLOG multi-slot).
    if (node->ne[1] != 1) {
        return false;
    }
    const ggml_tensor * aliases[8] = { node };
    int n_alias = 1;
    auto is_alias = [&](const ggml_tensor * t) {
        for (int a = 0; a < n_alias; ++a) {
            if (t == aliases[a]) {
                return true;
            }
        }
        return false;
    };
    const ggml_tensor * gdn = nullptr;
    int gdn_j = -1;
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        bool uses = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] && is_alias(n->src[k])) {
                uses = true;
            }
        }
        if (n->view_src && is_alias(n->view_src)) {
            uses = true;
        }
        // the states_all gather (llama-graph build_rs) also has an empty view for the extra states of a
        // single-sequence ubatch, and a copy of it: those read nothing
        if (!uses || ggml_nelements(n) == 0) {
            continue;
        }
        if ((n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) && n->view_offs == 0 &&
                ggml_nbytes(n) == ggml_nbytes(node) && ggml_is_contiguous(n) && !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            if (n_alias == 8) {
                return false;
            }
            aliases[n_alias++] = n;
            continue;
        }
        if (n->op == GGML_OP_CONCAT && gdn == nullptr && is_alias(n->src[0]) && !is_alias(n->src[1]) &&
                ggml_get_op_params_i32(n, 0) == 0 && n->ne[0] <= 64 && n->type == GGML_TYPE_F32) {
            gdn = n; // the narrow dim-0 concat kernel reads src0 rows through the index (concat.cu)
            gdn_j = j;
            continue;
        }
        if (n->op == GGML_OP_GATED_DELTA_NET && gdn == nullptr && is_alias(n->src[5])) {
            // the state input only (rs_replay's pending k/v/gb gathers are src 6..8 and stay copies)
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (k == 5) {
                    continue;
                }
                if (n->src[k] && is_alias(n->src[k])) {
                    return false;
                }
            }
            gdn = n;
            gdn_j = j;
            continue;
        }
        static const bool dbg = getenv("GGML_CUDA_GDN_GATHER_DEBUG") != nullptr;
        if (dbg) {
            fprintf(stderr, "gdn gather %s: consumer %s %s blocks it\n", node->name, ggml_op_desc(n), n->name);
        }
        return false; // any other consumer needs the gathered copy
    }
    if (gdn == nullptr) {
        static const bool dbg = getenv("GGML_CUDA_GDN_GATHER_DEBUG") != nullptr;
        if (dbg) {
            fprintf(stderr, "gdn gather %s: no consumer found\n", node->name);
        }
        return false;
    }
    // The consumer reads the index tensor when it runs, not when this GET_ROWS would have. The graph allocator frees
    // the index after its last consumer in the graph, which is this GET_ROWS for the last recurrent layer: the memory
    // is then reused before the consumer runs and it reads a garbage row (illegal address, 4claps' Qwen3.6-35B-A3B
    // decode at depth >= 1024). Read the index in place only while it provably stays live; otherwise snapshot it.
    const int32_t * idx_d = (const int32_t *) node->src[1]->data;
    {
        const ggml_tensor * ids = node->src[1];
        // Only an output (or a view of one) is safe from reuse: ggml-alloc frees input-flagged tensors after their last
        // consumer too, and the scheduler flags its split-input copies ("<backend>#<name>#<copy>") input + output only
        // with pipeline parallelism (n_copies > 1). Under -sm tensor with one copy, the meta backend's per-device graph
        // is one segment and its index copy is ordinary memory: treating it as live read a reused row index in the
        // first decode (illegal address, Qwen3.6-35B-A3B tg on 2 cards). So: live = output or a later user in this graph.
        bool live = (ids->flags & GGML_TENSOR_FLAG_OUTPUT) || (ids->view_src && (ids->view_src->flags & GGML_TENSOR_FLAG_OUTPUT));
        for (int k = gdn_j + 1; k < cgraph->n_nodes && !live; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (n->view_src == ids) {
                live = true;
            }
            for (int s = 0; s < GGML_MAX_SRC && !live; ++s) {
                if (n->src[s] == ids || (n->src[s] && n->src[s]->view_src == ids)) {
                    live = true;
                }
            }
        }
        if (!live) {
            // Not provably live: keep the in-place read, but give the consumer its own copy of the (one-sequence) index,
            // a 4-byte device copy instead of the 1 MiB state GET_ROWS. The buffer is per context and persistent, so a
            // captured CUDA graph replays the same addresses; slots are handed out in graph order and reset per graph.
            static const bool dbg = getenv("GGML_CUDA_GDN_GATHER_DEBUG") != nullptr;
            const int64_t n_idx = ggml_nelements(ids);
            if (cuda_ctx->gdn_idx_snap == nullptr) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(cuda_ctx->stream(), &st));
                if (st == cudaStreamCaptureStatusNone) {
                    ggml_cuda_set_device(cuda_ctx->device);
                    CUDA_CHECK(cudaMalloc(&cuda_ctx->gdn_idx_snap, ggml_backend_cuda_context::gdn_idx_snap_cap * sizeof(int32_t)));
                }
            }
            if (cuda_ctx->gdn_idx_snap == nullptr || cuda_ctx->gdn_idx_snap_n + n_idx > ggml_backend_cuda_context::gdn_idx_snap_cap) {
                if (dbg) {
                    fprintf(stderr, "gdn gather %s: index %s not live after the consumer and no snapshot slot\n", node->name, ids->name);
                }
                return false;
            }
            idx_d = cuda_ctx->gdn_idx_snap + cuda_ctx->gdn_idx_snap_n;
            cuda_ctx->gdn_idx_snap_n += (int) n_idx;
            CUDA_CHECK(cudaMemcpyAsync((void *) idx_d, ids->data, n_idx * sizeof(int32_t), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
        }
    }
    ggml_cuda_gdn_gather_register(gdn, (const float *) node->src[0]->data, idx_d, node->src[0]->nb[1] / sizeof(float));
    return true;
}

// p100-series measuring aid: GGML_CUDA_AB_FILE=<path>: ggml_cuda_ab_alt() is true while that file exists (checked every 50 ms),
// so an A/B of a code path can alternate inside one server (dec128.py ABFILE). Off (false) without the variable.
bool ggml_cuda_ab_alt() {
    static const char * path = getenv("GGML_CUDA_AB_FILE");
    if (path == nullptr) {
        return false;
    }
    static std::atomic<int64_t> last_us{0};
    static std::atomic<bool> val{false};
    const int64_t now = ggml_time_us();
    if (now - last_us.load(std::memory_order_relaxed) > 50000) {
        last_us.store(now, std::memory_order_relaxed);
        val.store(access(path, F_OK) == 0, std::memory_order_relaxed);
    }
    return val.load(std::memory_order_relaxed);
}


// p100-series: MoE prefill gate and up MUL_MAT_IDs (same activations, same ids) in one tile launch: one activation prep, one sort and
// tile list, twice the row blocks (Flash-Next IQ3_S M = 320 per GPU: 2 x 12.5 ms -> ~22.7 ms). Every output as computed alone.
// Nodes between the two (the up weights' LRU assembly) that do not read the gate's output run first. GGML_CUDA_TMM_GU (knob) = 0: off
static int ggml_cuda_try_fuse_gate_up(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * g = cgraph->nodes[i];
    if (g->op != GGML_OP_MUL_MAT_ID || g->src[1]->ne[2] <= 32 || ggml_knob_i32("GGML_CUDA_TMM_GU", 1) == 0) {
        return 0;
    }
    static const bool lru_host = [] { const char * e = getenv("LLAMA_MOE_LRU_HOST"); return e && atoi(e) >= 0; }();
    if (lru_host) {
        return 0;
    }
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 3; ++j) {
        ggml_tensor * u = cgraph->nodes[j];
        if (u->op == GGML_OP_MUL_MAT_ID && u->src[1] == g->src[1] && u->src[2] == g->src[2] && (u->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            bool u_tmp = false;
            for (int k = i + 1; k < j; ++k) {
                const ggml_tensor * n = cgraph->nodes[k];
                for (int q = 0; q < GGML_MAX_SRC; ++q) {
                    if (n->src[q] == g || (n->src[q] && n->src[q]->view_src == g)) {
                        return 0;
                    }
                }
                if (n->view_src == g || n->op == GGML_OP_MUL_MAT_ID) {
                    return 0;
                }
            }
            // the pair runs the up (and the nodes between) at the gate's position: the allocator placed them by the original order, so
            // what they write may sit on what the gate reads (its assembled weights are freed after the gate). Pair only when nothing
            // written early overlaps the gate's inputs or output
            {
                auto ovl = [](const ggml_tensor * x, const ggml_tensor * y) {
                    if (x == nullptr || y == nullptr || x->data == nullptr || y->data == nullptr) {
                        return false;
                    }
                    const char * x0 = (const char *) x->data, * y0 = (const char *) y->data;
                    return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
                };
                const ggml_tensor * gread[4] = { g->src[0], g->src[1], g->src[2], g };
                // the up's own output may sit on the gate's inputs (written through a temp buffer then, below), never on the gate's output
                for (const ggml_tensor * r : gread) {
                    if (ovl(u, r)) {
                        u_tmp = true;
                    }
                }
                if (ovl(u, g)) {
                    return 0;
                }
                for (int k = i + 1; k < j; ++k) {
                    const ggml_tensor * w = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(w)) {
                        continue;
                    }
                    for (const ggml_tensor * r : gread) {
                        if (ovl(w, r)) {
                            return 0;
                        }
                    }
                }
            }
            // the graph loop's per-node expert-cache steps (ggml_cuda_graph_compute): for the nodes between and for the up matmul
            auto lru_pre = [&](const int k) {
                if (ctx->n_lru_pending > 0) {
                    ggml_cuda_lru_wait_srcs(*ctx, cgraph, k);
                }
                if (ctx->lru_ovl_active) {
                    ggml_cuda_lru_ovl_guard(*ctx, cgraph, k);
                }
            };
            for (int k = i + 1; k < j; ++k) {
                ggml_tensor * n = cgraph->nodes[k];
                if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_cuda_is_view_or_noop(n)) {
                    continue;
                }
                lru_pre(k);
                if (n->op == GGML_OP_LRU_ASSEMBLE && ggml_cuda_lru_async_enabled()) {
                    ggml_cuda_lru_assemble_async(*ctx, n);
                } else if (!ggml_cuda_compute_forward(*ctx, n)) {
                    GGML_ABORT("gate/up pair: node %s (%s) failed", n->name, ggml_op_name(n->op));
                }
            }
            lru_pre(j);
            ggml_cuda_lru_ce_pending_wait(*ctx, g->src[0]->data);
            ggml_cuda_lru_ce_pending_wait(*ctx, u->src[0]->data);
            ggml_cuda_pool_alloc<char> u_buf(ctx->pool());
            ggml_tensor u_alt = *u;
            if (u_tmp) {
                if (!ggml_is_contiguous(u)) {
                    return 0;
                }
                u_alt.data = u_buf.alloc(ggml_nbytes(u));
            }
            if (ggml_cuda_tile_mm_id_try(*ctx, g->src[0], g->src[1], g->src[2], g, u->src[0], u_tmp ? &u_alt : u)) {
                if (u_tmp) {
                    CUDA_CHECK(cudaMemcpyAsync(u->data, u_alt.data, ggml_nbytes(u), cudaMemcpyDeviceToDevice, ctx->stream()));
                }
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    GGML_LOG_INFO("%s: MoE gate/up in one launch (%s, %lld tokens, %d node(s) between)\n", __func__,
                                  ggml_type_name(g->src[0]->type), (long long) g->src[1]->ne[2], j - i - 1);
                }
                return j - i;
            }
            // refused: compute both alone. With nodes between (already run), the gate runs here and the loop resumes at the up
            if (j == i + 1) {
                return 0;
            }
            if (!ggml_cuda_compute_forward(*ctx, g)) {
                GGML_ABORT("gate/up pair: gate %s failed", g->name);
            }
            return j - i - 1;
        }
    }
    return 0;
}

// p100-series: a balanced tree of CONCATs (qwen4exp's gathered-attention chunk outputs, 32 a 4096-token ubatch) as one pass: every
// leaf is copied straight into the root's buffer instead of each tree level copying everything again (~5 full copies). Only when
// the run of CONCAT nodes starting at i forms a tree whose inner nodes are used by their parent alone, all contiguous f32/f16 of one
// type, joined along their outermost non-1 dimension (so a leaf is one contiguous byte range of the root). Byte-identical (copies).
// GGML_CUDA_CONCAT_TREE (knob, default 1) = 0: off. (back-to-back trees once hung a 2-GPU run: the walk must cover the whole run)
static int ggml_cuda_try_fuse_concat_tree(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_CONCAT || ggml_knob_i32("GGML_CUDA_CONCAT_TREE", 1) == 0) {
        return 0;
    }
    int j = i;
    while (j + 1 < cgraph->n_nodes && cgraph->nodes[j + 1]->op == GGML_OP_CONCAT) {
        j++;
    }
    if (j == i) {
        return 0;
    }
    ggml_tensor * root = cgraph->nodes[j];
    std::unordered_set<const ggml_tensor *> inner;
    for (int k = i; k <= j; ++k) {
        inner.insert(cgraph->nodes[k]);
    }
    const int dim = ggml_get_op_params_i32(root, 0);
    // the root's dims above `dim` must be 1 (a leaf is then one contiguous range), every node contiguous and of one type
    for (int d = dim + 1; d < GGML_MAX_DIMS; ++d) {
        if (root->ne[d] != 1) {
            return 0;
        }
    }
    std::vector<const ggml_tensor *> leaves;
    bool ok = true;
    size_t n_walked = 0;   // inner nodes reached from the root: all of the run, or the run holds more than one tree
    std::function<void(const ggml_tensor *)> walk = [&](const ggml_tensor * t) {
        if (!ok) return;
        if (inner.count(t)) {
            n_walked++;
            if (ggml_get_op_params_i32(t, 0) != dim || !ggml_is_contiguous(t) || t->type != root->type) { ok = false; return; }
            walk(t->src[0]);
            walk(t->src[1]);
        } else {
            if (!ggml_is_contiguous(t) || t->type != root->type) { ok = false; return; }
            leaves.push_back(t);
        }
    };
    walk(root);
    // (two trees back to back -- the chunk outputs' and the QSA selection's small index concats -- would leave the first one's
    // nodes skipped but never written: their readers then gathered garbage rows, which hung a 2-GPU run)
    if (!ok || (int) leaves.size() < 3 || n_walked != inner.size()) {
        return 0;
    }
    // inner nodes other than the root: used once (by their parent), not graph outputs
    for (int k = i; k < j; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, k) != 1) {
            return 0;
        }
    }
    size_t off = 0;
    for (const ggml_tensor * l : leaves) {
        const size_t nb = ggml_nbytes(l);
        // a leaf must not overlap the root (the allocator could have reused a dead leaf's memory for it otherwise)
        const char * r0 = (const char *) root->data, * l0 = (const char *) l->data;
        if (l0 < r0 + ggml_nbytes(root) && r0 < l0 + nb) {
            return 0;
        }
        off += nb;
    }
    if (off != ggml_nbytes(root)) {
        return 0;
    }
    off = 0;
    for (const ggml_tensor * l : leaves) {
        CUDA_CHECK(cudaMemcpyAsync((char *) root->data + off, l->data, ggml_nbytes(l), cudaMemcpyDeviceToDevice, ctx->stream()));
        off += ggml_nbytes(l);
    }
    return j - i;
}

// p100-series: the routed experts' SWIGLU folded into the down projection's activation prep (tile MUL_MAT_ID, prompt ubatches):
// silu(gate) * up computed where the prep reads its input, so the swiglu kernel and its [n_ff, n_used, n_tokens] tensor go.
// The same products as unary_gated_op_kernel; GGML_CUDA_TMM_GLU (knob) = 0: off
static int ggml_cuda_try_fuse_glu_mmid(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * glu = cgraph->nodes[i];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32 || glu->src[1] == nullptr ||
            ggml_get_op_params_i32(glu, 1) != 0 || i + 1 >= cgraph->n_nodes || ggml_knob_i32("GGML_CUDA_TMM_GLU", 1) == 0) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i + 1];
    const ggml_tensor * g = glu->src[0], * u = glu->src[1];
    if (mm->op != GGML_OP_MUL_MAT_ID || mm->src[1] != glu || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) || mm->src[1]->ne[2] <= 32 ||
            !ggml_node_has_n_uses(cgraph, i, 1) || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || !ggml_are_same_shape(g, glu) || !ggml_are_same_shape(u, glu) ||
            g->nb[1] != u->nb[1] || g->nb[2] != u->nb[2] || g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) ||
            glu->ne[1] == 1) {
        return 0;
    }
    if (ctx->n_lru_pending > 0) {
        ggml_cuda_lru_wait_srcs(*ctx, cgraph, i + 1);
    }
    if (ctx->lru_ovl_active) {
        ggml_cuda_lru_ovl_guard(*ctx, cgraph, i + 1);
    }
    ggml_cuda_lru_ce_pending_wait(*ctx, mm->src[0]->data);
    if (!ggml_cuda_tile_mm_id_try(*ctx, mm->src[0], g, mm->src[2], mm, nullptr, nullptr, u)) {
        return 0;
    }
    return 1;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, outs, 2) ||
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    {
        const int skip = ggml_cuda_try_fuse_glu_mmid(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }
    {
        const int skip = ggml_cuda_try_fuse_concat_tree(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }
    {
        const int skip = ggml_cuda_try_fuse_gate_up(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    // p100-series: routed experts' SWIGLU -> IQ4_NL down projection (one token): the SWIGLU is applied inside the short-row
    // kernel (mmvq.cu, bit-identical). GGML_CUDA_FUSE_MOE_DOWN=0: off, =ab: only while GGML_CUDA_AB_FILE exists
    {
        static const int fuse_down = [] { const char * e = getenv("GGML_CUDA_FUSE_MOE_DOWN"); return !e ? 1 : strcmp(e, "ab") == 0 ? 2 : atoi(e) != 0; }();
        ggml_tensor * node = cgraph->nodes[i];
        if (fuse_down != 0 && node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->type == GGML_TYPE_F32 &&
                i + 1 < cgraph->n_nodes && (fuse_down == 2 ? ggml_cuda_ab_alt() : true)) {
            ggml_tensor * mm = cgraph->nodes[i + 1];
            // MUL_MAT_ID (routed experts, one token) or a one-column quantized MUL_MAT (shared-expert down, GDN output): the
            // latter's SWIGLU goes into the q8_1 quantization
            const bool is_id = mm->op == GGML_OP_MUL_MAT_ID && mm->ne[2] == 1;
            const bool is_mm = mm->op == GGML_OP_MUL_MAT && mm->ne[1] == 1 && ggml_is_quantized(mm->src[0]->type);
            // weights whose matmul once declined the handover (another path, e.g. the fp16 one-column path of q5_K):
            // not offered again, so that matmul is not run twice per token (one host thread per device: thread-local)
            static thread_local std::unordered_set<const ggml_tensor *> declined;
            if ((is_id || is_mm) && mm->src[1] == node && ggml_node_get_use_count(cgraph, i) == 1 &&
                    !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && declined.find(mm->src[0]) == declined.end()) {
                ggml_cuda_mmvq_set_glu(node);
                if (is_id) {
                    ggml_cuda_mul_mat_id(*cuda_ctx, mm);
                } else {
                    ggml_cuda_mul_mat(*cuda_ctx, mm->src[0], mm->src[1], mm);
                }
                if (!ggml_cuda_mmvq_take_glu_consumed()) {
                    // the matmul did not go through mmvq: it read a stale src1, redo it after the SWIGLU
                    static bool warned = false;
                    if (!warned) {
                        warned = true;
                        GGML_LOG_WARN("%s: SWIGLU handover not taken by %s (%s), redone unfused\n", __func__, mm->name, ggml_op_name(mm->op));
                    }
                    declined.insert(mm->src[0]);
                    ggml_cuda_op_swiglu(*cuda_ctx, node);
                    // both activation caches may hold a conversion of the stale src1 (the fp16 one broke the 27B
                    // Q5_K_M at decode: PPL 2.65 -> 494039, its one-column q5_K matmul declines the handover)
                    cuda_ctx->mmvq_q8_1_src1[ggml_cuda_get_device()] = nullptr;
                    ggml_cuda_mmvq_f16_invalidate(*cuda_ctx);
                    if (is_id) {
                        ggml_cuda_mul_mat_id(*cuda_ctx, mm);
                    } else {
                        ggml_cuda_mul_mat(*cuda_ctx, mm->src[0], mm->src[1], mm);
                    }
                }
                return 1;
            }
        }
    }

    // p100-series MoE expert cache: the gate/up/down LRU fills of a layer (same fill list, consecutive) in one launch (always:
    // the copy-engine path needs the three kinds together)
    {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_LRU_FILL && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 1]->src[0] == node->src[0] &&
                cgraph->nodes[i + 2]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 2]->src[0] == node->src[0]) {
            ggml_cuda_lru_fill_n(*cuda_ctx, &cgraph->nodes[i], 3);
            return 2;
        }
    }
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    // the fused norm kernels launch ne[2] x ne[3] blocks too; past the grid limit the plain ops run chunked
    {
        const ggml_tensor * n0 = cgraph->nodes[i];
        if ((n0->op == GGML_OP_NORM || n0->op == GGML_OP_RMS_NORM || n0->op == GGML_OP_L2_NORM ||
             n0->op == GGML_OP_ADD) && ggml_cuda_norm_too_wide(n0)) {
            return 0;
        }
    }

    // consecutive same-shape copies between the same two tensors (delta-net conv-state snapshots)
    if (cgraph->nodes[i]->op == GGML_OP_CPY) {
        const int n_skip = ggml_cuda_try_cpy_batch(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    ggml_tensor * node = cgraph->nodes[i];

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            const bool inplace = node->view_src != nullptr;   // the unfused graph rounds each product: keep that (the seq kernel)
            if (!inplace && ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
            // p100-series: refused for aliasing (prefill: the MUL is in place on the expert outputs): one pass with the unfused
            // graph's rounding instead of a MUL and n_used - 1 ADDs over the [n_embd, n_used, n_tokens] products (Flash-Next 4096-token
            // ubatch: ~4.3 -> ~1 ms a layer). GGML_CUDA_FUSE_MOE_SUM (knob) = 0: unfused
            if (ggml_knob_i32("GGML_CUDA_FUSE_MOE_SUM", 1) != 0) {
                // the unfused graph frees the router weights after the MUL, so an ADD output may sit on them as well as on the products
                auto overlaps = [&](const ggml_tensor * t) {
                    const char * d0 = (const char *) match.dst->data, * t0 = (const char *) t->data;
                    return d0 < t0 + ggml_nbytes(t) && t0 < d0 + ggml_nbytes(match.dst);
                };
                const bool alias = overlaps(match.experts) || overlaps(match.weights);
                ggml_cuda_op_moe_weighted_reduction_seq(*cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, alias);
                return match.node_count - 1;
            }
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        const int nodes_to_skip = ggml_cuda_try_gdn_fusion(cuda_ctx, cgraph, i);
        if (nodes_to_skip > 0) {
            return nodes_to_skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_topk_moe_fused_or_staged(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, denom, scale, bias, args)) {
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_topk_moe_fused_or_staged(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, denom, scale, bias, args)) {
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // residual ADD -> RMS_NORM -> MUL (the next pre-norm). The sum stays a graph output of its own
    // (it is the next residual), so this is not a plain chain for ggml_can_fuse: the norm and the
    // multiply must be its only consumers of the intermediate norm. GGML_CUDA_FUSE_ADD_NORM=0 disables.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        static const bool add_norm_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_ADD_NORM");
            return s == nullptr || atoi(s) != 0;
        }();
        ggml_tensor * rms = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        if (add_norm_on && rms->op == GGML_OP_RMS_NORM && rms->src[0] == node &&
                mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) &&
                (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
                !(i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                  (cgraph->nodes[i + 3]->src[0] == mul || cgraph->nodes[i + 3]->src[1] == mul)) &&
                ggml_cuda_op_add_rms_norm_mul(*cuda_ctx, node, rms, mul)) {
            return 2;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // RMS_NORM -> MUL(w), then MUL_MAT(z) -> SILU -> MUL(norm): run the matmul first, then the norm
    // with the silu gate in its epilogue (qwen35's gated norm). GGML_CUDA_FUSE_NORM_GATE=0 disables.
    if (node->op == GGML_OP_RMS_NORM && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        static const bool ng_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_NORM_GATE");
            return s == nullptr || atoi(s) != 0;
        }();
        const int n = cgraph->n_nodes;
        auto next = [&](int j) {
            for (++j; j < n; ++j) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                    return j;
                }
            }
            return -1;
        };
        ggml_tensor * mulw = cgraph->nodes[i + 1];
        const int jm = ng_on ? next(i + 1) : -1, js = jm < 0 ? -1 : next(jm), jo = js < 0 ? -1 : next(js);
        if (jo > 0) {
            ggml_tensor * mm = cgraph->nodes[jm], * sl = cgraph->nodes[js], * mo = cgraph->nodes[jo];
            auto base = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
            // The fused order runs the matmul before the norm, but the allocator planned memory for the
            // graph order: once the norm has read x, x's buffer is free and the matmul's output may be put
            // there. Running the matmul first would then overwrite x before the norm reads it. Which
            // buffers alias depends on the tensor sizes, so it broke only some ubatch sizes (256..384
            // tokens: PPL ~10^4). Likewise the output may take x's buffer: fine in place with the same
            // layout (each block reads its whole row before writing it), not otherwise.
            auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
                return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
            };
            const ggml_tensor * xin = node->src[0];
            auto same = [](const ggml_tensor * a, const ggml_tensor * b) {
                return a->data == b->data && ggml_are_same_shape(a, b) && ggml_are_same_stride(a, b);
            };
            const bool alias_ok = !overlap(mm, xin) &&
                (!overlap(mo, mm)  || same(mo, mm)) &&
                (!overlap(mo, xin) || same(mo, xin));
            if (mm->op == GGML_OP_MUL_MAT && sl->op == GGML_OP_UNARY && ggml_get_unary_op(sl) == GGML_UNARY_OP_SILU &&
                    mo->op == GGML_OP_MUL && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) && (sl->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    (mo->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    base(sl->src[0]) == mm && sl->src[0]->view_offs == 0 && ggml_is_contiguous(sl->src[0]) &&
                    ((mo->src[0] == sl && mo->src[1] == mulw) || (mo->src[1] == sl && mo->src[0] == mulw)) &&
                    base(mm->src[0]) != node && base(mm->src[1]) != node && base(mm->src[0]) != mulw && base(mm->src[1]) != mulw &&
                    ggml_node_get_use_count(cgraph, i + 1) == 1 && ggml_node_get_use_count(cgraph, js) == 1 &&
                    !(mulw->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sl->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    alias_ok && ggml_cuda_op_rms_norm_mul_silu_gate(*cuda_ctx, node, mulw, sl->src[0], mo, true)) {
                GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, mm));
                ggml_cuda_op_rms_norm_mul_silu_gate(*cuda_ctx, node, mulw, sl->src[0], mo, false);
                return jo - i;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        // p100-series: when a one-column quantized MUL_MAT reads the result next, the norm also writes its q8_1 activation
        // (GGML_CUDA_NORM_Q8=0: off, =ab: only while GGML_CUDA_AB_FILE exists)
        static const int norm_q8 = [] { const char * e = getenv("GGML_CUDA_NORM_Q8"); return !e ? 1 : strcmp(e, "ab") == 0 ? 2 : atoi(e) != 0; }();
        ggml_tensor * mul = cgraph->nodes[i + 1];
        if (norm_q8 != 0 && (norm_q8 == 2 ? ggml_cuda_ab_alt() : true) &&
                ggml_cuda_info().devices[ggml_cuda_get_device()].cc < GGML_CUDA_CC_VOLTA) {
            for (int j = i + 2; j < cgraph->n_nodes && j < i + 6; ++j) {
                ggml_tensor * t = cgraph->nodes[j];
                if (t->op != GGML_OP_MUL_MAT || t->src[1]->data != mul->data) {
                    continue;
                }
                const ggml_tensor * s1 = t->src[1];
                if (ggml_is_quantized(t->src[0]->type) && s1->type == GGML_TYPE_F32 && ggml_is_contiguous(s1) && s1->ne[1] == 1 &&
                        s1->ne[2] == 1 && s1->ne[3] == 1 && s1->ne[0] == ggml_nelements(mul) && s1->ne[0] % MATRIX_ROW_PADDING == 0 &&
                        t->ne[1] == 1) {
                    block_q8_1 * q8 = ggml_cuda_mmvq_q8_1_reserve(*cuda_ctx, s1);
                    if (ggml_cuda_op_rms_norm_mul_q8(*cuda_ctx, node, mul, q8)) {
                        ggml_cuda_mmvq_q8_1_mark(*cuda_ctx, s1, t->src[0]->type);
                        return 1;
                    }
                }
                break;
            }
        }
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // The FFN's gate and up matvecs and their SWIGLU, in one launch (verify widths, fp16 path):
    //   MUL_MAT(up) -> MUL_MAT(gate) -> GLU(SWIGLU, gate, up), in either matvec order, views between.
    if (node->op == GGML_OP_MUL_MAT && ggml_is_quantized(node->src[0]->type) && node->ne[0] >= 3072 &&
            node->ne[1] >= 2 && node->ne[1] <= MMVQ_F16_MAX_COLS) {
        const int n = cgraph->n_nodes;
        auto next = [&](int j) {
            for (++j; j < n; ++j) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                    return j;
                }
            }
            return -1;
        };
        const int j2 = next(i), jg = j2 < 0 ? -1 : next(j2);
        if (jg > 0) {
            ggml_tensor * mm2 = cgraph->nodes[j2], * glu = cgraph->nodes[jg];
            if (mm2->op == GGML_OP_MUL_MAT && glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    ggml_get_op_params_i32(glu, 1) == 0 && glu->src[1] != nullptr &&
                    ((glu->src[0] == node && glu->src[1] == mm2) || (glu->src[0] == mm2 && glu->src[1] == node)) &&
                    mm2->src[1] == node->src[1] && ggml_are_same_shape(node, mm2) &&
                    ggml_node_get_use_count(cgraph, i) == 1 && ggml_node_get_use_count(cgraph, j2) == 1 &&
                    !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(mm2->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor * mm_gate = glu->src[0], * mm_up = glu->src[1];
                if (ggml_cuda_mmvq_f16_glu(*cuda_ctx, mm_gate, mm_up, glu, ggml_cuda_active_cols(node->src[1]->ne[1]))) {
                    return jg - i;
                }
            }
        }
    }

    // shared expert gate: MUL_MAT(f32 [K, 1]) -> SIGMOID -> MUL(v, sigmoid), one token, in one launch (views between allowed)
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32 && node->ne[0] == 1 && node->ne[1] == 1 &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        const int n = cgraph->n_nodes;
        auto next = [&](int j) {
            for (++j; j < n; ++j) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                    return j;
                }
            }
            return -1;
        };
        const int js = next(i), jm = js < 0 ? -1 : next(js);
        if (jm > 0) {
            ggml_tensor * sg = cgraph->nodes[js], * mul = cgraph->nodes[jm];
            auto is_of = [](const ggml_tensor * v, const ggml_tensor * t) {
                for (; v; v = v->view_src) { if (v == t) return true; }
                return false;
            };
            if (sg->op == GGML_OP_UNARY && ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && is_of(sg->src[0], node) &&
                    ggml_nelements(sg) == 1 && mul->op == GGML_OP_MUL && is_of(mul->src[1], sg) && !is_of(mul->src[0], sg) &&
                    !(sg->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                // node and sg (and their views) read only by sg / mul
                bool ok = true;
                for (int j = 0; j < n && ok; ++j) {
                    const ggml_tensor * t = cgraph->nodes[j];
                    if (t == sg || t == mul || ggml_cuda_is_view_or_noop(t)) {
                        continue;
                    }
                    for (int k = 0; k < GGML_MAX_SRC; ++k) {
                        if (t->src[k] && (is_of(t->src[k], node) || is_of(t->src[k], sg))) {
                            ok = false;
                        }
                    }
                }
                if (ok && ggml_cuda_mmvf_gate_mul(*cuda_ctx, node, mul->src[0], mul)) {
                    return jm - i;
                }
            }
        }
    }

    // The delta net's alpha/beta matvecs and what follows them, in one launch:
    //   MUL_MAT(alpha) -> ADD(dt) -> SOFTPLUS -> MUL(a) = gate,  MUL_MAT(beta) -> SIGMOID = beta
    // (views between them allowed). Every intermediate must be consumed only inside the group.
    if (node->op == GGML_OP_MUL_MAT && (node->src[0]->type == GGML_TYPE_Q6_K || node->src[0]->type == GGML_TYPE_F32) && node->ne[0] < 256) {
        const int n = cgraph->n_nodes;
        auto next = [&](int j) {
            for (++j; j < n; ++j) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                    return j;
                }
            }
            return -1;
        };
        auto same_mem = [](const ggml_tensor * v, const ggml_tensor * t) { // v: t, or a contiguous view of all of t
            return v == t || (v->data == t->data && ggml_is_contiguous(v) && ggml_nelements(v) == ggml_nelements(t) &&
                              v->type == t->type);
        };
        const int ja = next(i), jsp = ja < 0 ? -1 : next(ja), jm = jsp < 0 ? -1 : next(jsp), jb = jm < 0 ? -1 : next(jm),
                  js = jb < 0 ? -1 : next(jb);
        if (js > 0) {
            ggml_tensor * add = cgraph->nodes[ja], * sp = cgraph->nodes[jsp], * mul = cgraph->nodes[jm];
            ggml_tensor * mmb = cgraph->nodes[jb], * sg = cgraph->nodes[js];
            if (add->op == GGML_OP_ADD && sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
                    mul->op == GGML_OP_MUL && mmb->op == GGML_OP_MUL_MAT && sg->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && sp->src[0] == add &&
                    (mul->src[0] == sp || mul->src[1] == sp) && same_mem(sg->src[0], mmb) &&
                    (same_mem(add->src[0], node) || same_mem(add->src[1], node))) {
                const ggml_tensor * bvec = same_mem(add->src[0], node) ? add->src[1] : add->src[0];
                const ggml_tensor * mvec = mul->src[0] == sp ? mul->src[1] : mul->src[0];
                // intermediates (and their views) consumed only within (i, js], never outputs
                const ggml_tensor * inter[4] = { node, add, sp, mmb };
                auto is_inter = [&](const ggml_tensor * t) {
                    for (; t; t = t->view_src) {
                        for (const ggml_tensor * x : inter) {
                            if (t == x) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                bool ok = ggml_are_same_shape(add, sp) && ggml_are_same_shape(sp, mul) && ggml_nelements(add) == ggml_nelements(node);
                for (int j = 0; j < n && ok; ++j) {
                    const ggml_tensor * t = cgraph->nodes[j];
                    if (j >= i && j <= js && t != mul && t != sg && is_inter(t) && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        ok = false;
                    }
                    if (j > i && j <= js) {
                        continue;
                    }
                    for (int k = 0; k < GGML_MAX_SRC && ok; ++k) {
                        if (t->src[k] && is_inter(t->src[k])) {
                            ok = false;
                        }
                    }
                    if (t->view_src && is_inter(t->view_src) && j > js) {
                        ok = false;
                    }
                }
                if (ok && (node->src[0]->type == GGML_TYPE_F32 ?
                           ggml_cuda_mmvf_gdn_gate(*cuda_ctx, node, mmb, bvec, mvec, mul, sg) :
                           ggml_cuda_mmvq_f16_gdn_gate(*cuda_ctx, node, mmb, bvec, mvec, mul, sg,
                                                       ggml_cuda_active_cols(node->src[1]->ne[1])))) {
                    return js - i;
                }
            }
        }
    }

    // single-token decode: CONCAT -> CPY of its tail (the conv state update) ... SSM_CONV -> SILU, one launch.
    // The state ops of the delta net sit between the CPY and the SSM_CONV, so CONCAT and CPY are skipped
    // here and the fused kernel runs at the SSM_CONV (where its output buffer is live); nothing in between
    // may read the concat or touch the conv-state cache. GGML_CUDA_FUSE_CONV_DECODE=0 disables.
    if (node->op == GGML_OP_CONCAT && node->ne[0] == 4 && node->ne[2] == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        static const bool cd_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_CONV_DECODE");
            return s == nullptr || atoi(s) != 0;
        }();
        int j = i + 1;
        while (cd_on && j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        ggml_tensor * cpy = cd_on && j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        if (cpy && cpy->op == GGML_OP_CPY && (cpy->flags & GGML_TENSOR_FLAG_COMPUTE) && cpy->src[0]->view_src == node) {
            const auto root = [](const ggml_tensor * t) { while (t && t->view_src) { t = t->view_src; } return t; };
            const ggml_tensor * cache = root(cpy->src[1]);
            int k = -1;
            for (int q = j + 1; q < cgraph->n_nodes && q < j + 64; ++q) {
                const ggml_tensor * n = cgraph->nodes[q];
                if (n->op == GGML_OP_SSM_CONV && n->src[0] == node) {
                    k = q;
                    break;
                }
                bool touches = root(n) == cache || root(n) == node;
                for (int sidx = 0; sidx < GGML_MAX_SRC && !touches; ++sidx) {
                    touches = n->src[sidx] && (root(n->src[sidx]) == node || root(n->src[sidx]) == cache);
                }
                if (touches && !ggml_cuda_is_view_or_noop(n)) {
                    break;
                }
            }
            if (k > 0 && k + 1 < cgraph->n_nodes &&
                    ggml_cuda_can_fuse(cgraph, k, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
                    ggml_cuda_ssm_conv_decode_fused_ok(node, cpy, cgraph->nodes[k], cgraph->nodes[k + 1])) {
                ggml_cuda_conv_decode_pending()[cgraph->nodes[k]] = { node, cpy };
                return j - i;
            }
        }
    }
    if (node->op == GGML_OP_SSM_CONV) {
        auto & pending = ggml_cuda_conv_decode_pending();
        auto it = pending.find(node);
        if (it != pending.end()) {
            const auto [cat, cpy] = it->second;
            pending.erase(it);
            GGML_ASSERT(ggml_cuda_op_ssm_conv_decode_fused(*cuda_ctx, cat, cpy, node, cgraph->nodes[i + 1]));
            return 1;
        }
    }

    // CONCAT -> CPY of its tail (the conv state update, views between): one launch.
    // GGML_CUDA_FUSE_CONCAT_CPY=0 disables.
    if (node->op == GGML_OP_CONCAT) {
        static const bool cc_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_CONCAT_CPY");
            return s == nullptr || atoi(s) != 0;
        }();
        int j = i + 1;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (cc_on && j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CPY && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                ggml_cuda_op_concat_cpy(*cuda_ctx, node, cgraph->nodes[j])) {
            return j - i;
        }
    }

    // ADD (row bias) -> SOFTPLUS -> MUL (row scale): the delta net's gate. GGML_CUDA_FUSE_GATE=0 disables.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
        static const bool gate_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_GATE");
            return s == nullptr || atoi(s) != 0;
        }();
        const enum ggml_op ops_g[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        if (gate_on && ggml_can_fuse(cgraph, i, ops_g, 3) &&
                ggml_cuda_op_add_softplus_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            return 2;
        }
    }

    // RMS_NORM -> SCALE (the gated delta net's l2 norm of q and k). GGML_CUDA_FUSE_NORM_SCALE=0 disables.
    if (node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE) {
        static const bool norm_scale_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_NORM_SCALE");
            return s == nullptr || atoi(s) != 0;
        }();
        const enum ggml_op ops_ns[2] = { GGML_OP_RMS_NORM, GGML_OP_SCALE };
        // the q and k l2 norms back to back (views between them): one launch for both
        if (norm_scale_on && ggml_can_fuse(cgraph, i, ops_ns, 2)) {
            int j = i + 2;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j + 1 < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RMS_NORM && cgraph->nodes[j + 1]->op == GGML_OP_SCALE &&
                    cgraph->nodes[j]->src[0] != cgraph->nodes[i + 1] && cgraph->nodes[j]->src[0]->view_src != cgraph->nodes[i + 1] &&
                    ggml_can_fuse(cgraph, j, ops_ns, 2) &&
                    ggml_cuda_op_rms_norm_scale2(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[j], cgraph->nodes[j + 1])) {
                return j + 1 - i;
            }
        }
        if (norm_scale_on && ggml_can_fuse(cgraph, i, ops_ns, 2) &&
                ggml_cuda_op_rms_norm_scale(*cuda_ctx, node, cgraph->nodes[i + 1])) {
            return 1;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        // p100-series: + the next hyper-connection norm (RMS_NORM of the hc_post output rows, MUL by the [n_embd, hc] weight) in the
        // same kernel, same bits (dsv4-hc.cu). GGML_CUDA_HC_POST_RMS (knob) = 0: off
        ggml_tensor * hp = cgraph->nodes[i + 3];
        // the norm may follow a reshape / view of the hc_post output (prefill graphs): skip those no-op nodes
        int ir = i + 4;
        while (ir < cgraph->n_nodes && ir <= i + 6 && ggml_cuda_is_view_or_noop(cgraph->nodes[ir])) {
            ir++;
        }
        if (ir + 1 < cgraph->n_nodes && ggml_knob_i32("GGML_CUDA_HC_POST_RMS", 1) != 0) {
            ggml_tensor * rn = cgraph->nodes[ir];
            ggml_tensor * mn = cgraph->nodes[ir + 1];
            const ggml_tensor * rsrc = rn->src[0];
            if (rn->op == GGML_OP_RMS_NORM && mn->op == GGML_OP_MUL && (rn->flags & GGML_TENSOR_FLAG_COMPUTE) && (mn->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    rsrc != nullptr && rsrc->data == hp->data && ggml_are_same_shape(rsrc, hp) && ggml_is_contiguous(rsrc) && ggml_is_contiguous(hp) &&
                    (mn->src[0] == rn || mn->src[1] == rn) && ggml_node_has_n_uses(cgraph, ir, 1) && !(rn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_cuda_op_dsv4_hc_post_rms(*cuda_ctx, hp, node, cgraph->nodes[i + 2], rn, mn)) {
                return ir + 1 - i;   // through the MUL (the view nodes between are no-ops)
            }
        }
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, hp, node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // p100-series: SCALE -> SILU (GGML_CUDA_FUSE_SCALE_SILU=0: off)
    static const bool fuse_scale_silu = [] { const char * e = getenv("GGML_CUDA_FUSE_SCALE_SILU"); return !e || atoi(e) != 0; }();
    // ... and with the q8_0 short-row matvec that consumes it (hyper-connection up): GGML_CUDA_FUSE_HC_UP=0: off
    // (=ab: only while GGML_CUDA_AB_FILE exists)
    static const int fuse_hc_up = [] { const char * e = getenv("GGML_CUDA_FUSE_HC_UP"); return !e ? 1 : strcmp(e, "ab") == 0 ? 2 : atoi(e) != 0; }();
    if (fuse_scale_silu && (fuse_hc_up == 2 ? ggml_cuda_ab_alt() : fuse_hc_up != 0) && i + 2 < cgraph->n_nodes &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
            ggml_node_get_use_count(cgraph, i + 1) == 1 && !(cgraph->nodes[i + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_cuda_q8_smallk_scale_silu(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 2;
    }
    if (fuse_scale_silu && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
            ggml_cuda_op_scale_silu(*cuda_ctx, node, cgraph->nodes[i + 1])) {
        return 1;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
