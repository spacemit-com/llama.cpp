#include "models.h"

void llama_model_qwen3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 28: type = hparams.n_embd == 1024 ? LLM_TYPE_0_6B : LLM_TYPE_1_7B; break;
        case 36: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_8B; break;
        case 40: type = LLM_TYPE_14B; break;
        case 64: type = LLM_TYPE_32B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // output rerank head
    cls_out = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), {n_embd, hparams.n_cls_out}, TENSOR_NOT_REQUIRED);

    // output embedding projection
    dense_2_out_layers   = create_tensor(tn(LLM_TENSOR_DENSE_2_OUT, "weight"), {n_embd, hparams.n_embd_out()}, TENSOR_NOT_REQUIRED);
    dense_2_out_layers_b = create_tensor(tn(LLM_TENSOR_DENSE_2_OUT, "bias"),   {hparams.n_embd_out()        }, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_qwen3::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_backbone();

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_qwen3::graph::build_backbone() {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            const llama_rope_params q_rope = model.get_rope_params(cparams, il);
            const float kq_scale = hparams.f_attention_scale == 0.0f ?
                1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

            const bool use_ime2_fa = mctx && mctx->uses_native_kv_layout() && !cparams.training;
            if (use_ime2_fa) {
                // The IME2 prefill path writes Q directly in its K8 layout and
                // fuses K/V normalization, RoPE and optional packed-cache writes.
                const float q_fa_scale = hparams.attn_soft_cap ?
                    kq_scale / hparams.f_attn_logit_softcapping : kq_scale;

                const int64_t q_panels = (n_tokens + 15) / 16;
                const int64_t q_dense_elems = n_embd_head * n_head * n_tokens;
                const int64_t q_packed_elems = n_embd_head * n_head * q_panels * 16;
                ggml_tensor * q_packed_storage = ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, q_dense_elems + q_packed_elems);
                ggml_tensor * q_packed_view = ggml_view_3d(ctx0, q_packed_storage, n_embd_head, n_head, n_tokens,
                    n_embd_head * sizeof(ggml_fp16_t), n_embd_head * n_head * sizeof(ggml_fp16_t), 0);
                ggml_tensor * q_packed = ggml_view_3d(ctx0, q_packed_storage, n_embd_head, n_head, n_tokens,
                    n_embd_head * sizeof(ggml_fp16_t), n_embd_head * n_head * sizeof(ggml_fp16_t), 0);
                q_packed->op = GGML_OP_CPY;
                q_packed->src[0] = Qcur;
                q_packed->src[1] = q_packed_view;
                q_packed->src[2] = model.layers[il].attn_q_norm;
                q_packed->src[3] = inp_pos;
                q_packed->src[4] = q_rope.factors;
                const int32_t packed_q_magic = GGML_SPACEMIT_FA_PACKED_Q_MAGIC;
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_PARAM,
                       &packed_q_magic, sizeof(packed_q_magic));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_SCALE_PARAM,
                       &q_fa_scale, sizeof(q_fa_scale));
                const float q_eps = hparams.f_norm_rms_eps;
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_EPS_PARAM,
                       &q_eps, sizeof(q_eps));
                auto set_q_param_i32 = [&](int index, int32_t value) {
                    memcpy(q_packed->op_params + index, &value, sizeof(value));
                };
                set_q_param_i32(GGML_SPACEMIT_FA_PACKED_Q_N_DIMS_PARAM, q_rope.n_rot);
                set_q_param_i32(GGML_SPACEMIT_FA_PACKED_Q_MODE_PARAM, q_rope.type);
                set_q_param_i32(GGML_SPACEMIT_FA_PACKED_Q_N_CTX_ORIG_PARAM, q_rope.n_ctx_orig);
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_FREQ_BASE_PARAM,
                       &q_rope.freq_base, sizeof(q_rope.freq_base));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_FREQ_SCALE_PARAM,
                       &q_rope.freq_scale, sizeof(q_rope.freq_scale));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_EXT_FACTOR_PARAM,
                       &q_rope.ext_factor, sizeof(q_rope.ext_factor));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_ATTN_FACTOR_PARAM,
                       &q_rope.attn_factor, sizeof(q_rope.attn_factor));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_BETA_FAST_PARAM,
                       &q_rope.beta_fast, sizeof(q_rope.beta_fast));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_BETA_SLOW_PARAM,
                       &q_rope.beta_slow, sizeof(q_rope.beta_slow));
                memcpy(q_packed->op_params + GGML_SPACEMIT_FA_PACKED_Q_SECTIONS_PARAM,
                       hparams.rope_sections.data(), sizeof(int32_t) * 4);
                Qcur = q_packed;

                const bool use_packed_cache = mctx->uses_kv_layout_append();
                const bool produce_packed = mctx->is_initial_prefill() || use_packed_cache;
                Kcur = build_fa_packed_k(Kcur, model.layers[il].attn_k_norm, inp_pos,
                        q_rope, hparams.f_norm_rms_eps, il, produce_packed, use_packed_cache);
                Vcur = build_fa_packed_v(Vcur, il, produce_packed, use_packed_cache);
            } else {
                Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
                cb(Qcur, "Qcur_normed", il);
                Qcur = build_rope(Qcur, inp_pos, il);

                Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
                cb(Kcur, "Kcur_normed", il);
                Kcur = build_rope(Kcur, inp_pos, il);
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    return cur;
}
