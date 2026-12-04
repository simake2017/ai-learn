/* =============================================================================
 * backward.c - 解析梯度（手写反向传播）
 *
 * ① 定位
 *    与 c/matrix.c / layernorm.c / activations.c / attention.c 一一对应的反向算子，
 *    外加把各层串起来的 gpt_backward。梯度全部累加进 Grads，调用方先 zero_grads。
 *
 * ② 源码锚点
 *    前向：c/matrix.c:19 matmul_forward / :48 residual_forward
 *          c/layernorm.c:19 layernorm_forward
 *          c/activations.c:21 gelu_forward / :31 softmax_forward / :64 crossentropy_forward
 *          c/attention.c:19 attention_forward（因果掩码只看 t2<=t）
 *          c/model.c:215 block_forward / :262 gpt_forward
 *    对照：c/autodiff.c:3 compute_numerical_grads（中心差分，作为对拍 oracle 保留）
 *
 * ③ 动机（为什么值得写这 600 行）
 *    ★ 数值梯度每步要 2×参数量 次前向：120 万参数模型一步 240 万次前向，训练不可用。
 *      解析梯度每步 = 1 次前向 + 1 次反向，代价与参数量同阶但常数小两个数量级，
 *      这才谈得上「用三国演义训练」。
 *    ★ 快不等于对：所有算子先用 compute_numerical_grads 逐参数对拍
 *      （test/test_13_backward.c，相对误差 < 1e-3），确认无误后才进训练循环。
 *    ★ 前向的三处「原地覆盖」是反向的暗礁，已在 model.c 里改成存快照：
 *      最终 LN 原地写 x（用 x_hist[L]）、GELU 原地（fch_gelu 单独存）、
 *      proj 覆盖注意力输出（att_raw 单独存）。少了任何一份，对应的权重梯度就是错的。
 *
 * ④ demo（test/test_13_backward.c 实测）
 *    abab 夹具（V=2,T=8,L=1,NH=2,C=8，1032 参数）：全部参数相对误差 < 1e-3
 *    2 层配置（V=7,T=5,L=2,NH=2,C=8）：全过，验证层间梯度串联
 * =============================================================================
 */

#include "transformer.h"

/* ===== matmul: y = x @ W^T + b ============================================
 * 前向 c/matrix.c:19。
 * ★ dinp 是**覆盖写**：每次调用都算「这一层的输入梯度」，写满整块；
 *   同一块暂存缓冲区跨层复用也不会串味（累加语义会要求每个调用点先清零，
 *   漏一处就是整网错误 —— 第一版就栽在这里）。
 * ★ dweight/dbias 是**累加**：wte 同时被输出头和词嵌入使用，两份梯度必须相加；
 *   Grads 由 gpt_backward 开头统一清零。
 */
void matmul_backward(float* dinp, float* dweight, float* dbias,
                     const float* dout, const float* inp, const float* weight,
                     int B, int T, int C, int OC) {
    for (int bt = 0; bt < B * T; bt++) {
        for (int i = 0; i < C; i++) dinp[bt * C + i] = 0.0f;
        for (int o = 0; o < OC; o++) {
            float d = dout[bt * OC + o];
            if (dbias) dbias[o] += d;
            for (int i = 0; i < C; i++) {
                dinp[bt * C + i] += d * weight[o * C + i];
                dweight[o * C + i] += d * inp[bt * C + i];
            }
        }
    }
}

/* ===== residual: out = a + b，两边各拿一份 dout ========================== */
void residual_backward(float* dinp1, float* dinp2, const float* dout, int N) {
    for (int i = 0; i < N; i++) {
        dinp1[i] += dout[i];
        dinp2[i] += dout[i];
    }
}

/* ===== LayerNorm（前向 c/layernorm.c:19）==================================
 * n_i = (x_i - mean) * rstd,  y_i = n_i * g_i + b_i
 * dx_i = rstd/C * (C*dn_i - Σ_j dn_j - n_i * Σ_j dn_j*n_j),  dn_i = dy_i * g_i
 * ★ 两遍扫描：第一遍只累两个和，第二遍才写 dx[i] —— 所以 dinp 可以就是 dout 本身。
 */
void layernorm_backward(float* dinp, float* dweight, float* dbias,
                        const float* dout, const float* inp, const float* weight,
                        int B, int T, int C) {
    const float eps = 1e-5f;
    for (int bt = 0; bt < B * T; bt++) {
        const float* x = inp + bt * C;
        const float* dy = dout + bt * C;
        float* dx = dinp + bt * C;

        float mean = 0.0f;
        for (int i = 0; i < C; i++) mean += x[i];
        mean /= C;

        float var = 0.0f;
        for (int i = 0; i < C; i++) {
            float d = x[i] - mean;
            var += d * d;
        }
        var /= C;
        float rstd = 1.0f / sqrtf(var + eps);

        float sum_dn = 0.0f, sum_dn_n = 0.0f;
        for (int i = 0; i < C; i++) {
            float n = (x[i] - mean) * rstd;
            float dn = dy[i] * weight[i];
            sum_dn += dn;
            sum_dn_n += dn * n;
        }
        for (int i = 0; i < C; i++) {
            float n = (x[i] - mean) * rstd;
            float dn = dy[i] * weight[i];
            float dxv = rstd / C * (C * dn - sum_dn - n * sum_dn_n);
            /* ★ 先取 dy[i] 再写 dx[i]：dinp 允许与 dout 是同一块内存（原地回溯），
             *   写反顺序会让 dweight/dbias 吃到刚被覆盖的值。 */
            dweight[i] += dy[i] * n;
            dbias[i] += dy[i];
            dx[i] = dxv;
        }
    }
}

/* ===== GELU（前向 c/activations.c:21）=====================================
 * y = 0.5x(1+tanh(u)), u = c(x + b x^3)
 * dy/dx = 0.5(1+tanh(u)) + 0.5x(1-tanh²u)·c(1+3b x²)
 * ★ 用 x 现算 tanh，不缓存：省一份激活，代价是一次 tanhf（比多读一片内存便宜）。
 */
static inline float gelu_deriv(float x) {
    const float c = 0.7978845608f;   /* sqrt(2/π) */
    const float b = 0.044715f;
    float u = c * (x + b * x * x * x);
    float t = tanhf(u);
    float du = c * (1.0f + 3.0f * b * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
}

void gelu_backward(float* dinp, const float* dout, const float* inp, int N) {
    for (int i = 0; i < N; i++) dinp[i] = dout[i] * gelu_deriv(inp[i]);
}

/* ===== 多头因果注意力（前向 c/attention.c:19）=============================
 * 逐 (b,h,t) 行：
 *   dv[t2] += att[t2] * dout
 *   datt[t2] = dout · v[t2]
 *   dpreatt[t2] = att[t2] * (datt[t2] - Σ_j att[j]*datt[j])   （softmax 反向）
 *   dq += Σ dpreatt[t2] * k[t2] * scale
 *   dk[t2] += dpreatt[t2] * q * scale
 * ★ 掩码区（t2>t）att 恒为 0，反向天然为 0，不必特判。
 */
void attention_backward(float* dinp, const float* dout,
                        const float* inp, const float* att,
                        int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    float* datt = (float*)malloc((size_t)T * sizeof(float));
    if (!datt) { fprintf(stderr, "OOM: attention_backward\n"); exit(1); }

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t = 0; t < T; t++) {
                const float* q = inp + b * T * C3 + t * C3 + h * hs;
                const float* att_row = att + ((b * NH + h) * T + t) * T;
                const float* dout_row = dout + b * T * C + t * C + h * hs;
                float* dq = dinp + b * T * C3 + t * C3 + h * hs;

                /* 第一遍：datt 与 softmax 反向需要的加权和 */
                float datt_sum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* v = inp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
                    float s = 0.0f;
                    for (int i = 0; i < hs; i++) s += dout_row[i] * v[i];
                    datt[t2] = s;
                    datt_sum += att_row[t2] * s;
                }

                /* 第二遍：dQ / dK / dV */
                for (int t2 = 0; t2 <= t; t2++) {
                    float dpreatt = att_row[t2] * (datt[t2] - datt_sum);
                    if (dpreatt == 0.0f && att_row[t2] == 0.0f) continue;

                    float* dv = dinp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
                    float* dk = dinp + b * T * C3 + t2 * C3 + h * hs + C;
                    const float* k = inp + b * T * C3 + t2 * C3 + h * hs + C;

                    for (int i = 0; i < hs; i++) {
                        dv[i] += att_row[t2] * dout_row[i];
                        dq[i] += dpreatt * k[i] * scale;
                        dk[i] += dpreatt * q[i] * scale;
                    }
                }
            }
        }
    }
    free(datt);
}

/* ===== Embedding（前向 c/model.c:198）：同一行 token 在 B 个句子里共享 =====
 * dwte[token_id] 要按出现次数累加；dwpe 按位置累加。
 */
void embedding_backward(float* dwte, float* dwpe, const float* dout,
                        const int* inputs, int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int id = inputs[b * T + t];
            const float* d = dout + (b * T + t) * C;
            float* dwte_row = dwte + id * C;
            float* dwpe_row = dwpe + t * C;
            for (int c = 0; c < C; c++) {
                dwte_row[c] += d[c];
                dwpe_row[c] += d[c];
            }
        }
    }
}

/* ===== softmax + 交叉熵：一步求到 logits 的梯度 ===========================
 * loss = -log p[target]，dlogits = (p - onehot(target)) / (B*T)
 * ★ 除 B*T 是因为前向的 mean_loss 对 B*T 个位置取了平均。
 */
void softmax_crossentropy_backward(float* dlogits, const float* probs,
                                   const int* targets, int B, int T, int V) {
    float inv = 1.0f / (float)(B * T);
    for (int bt = 0; bt < B * T; bt++) {
        int target = targets[bt];
        for (int v = 0; v < V; v++) {
            float p = probs[bt * V + v] - (v == target ? 1.0f : 0.0f);
            dlogits[bt * V + v] = p * inv;
        }
    }
}

/* ===== 整网反向 ==========================================================
 * 前提：刚跑过 gpt_forward，且 Grads 已 zero_grads。
 * 顺序与 gpt_forward 严格相反：
 *   loss → logits → 最终 LN → 逐层（MLP → LN2 → 残差 → proj → attn → QKV → LN1）→ embedding
 * ★ 每层的 x 输入取 x_hist[l]：层内 x 被原地改写，直接读 acts.x 拿到的是最后一层的输出。
 */
static void ensure_bwd_buffers(GPT* model, int B, int T, int C, int V) {
    int need = B * T * V + 16 * B * T * C;
    if (model->num_bwd >= need && model->bwd_memory != NULL) return;
    free(model->bwd_memory);
    model->bwd_memory = (float*)malloc((size_t)need * sizeof(float));
    if (!model->bwd_memory) { fprintf(stderr, "OOM: backward buffers\n"); exit(1); }
    model->num_bwd = need;
}

void gpt_backward(GPT* model, const int* inputs, const int* targets) {
    int B = model->batch_size, T = model->seq_len;
    int C = model->config.n_embd, V = model->config.vocab_size;
    int NH = model->config.n_head, L = model->config.n_layer;
    int BTC = B * T * C;

    ensure_bwd_buffers(model, B, T, C, V);
    float* cur = model->bwd_memory;
    float* dlogits = cur; cur += B * T * V;
    float* dx      = cur; cur += BTC;
    float* dln1    = cur; cur += BTC;
    float* dqkv    = cur; cur += 3 * BTC;
    float* dattn   = cur; cur += BTC;
    float* dres2   = cur; cur += BTC;
    float* dln2    = cur; cur += BTC;
    float* dfch    = cur; cur += 4 * BTC;
    float* dgelu   = cur; cur += 4 * BTC;

    zero_grads(&model->grads, model->num_parameters);

    /* ① 输出头：logits = x_ln @ wte^T（权重绑定，梯度累加到 wte） */
    softmax_crossentropy_backward(dlogits, model->acts.probs, targets, B, T, V);
    memset(dx, 0, (size_t)BTC * sizeof(float));
    matmul_backward(dx, model->grads.wte, NULL, dlogits,
                    model->acts.x, model->params.wte, B, T, C, V);

    /* ② 最终 LN：输入是最后一层输出（x_hist[L]），dx 原地回溯 */
    layernorm_backward(dx, model->grads.lnfw, model->grads.lnfb, dx,
                       model->acts.x_hist + L * BTC, model->params.lnfw, B, T, C);

    /* ③ 逐层反向 */
    for (int l = L - 1; l >= 0; l--) {
        Params* p = &model->params;
        Grads* g = &model->grads;
        float* ln1w    = p->ln1w    + l * C;
        float* ln1b    = p->ln1b    + l * C;
        float* qkvw    = p->qkvw    + l * 3 * C * C;
        float* qkvb    = p->qkvb    + l * 3 * C;
        float* projw   = p->projw   + l * C * C;
        float* projb   = p->projb   + l * C;
        float* ln2w    = p->ln2w    + l * C;
        float* ln2b    = p->ln2b    + l * C;
        float* fcw     = p->fcw     + l * 4 * C * C;
        float* fcb     = p->fcb     + l * 4 * C;
        float* fcprojw = p->fcprojw + l * C * 4 * C;
        float* fcprojb = p->fcprojb + l * C;

        float* g_ln1w    = g->ln1w    + l * C;
        float* g_ln1b    = g->ln1b    + l * C;
        float* g_qkvw    = g->qkvw    + l * 3 * C * C;
        float* g_qkvb    = g->qkvb    + l * 3 * C;
        float* g_projw   = g->projw   + l * C * C;
        float* g_projb   = g->projb   + l * C;
        float* g_ln2w    = g->ln2w    + l * C;
        float* g_ln2b    = g->ln2b    + l * C;
        float* g_fcw     = g->fcw     + l * 4 * C * C;
        float* g_fcb     = g->fcb     + l * 4 * C;
        float* g_fcprojw = g->fcprojw + l * C * 4 * C;
        float* g_fcprojb = g->fcprojb + l * C;

        const float* x_in      = model->acts.x_hist + l * BTC;
        const float* ln1       = model->acts.ln1      + l * BTC;
        const float* qkv       = model->acts.qkv      + (size_t)l * B * T * 3 * C;
        const float* att       = model->acts.att      + (size_t)l * B * NH * T * T;
        const float* att_raw   = model->acts.att_raw  + l * BTC;
        const float* residual2 = model->acts.residual2+ l * BTC;
        const float* ln2       = model->acts.ln2      + l * BTC;
        const float* fch       = model->acts.fch      + (size_t)l * B * T * 4 * C;
        const float* fch_gelu  = model->acts.fch_gelu + (size_t)l * B * T * 4 * C;

        /* ③-a 残差二：x_out = residual2 + fcproj(fch_gelu)
         *      两条路各拿一份 d：dres2 与 dx（dx 继续往层内回传） */
        memcpy(dres2, dx, (size_t)BTC * sizeof(float));

        /* ③-b fcproj: (B,T,4C) → (B,T,C) */
        matmul_backward(dgelu, g_fcprojw, g_fcprojb, dres2, fch_gelu, fcprojw, B, T, 4 * C, C);
        gelu_backward(dfch, dgelu, fch, B * T * 4 * C);
        matmul_backward(dln2, g_fcw, g_fcb, dfch, ln2, fcw, B, T, C, 4 * C);

        /* ③-c LN2：输入 residual2，梯度累加回 dres2 */
        layernorm_backward(dln2, g_ln2w, g_ln2b, dln2, residual2, ln2w, B, T, C);
        for (int i = 0; i < BTC; i++) dres2[i] += dln2[i];

        /* ③-d 残差一：dres2 → x_in 与 att_out，dx 从这里接着往层内走 */
        memcpy(dx, dres2, (size_t)BTC * sizeof(float));

        /* ③-e proj：输入 att_raw（前向里没被覆盖的那份） */
        matmul_backward(dattn, g_projw, g_projb, dres2, att_raw, projw, B, T, C, C);

        /* ③-f 注意力：dattn → dqkv（attention_backward 内部累加，先清零） */
        memset(dqkv, 0, (size_t)3 * BTC * sizeof(float));
        attention_backward(dqkv, dattn, qkv, att, B, T, C, NH);

        /* ③-g QKV 投影：C → 3C */
        matmul_backward(dln1, g_qkvw, g_qkvb, dqkv, ln1, qkvw, B, T, C, 3 * C);

        /* ③-h LN1：输入 x_in，梯度累加回 dx（与残差一那条路汇合） */
        layernorm_backward(dln1, g_ln1w, g_ln1b, dln1, x_in, ln1w, B, T, C);
        for (int i = 0; i < BTC; i++) dx[i] += dln1[i];
    }

    /* ④ 嵌入层：wte 同时是输出头，梯度已在 ① 累加，这里继续累加词表那一份 */
    embedding_backward(model->grads.wte, model->grads.wpe, dx, inputs, B, T, C);
}
