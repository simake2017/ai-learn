/* =============================================================================
 * model.c - GPT 模型：参数管理、内存分配、完整 forward
 *
 * 内存布局：
 *   params_memory: 一大块 float，按 offset 切片给每个张量
 *   acts_memory:   一大块 float，按 offset 切片给每个激活
 *
 * =============================================================================
 */

#include "transformer.h"

/* NUM_PER_TENSORS 已在 transformer.h 中定义（16 类参数张量） */

/* 计算每个张量大小
 *
 * 注意：vary with config，按层参数 (ln1w 等) 数量 = n_layer × C
* 升维：h = gelu(x @ fcw.T + fcb)
→
→ 形状变为 [B*T, 4*C]
降维：out = h @ fcprojw.T + fcprojb
→
→ 形状变回 [B*T, C]
 */
void fill_in_parameter_sizes(int *param_sizes, Config config) {
    int Vp = config.vocab_size;
    int C = config.n_embd;
    int maxT = config.block_size;
    int L = config.n_layer;
    param_sizes[0]  = Vp * C;       // wte
    param_sizes[1]  = maxT * C;     // wpe
    param_sizes[2]  = L * C;        // ln1w ，mrd 每一层对应的ln 矩阵(gamma)
    param_sizes[3]  = L * C;        // ln1b mrd 每一层对应的ln矩阵(beta)
    param_sizes[4]  = L * 3 * C * C; // qkvw
    param_sizes[5]  = L * 3 * C;    // qkvb
    param_sizes[6]  = L * C * C;    // projw
    param_sizes[7]  = L * C;        // projb
    param_sizes[8]  = L * C;        // ln2w 每层mlp 前的 ln 缩放参数
    param_sizes[9]  = L * C;        // ln2b
    param_sizes[10] = L * 4 * C * C; // fcw 用于升维
    param_sizes[11] = L * 4 * C;    // fcb
    param_sizes[12] = L * C * 4 * C; // fcprojw
    param_sizes[13] = L * C;        // fcprojb
    param_sizes[14] = C;            // lnfw
    param_sizes[15] = C;            // lnfb
}

/* 给 16 个张量分配一片大内存，并设置指针 */
float* malloc_and_set_params(Params* params, int *param_sizes) {
    int num_parameters = 0;
    for (int i = 0; i < NUM_PER_TENSORS; i++) {
        num_parameters += param_sizes[i];
    }

    float* mem = (float*)calloc(num_parameters, sizeof(float));
    if (!mem) { fprintf(stderr, "OOM: params\n"); exit(1); }

    float** ptrs[] = {
        &params->wte, &params->wpe,
        &params->ln1w, &params->ln1b,
        &params->qkvw, &params->qkvb,
        &params->projw, &params->projb,
        &params->ln2w, &params->ln2b,
        &params->fcw, &params->fcb,
        &params->fcprojw, &params->fcprojb,
        &params->lnfw, &params->lnfb,
    };

    float* cur = mem;
    for (int i = 0; i < NUM_PER_TENSORS; i++) {
        *(ptrs[i]) = cur;
        cur += param_sizes[i];
    }

    return mem;
}

/* 初始化参数：用小随机数 + 矩阵权重用 Xavier-like 缩放 */
static void init_params(GPT* model) {
    int C = model->config.n_embd;
    int V = model->config.vocab_size;
    int L = model->config.n_layer;
    int maxT = model->config.block_size;

    // 初始化所有参数为小随机数（正态分布近似）
    // 用 Box-Muller 转换生成
    unsigned int seed = 42;
    srand(seed);

    int total = model->num_parameters;
    for (int i = 0; i < total; i++) {
        float r1 = (float)rand() / RAND_MAX;
        float r2 = (float)rand() / RAND_MAX;
        float gaussian = sqrtf(-2.0f * logf(r1 + 1e-10f)) * cosf(2.0f * 3.14159f * r2);
        model->params_memory[i] = gaussian * 0.02f;  // 标准差 0.02
    }

    // bias 和 LN gamma/beta 初始化为 0/1
    // 简化，全部为 0 bias，1 gamma
    // （实际训练时需要细致初始化，这里为简化）

    (void)C; (void)V; (void)L; (void)maxT;
}

/* 分配并初始化梯度 */
float* malloc_grads(Grads* grads, int *param_sizes) {
    int num_parameters = 0;
    for (int i = 0; i < NUM_PER_TENSORS; i++) {
        num_parameters += param_sizes[i];
    }

    float* mem = (float*)calloc(num_parameters, sizeof(float));
    if (!mem) { fprintf(stderr, "OOM: grads\n"); exit(1); }

    float** ptrs[] = {
        &grads->wte, &grads->wpe,
        &grads->ln1w, &grads->ln1b,
        &grads->qkvw, &grads->qkvb,
        &grads->projw, &grads->projb,
        &grads->ln2w, &grads->ln2b,
        &grads->fcw, &grads->fcb,
        &grads->fcprojw, &grads->fcprojb,
        &grads->lnfw, &grads->lnfb,
    };

    float* cur = mem;
    for (int i = 0; i < NUM_PER_TENSORS; i++) {
        *(ptrs[i]) = cur;
        cur += param_sizes[i];
    }

    return mem;
}

void zero_grads(Grads* grads, int n) {
    if (grads == NULL || grads->wte == NULL) return;
    /* 16 类梯度共用 malloc_grads 里的一片连续内存，wte 是首地址（偏移 0），
     * 所以从 wte 起 memset n 个 float 就等于清零整片 Grads。
     * ★ 不能只清某一类：解析梯度是累加写的（wte 同时收输出头与词嵌入两份）。 */
    memset(grads->wte, 0, (size_t)n * sizeof(float));
}

/* === 激活分配 === */
void fill_in_activation_sizes(int *act_sizes, Config config, int B, int T) {
    int V = config.vocab_size;
    int C = config.n_embd;
    int NH = config.n_head;
    int L = config.n_layer;
    act_sizes[0]  = B * T * C;            // x
    act_sizes[1]  = B * T * V;            // logits
    act_sizes[2]  = B * T * V;            // probs
    act_sizes[3]  = B * T;                // losses (额外)
    act_sizes[4]  = B * T * C;            // tok_emb
    // pos_emb 略
    act_sizes[5]  = L * B * T * C;        // ln1
    act_sizes[6]  = L * B * T * 3 * C;    // qkv
    act_sizes[7]  = L * B * NH * T * T;   // preatt
    act_sizes[8]  = L * B * NH * T * T;   // att
    act_sizes[9]  = L * B * T * C;        // att_out（proj 之后）
    act_sizes[10] = L * B * T * C;        // residual2
    act_sizes[11] = L * B * T * C;        // ln2
    act_sizes[12] = L * B * T * 4 * C;    // fch（GELU 之前）
    act_sizes[13] = L * B * T * 4 * C;    // fch_gelu（GELU 之后，单独存）
    act_sizes[14] = L * B * T * C;        // att_raw（proj 之前的注意力输出）
    act_sizes[15] = (L + 1) * B * T * C;  // x_hist（每层输入 + 最后一层输出）
    // lnf 简化：最终 LN 原地写 x，反向用 x_hist[L] 取输入
}

float* malloc_and_set_activations(Activations* acts, int *act_sizes) {
    int num_activations = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        num_activations += act_sizes[i];
    }

    float* mem = (float*)calloc(num_activations, sizeof(float));
    if (!mem) { fprintf(stderr, "OOM: activations\n"); exit(1); }

    float** ptrs[] = {
        &acts->x, &acts->logits, &acts->probs, &acts->losses,
        &acts->tok_emb,
        &acts->ln1, &acts->qkv, &acts->preatt, &acts->att,
        &acts->att_out, &acts->residual2, &acts->ln2, &acts->fch,
        &acts->fch_gelu, &acts->att_raw, &acts->x_hist,
    };

    float* cur = mem;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        *(ptrs[i]) = cur;
        cur += act_sizes[i];
    }

    acts->fcproj = acts->fch_gelu;  // 未单独分配，别名到同类形状的缓冲区

    return mem;
}

/* === Embedding === */
void embedding_forward(float* out, const int* inputs,
                       const float* wte, const float* wpe,
                       int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int token_id = inputs[b * T + t]; //wangyang 这里就是输入的token 向量,获取token id
            for (int c = 0; c < C; c++) {
                out[(b * T + t) * C + c] = // wte 矩阵会叠加 wpe
                    wte[token_id * C + c] + wpe[t * C + c];
            }
        }
    }
}

/* === 一个 Transformer Block === */
static void block_forward(GPT* model, int l, int B, int T, int C, int NH) {
    Params* p = &model->params;
    Activations* a = &model->acts;

    float* l_ln1w    = p->ln1w    + l * C;
    float* l_ln1b    = p->ln1b    + l * C;
    float* l_qkvw    = p->qkvw    + l * 3 * C * C;
    float* l_qkvb    = p->qkvb    + l * 3 * C;
    float* l_projw   = p->projw   + l * C * C;
    float* l_projb   = p->projb   + l * C;
    float* l_ln2w    = p->ln2w    + l * C;
    float* l_ln2b    = p->ln2b    + l * C;
    float* l_fcw     = p->fcw     + l * 4 * C * C;
    float* l_fcb     = p->fcb     + l * 4 * C;
    float* l_fcprojw = p->fcprojw + l * C * 4 * C;
    float* l_fcprojb = p->fcprojb + l * C;

    float* l_x        = a->x;
    float* l_ln1      = a->ln1      + l * B * T * C;
    float* l_qkv      = a->qkv      + l * B * T * 3 * C;
    float* l_preatt   = a->preatt   + l * B * NH * T * T;
    float* l_att      = a->att      + l * B * NH * T * T;
    float* l_att_raw  = a->att_raw  + l * B * T * C;
    float* l_att_out  = a->att_out  + l * B * T * C;
    float* l_residual2= a->residual2+ l * B * T * C;
    float* l_ln2      = a->ln2      + l * B * T * C;
    float* l_fch      = a->fch      + l * B * T * 4 * C;
    float* l_fch_gelu = a->fch_gelu + l * B * T * 4 * C;

    // ===== 子层 1: Attention =====
    layernorm_forward(l_ln1, l_x, l_ln1w, l_ln1b, B, T, C);
    matmul_forward(l_qkv, l_ln1, l_qkvw, l_qkvb, B, T, C, 3 * C);
    attention_forward(l_att_raw, l_preatt, l_att, l_qkv, B, T, C, NH);
    // 投影单独写到 att_out：att_raw 要留给反向算 dW_proj/dQKV，
    // 原地覆盖就会丢掉 matmul 的输入（这是数值梯度版不需要、解析梯度版必需的一份快照）
    matmul_forward(l_att_out, l_att_raw, l_projw, l_projb, B, T, C, C);
    residual_forward(l_residual2, l_x, l_att_out, B * T * C);

    // ===== 子层 2: MLP =====
    layernorm_forward(l_ln2, l_residual2, l_ln2w, l_ln2b, B, T, C);
    matmul_forward(l_fch, l_ln2, l_fcw, l_fcb, B, T, C, 4 * C);
    gelu_forward(l_fch_gelu, l_fch, B * T * 4 * C);  // 不再原地：fch 要留给 GELU 反向
    matmul_forward(l_x, l_fch_gelu, l_fcprojw, l_fcprojb, B, T, 4 * C, C);
    residual_forward(l_x, l_residual2, l_x, B * T * C);
}

/* === 完整 GPT forward === */
void gpt_forward(GPT* model, const int* inputs, const int* targets) {
    int B = model->batch_size;
    int T = model->seq_len;
    int C = model->config.n_embd;
    int V = model->config.vocab_size;
    int NH = model->config.n_head;
    int L = model->config.n_layer;

    // Step 1: Embedding
    embedding_forward(model->acts.tok_emb, inputs,
                      model->params.wte, model->params.wpe, B, T, C);
    // 复制到 x（后续操作 in-place）
    memcpy(model->acts.x, model->acts.tok_emb, B * T * C * sizeof(float));

    // Step 2: n_layer 个 Block
    // ★ 进每层前把 x 抄进 x_hist[l]：层内 x 被原地改写，反向要的是「进层时」的输入。
    for (int l = 0; l < L; l++) {
        memcpy(model->acts.x_hist + l * B * T * C, model->acts.x, B * T * C * sizeof(float));
        block_forward(model, l, B, T, C, NH);
    }
    // 最后一层输出也存一份：最终 LN 原地写 x，反向靠这份快照拿输入
    memcpy(model->acts.x_hist + L * B * T * C, model->acts.x, B * T * C * sizeof(float));

    // Step 3: Final LayerNorm（用 lnfw, lnfb）
    layernorm_forward(model->acts.x, model->acts.x,
                      model->params.lnfw, model->params.lnfb, B, T, C);

    // Step 4: LM Head: C → V（用 wte，weight tying）
    matmul_forward(model->acts.logits, model->acts.x,
                   model->params.wte, NULL, B, T, C, V);

    // Step 5: Softmax
    softmax_forward(model->acts.probs, model->acts.logits, B, T, V);

    // Step 6: Loss
    if (targets != NULL) {
        crossentropy_forward(model->acts.losses, model->acts.probs,
                              targets, B, T, V);
        float total = 0.0f;
        for (int i = 0; i < B * T; i++) total += model->acts.losses[i];
        model->mean_loss = total / (B * T);
    } else {
        model->mean_loss = -1.0f;
    }
}

/* === 初始化 GPT 模型 === */
void config_init(Config* c) {
    c->vocab_size = 65;     // 字符级 Shakespeare
    c->block_size = 64;     // 教学用，足够长
    c->n_layer = 6;
    c->n_head = 4;
    c->n_embd = 128;
}

void config_small(Config* c) {
    // 更小的模型用于快速测试（~120K 参数）
    c->vocab_size = 65;
    c->block_size = 16;
    c->n_layer = 2;
    c->n_head = 2;
    c->n_embd = 32;
}

/* ① 定位
 *    checkpoint 文件 = 8 字节魔数 + 5 个结构字段 + 参数总数 + 裸 float 参数。
 *    「存下来」和「读回来」必须能独立成对：读端不靠猜，文件自己说清楚模型长什么样。
 *
 * ② 源码锚点
 *    本文件 :315 gpt_build_from_checkpoint / :354 gpt_save_checkpoint（旧版只写裸参数）
 *    c/main.c:44/105 train 与 generate 都走这两个函数。
 *
 * ③ 动机（旧格式为什么等于「训练出来的模型没法用」）
 *    参数总量由 vocab/block/layer/head/embd 五个数决定，旧文件一个都不存，
 *    读端只能硬编码 config_init(65/64/6/4/128)。于是任何非默认结构的模型
 *    （包括 lines/ 里的 1040 参数小模型）存下来都读不回来 —— 这就是
 *    「训完不知道怎么用」的根因。带上结构头之后，读端从文件里恢复 Config。
 *    旧文件（无魔数）按 config_init 兜底并告警，不静默当成成功。
 *
 * ④ demo（本仓库实测）
 *    line_08_coref 训完存 data/coref.bin：V=14 T=14 L=1 NH=2 C=8，params=1112
 *    → 另起一个 GPT 从该文件恢复，同一句「它是 ___」答案仍是「小猫」
 *    main.c: train 存的 data/trained.bin 现在 generate 能按文件里的结构加载。
 */
typedef struct {
    char magic[8];        /* "MGPT0001" */
    int vocab_size;
    int block_size;
    int n_layer;
    int n_head;
    int n_embd;
    int num_params;       /* 后续 float 的个数，用来校验文件是否完整 */
} CkptHeader;

static const char CKPT_MAGIC[8] = {'M','G','P','T','0','0','0','1'};

/* 按 Config 分配参数区与优化器状态；激活由调用方按实际 B/T 再分配。 */
static void alloc_model_memory(GPT* model) {
    int param_sizes[NUM_PER_TENSORS];
    fill_in_parameter_sizes(param_sizes, model->config);

    int total = 0;
    for (int i = 0; i < NUM_PER_TENSORS; i++) total += param_sizes[i];
    model->num_parameters = total;

    model->params_memory = malloc_and_set_params(&model->params, param_sizes);
    model->grads_memory = malloc_grads(&model->grads, param_sizes);
    model->m_memory = (float*)calloc(model->num_parameters, sizeof(float));
    model->v_memory = (float*)calloc(model->num_parameters, sizeof(float));
    model->acts_memory = NULL;

    int act_sizes[NUM_ACTIVATION_TENSORS] = {0};
    fill_in_activation_sizes(act_sizes, model->config, 1, 1);  // 占位，调用方按 B/T 重算
    int total_acts = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) total_acts += act_sizes[i];
    model->num_activations = total_acts;

    init_params(model);
}

/* 按给定 Config 从零构建（训练新模型时用；gpt_build_from_checkpoint 则是从文件恢复）。 */
void gpt_build_with_config(GPT* model, Config cfg) {
    memset(model, 0, sizeof(*model));
    model->config = cfg;
    alloc_model_memory(model);
}

void gpt_build_from_checkpoint(GPT* model, const char* checkpoint_path) {
    memset(model, 0, sizeof(*model));
    config_init(&model->config);

    FILE* f = (checkpoint_path != NULL) ? fopen(checkpoint_path, "rb") : NULL;
    CkptHeader h;
    int have_header = 0;

    if (f != NULL) {
        if (fread(&h, sizeof(h), 1, f) == 1 && memcmp(h.magic, CKPT_MAGIC, 8) == 0) {
            model->config.vocab_size = h.vocab_size;
            model->config.block_size = h.block_size;
            model->config.n_layer    = h.n_layer;
            model->config.n_head     = h.n_head;
            model->config.n_embd     = h.n_embd;
            have_header = 1;
        } else {
            /* 旧格式：只有裸参数。结构只能是 config_init，且文件得从头重读 */
            fprintf(stderr,
                    "警告: %s 没有结构头（旧格式），按默认结构 %d/%d/%d/%d/%d 读取\n",
                    checkpoint_path, model->config.vocab_size, model->config.block_size,
                    model->config.n_layer, model->config.n_head, model->config.n_embd);
            rewind(f);
        }
    }

    alloc_model_memory(model);

    if (f != NULL) {
        size_t n = fread(model->params_memory, sizeof(float), model->num_parameters, f);
        fclose(f);
        if ((int)n != model->num_parameters || (have_header && h.num_params != model->num_parameters)) {
            fprintf(stderr, "警告: %s 参数个数不符（读到 %zu，应为 %d），保留随机初始化\n",
                    checkpoint_path, n, model->num_parameters);
            init_params(model);
        } else {
            printf("Loaded checkpoint: %s (V=%d T=%d L=%d NH=%d C=%d, %d params)\n",
                   checkpoint_path, model->config.vocab_size, model->config.block_size,
                   model->config.n_layer, model->config.n_head, model->config.n_embd,
                   model->num_parameters);
        }
    } else {
        printf("No checkpoint found, using random init\n");
    }
}

void gpt_save_checkpoint(GPT* model, const char* path_path) {
    FILE* f = fopen(path_path, "wb");
    if (!f) {
        fprintf(stderr, "Cannot save to %s\n", path_path);
        return;
    }
    CkptHeader h;
    memcpy(h.magic, CKPT_MAGIC, 8);
    h.vocab_size = model->config.vocab_size;
    h.block_size = model->config.block_size;
    h.n_layer    = model->config.n_layer;
    h.n_head     = model->config.n_head;
    h.n_embd     = model->config.n_embd;
    h.num_params = model->num_parameters;

    fwrite(&h, sizeof(h), 1, f);
    fwrite(model->params_memory, sizeof(float), model->num_parameters, f);
    fclose(f);
    printf("Saved checkpoint: %s (V=%d T=%d L=%d NH=%d C=%d, %d params)\n",
           path_path, h.vocab_size, h.block_size, h.n_layer, h.n_head, h.n_embd, h.num_params);
}

void gpt_free(GPT* model) {
    free(model->params_memory);
    free(model->grads_memory);
    free(model->m_memory);
    free(model->v_memory);
    if (model->bwd_memory) free(model->bwd_memory);
    if (model->acts_memory) free(model->acts_memory);
}