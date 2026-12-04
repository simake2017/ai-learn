/* =============================================================================
 * tiny_abab.h - abab 最小模型公共夹具（供 tiny_train / trained_attn / generate 共用）
 *
 * 任务：vocab={a=0, b=1}，序列 a b a b ...，规则 a→b, b→a。
 * 规模：vocab=2, C=8, 1 层, 2 头（约 1032 参数），数值梯度 + AdamW。
 *
 * 这是「夹具数据 + 训练接线」，不是模型逻辑 ——  forward/梯度/优化器全部来自 c/。
 * 共用它的原因：三条线要解剖同一个模型，各自藏一份训练代码一定会脱钩。
 * =============================================================================
 */

#ifndef TINY_ABAB_H
#define TINY_ABAB_H

#include "../../c/transformer.h"
#include "tiny_gpt.h"

#define TINY_ABAB_T 8   /* 训练/检查用的序列长度 */

typedef struct {
    GPT model;
    AdamW opt;
} TinyAbab;

/* 训练样本：inputs = abababab, targets = babababa（每个位置的下一个字符） */
static inline const int* tiny_abab_inputs(void) {
    static const int inputs[TINY_ABAB_T] = {0, 1, 0, 1, 0, 1, 0, 1};
    return inputs;
}
static inline const int* tiny_abab_targets(void) {
    static const int targets[TINY_ABAB_T] = {1, 0, 1, 0, 1, 0, 1, 0};
    return targets;
}
static inline const char* tiny_abab_tok(int id) {
    return id ? "b" : "a";
}

/* 构建模型：激活按 alloc_T 分配（训练用 8，生成可放宽到 16），
 * 权重随机初始化（种子固定，三条线拿到同一个起点）。 */
static inline void tiny_abab_init(TinyAbab* t, int alloc_T) {
    Config cfg;
    cfg.vocab_size = 2;
    cfg.block_size = 16;
    cfg.n_layer = 1;
    cfg.n_head = 2;
    cfg.n_embd = 8;

    tiny_gpt_build(&t->model, cfg, 1, alloc_T, 42);   /* 固定种子：三条线同一个起点 */
    t->model.seq_len = TINY_ABAB_T;                   /* 默认训练长度 */
    adamw_init(&t->opt);
}

/* 训练一步：forward(loss) → 数值梯度 → AdamW 更新。返回本步 loss。
 * 需要环境变量 NUMGRAD_QUIET=1 才能静默（调用方负责设置）。 */
static inline float tiny_abab_train_step(TinyAbab* t, const int* inputs, const int* targets) {
    GPT* m = &t->model;
    m->seq_len = TINY_ABAB_T;
    gpt_forward(m, inputs, targets);
    float loss = m->mean_loss;
    compute_numerical_grads(m, inputs, targets, 1e-3f);
    adamw_step(&t->opt, m);
    return loss;
}

static inline void tiny_abab_free(TinyAbab* t) {
    gpt_free(&t->model);
}

#endif /* TINY_ABAB_H */
