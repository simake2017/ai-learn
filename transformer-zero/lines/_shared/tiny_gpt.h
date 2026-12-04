/* =============================================================================
 * tiny_gpt.h - 极小模型的「接线」夹具（不是模型逻辑）
 *
 * ① 定位
 *    给一个 Config + 激活容量，把参数/梯度/优化器状态/激活一次性分配好，权重按
 *    固定种子随机初始化。前向、数值梯度、AdamW 全部来自 c/，这里一行算法都没有。
 *
 * ② 源码锚点
 *    c/model.c:143 fill_in_activation_sizes / :159 malloc_and_set_activations
 *    c/model.c:19  fill_in_parameter_sizes  / :77  malloc_and_set_params
 *    形状与 line_05 的 TinyAbab 完全一致（13 类激活、16 类参数，外部按字面量用）。
 *
 * ③ 动机
 *    ★ 分配顺序不能乱：参数区 → 梯度区 → AdamW 的 m/v → 激活区。梯度与 m/v 都按
 *      num_parameters 分配，参数区一变它们就全错位，所以四者必须由同一个函数算大小。
 *    ★ 激活按 alloc_T 一次分够：生成线要把 T 从 1 涨到 16，反复 realloc 只会让
 *      断点里的指针每次都不一样，单步时看不出「同一块缓存在变长」。
 *    ★ 种子固定：多份夹具共用同一个起点，才能互相对照（line_05/06 解剖同一个模型）。
 *
 * ④ demo（实测）
 *    abab 夹具：V=2 T=16 L=1 NH=2 C=8 → 1032 参数（line_05 用它训到 loss 0.03）
 *    coref 夹具：V=14 T=14 L=1 NH=2 C=8 → 1112 参数（line_08 用它训出「它=小猫」）
 * =============================================================================
 */

#ifndef TINY_GPT_H
#define TINY_GPT_H

#include <stdlib.h>
#include <string.h>

#include "../../c/transformer.h"

/* 按 Config 分配全部内存并随机初始化；激活按 (B, alloc_T) 预留。 */
static inline void tiny_gpt_build(GPT* m, Config cfg, int B, int alloc_T, unsigned seed) {
    memset(m, 0, sizeof(*m));
    m->config = cfg;
    m->batch_size = B;
    m->seq_len = alloc_T;

    int param_sizes[NUM_PER_TENSORS];
    fill_in_parameter_sizes(param_sizes, cfg);
    int total = 0;
    for (int i = 0; i < NUM_PER_TENSORS; i++) total += param_sizes[i];
    m->num_parameters = total;

    m->params_memory = malloc_and_set_params(&m->params, param_sizes);
    m->grads_memory = malloc_grads(&m->grads, param_sizes);
    m->m_memory = (float*)calloc(total, sizeof(float));
    m->v_memory = (float*)calloc(total, sizeof(float));

    int act_sizes[NUM_ACTIVATION_TENSORS] = {0};   /* 13 类激活张量（定义在 c/model.c:143） */
    fill_in_activation_sizes(act_sizes, cfg, B, alloc_T);
    int total_acts = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) total_acts += act_sizes[i];
    m->num_activations = total_acts;
    m->acts_memory = malloc_and_set_activations(&m->acts, act_sizes);

    srand(seed);
    for (int i = 0; i < total; i++) {
        float r1 = (float)rand() / RAND_MAX + 1e-10f;
        float r2 = (float)rand() / RAND_MAX;
        m->params_memory[i] = (r1 + r2 - 1.5f) * 0.02f;
    }
}

/* 从 checkpoint 恢复后补分配激活：gpt_build_from_checkpoint 只按 (1,1) 占位，
 * 真正跑前向之前必须按本次要用的 B/T 重算一次。 */
static inline void tiny_gpt_alloc_acts(GPT* m, int B, int T) {
    if (m->acts_memory) free(m->acts_memory);
    int act_sizes[NUM_ACTIVATION_TENSORS] = {0};
    fill_in_activation_sizes(act_sizes, m->config, B, T);
    int total_acts = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) total_acts += act_sizes[i];
    m->num_activations = total_acts;
    m->acts_memory = malloc_and_set_activations(&m->acts, act_sizes);
    m->batch_size = B;
    m->seq_len = T;
}

#endif /* TINY_GPT_H */
