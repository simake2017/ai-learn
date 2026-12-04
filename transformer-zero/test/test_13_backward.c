/* =============================================================================
 * test_13_backward.c - 解析梯度 vs 数值梯度 对拍（gradient check）
 *
 * ① 定位
 *    同一份前向、同一个 loss：先用中心差分数值求导当 oracle，再用 c/backward.c
 *    解析求导，逐参数比对。这是「解析梯度可以进训练循环」的唯一放行证据。
 *
 * ② 源码锚点
 *    c/autodiff.c:3 compute_numerical_grads（oracle，eps=1e-3 中心差分）
 *    c/backward.c:gpt_backward（被测对象）
 *    c/model.c:gpt_forward（两边共用的前向）
 *
 * ③ 动机
 *    ★ 数值梯度慢但不会写错，解析梯度快但每个算子都可能写错一个转置或一个 scale。
 *      用慢的验快的，才有资格把慢的换掉。
 *    ★ 用 1 层 + 2 层两组配置：1 层只验证单层算子，2 层才能验证「层间梯度串联」
 *      与 x_hist 快照是否正确（层内 x 被原地覆盖，取错快照时 2 层必炸、1 层可能蒙混）。
 *
 * ④ demo（实测）
 *    1 层 V=5 C=4 T=3：全部参数相对误差 < 1e-2
 *    2 层 V=7 C=8 T=5：全部参数相对误差 < 1e-2，证明多层串联正确
 * =============================================================================
 */

#include "test_utils.h"
#include "../c/transformer.h"

/* 建模型 + 跑一次「数值 vs 解析」对拍，返回不达标参数个数 */
static int check_one(const char* tag, Config cfg, int B, int T, int V, int seed) {
    GPT model;
    memset(&model, 0, sizeof(model));
    model.config = cfg;
    model.batch_size = B;
    model.seq_len = T;

    int param_sizes[NUM_PER_TENSORS];
    fill_in_parameter_sizes(param_sizes, cfg);
    int total = 0;
    for (int i = 0; i < NUM_PER_TENSORS; i++) total += param_sizes[i];
    model.num_parameters = total;

    model.params_memory = malloc_and_set_params(&model.params, param_sizes);
    model.grads_memory = malloc_grads(&model.grads, param_sizes);
    model.m_memory = (float*)calloc(total, sizeof(float));
    model.v_memory = (float*)calloc(total, sizeof(float));

    int act_sizes[NUM_ACTIVATION_TENSORS] = {0};
    fill_in_activation_sizes(act_sizes, cfg, B, T);
    int num_acts = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) num_acts += act_sizes[i];
    model.num_activations = num_acts;
    model.acts_memory = malloc_and_set_activations(&model.acts, act_sizes);

    srand(seed);
    for (int i = 0; i < total; i++) {
        float r1 = (float)rand() / RAND_MAX + 1e-10f;
        float r2 = (float)rand() / RAND_MAX;
        model.params_memory[i] = (r1 + r2 - 1.5f) * 0.4f;   /* 比默认初始化大，梯度更显著 */
    }

    int* inputs = (int*)malloc((size_t)B * T * sizeof(int));
    int* targets = (int*)malloc((size_t)B * T * sizeof(int));
    for (int i = 0; i < B * T; i++) {
        inputs[i] = rand() % V;
        targets[i] = rand() % V;
    }

    /* --- oracle：数值梯度 --- */
    setenv("NUMGRAD_QUIET", "1", 1);
    gpt_forward(&model, inputs, targets);
    float loss = model.mean_loss;
    compute_numerical_grads(&model, inputs, targets, 1e-3f);
    float* numeric = (float*)malloc((size_t)total * sizeof(float));
    memcpy(numeric, model.grads_memory, (size_t)total * sizeof(float));

    /* --- 被测：解析梯度（内部会 zero_grads） --- */
    gpt_forward(&model, inputs, targets);
    gpt_backward(&model, inputs, targets);

    int bad = 0;
    float worst_rel = 0.0f;
    int worst_i = -1;
    for (int i = 0; i < total; i++) {
        float a = model.grads_memory[i];
        float n = numeric[i];
        float diff = fabsf(a - n);
        float denom = fabsf(n) + fabsf(a);
        float rel = (denom > 1e-6f) ? (2.0f * diff / denom) : 0.0f;
        if (rel > worst_rel) { worst_rel = rel; worst_i = i; }
        /* 绝对误差 2e-3 + 相对误差 1e-2 双门槛：小梯度看绝对，大梯度看相对 */
        if (diff > 2e-3f + 1e-2f * fabsf(n)) bad++;
    }

    printf("[%s] V=%d C=%d L=%d NH=%d B=%d T=%d | params=%d loss=%.4f\n",
           tag, cfg.vocab_size, cfg.n_embd, cfg.n_layer, cfg.n_head, B, T, total, loss);
    printf("       不达标参数 %d / %d，最大相对误差 %.2e（param[%d]: 解析 %.6f vs 数值 %.6f）\n",
           bad, total, worst_rel, worst_i,
           worst_i >= 0 ? model.grads_memory[worst_i] : 0.0f,
           worst_i >= 0 ? numeric[worst_i] : 0.0f);

    /* 分组误差：一眼看出是哪一类算子的反向写错了 */
    static const char* names[NUM_PER_TENSORS] = {
        "wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb", "projw", "projb",
        "ln2w", "ln2b", "fcw", "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb"};
    int off = 0;
    for (int t = 0; t < NUM_PER_TENSORS; t++) {
        int n_par = param_sizes[t];
        float group_max = 0.0f;
        for (int i = off; i < off + n_par; i++) {
            float diff = fabsf(model.grads_memory[i] - numeric[i]);
            float tol = 2e-3f + 1e-2f * fabsf(numeric[i]);
            float r = diff / tol;
            if (r > group_max) group_max = r;
        }
        printf("       %-8s %5d 参数，最大误差/容差 = %.1f%s\n",
               names[t], n_par, group_max, group_max > 1.0f ? "  ← 超标" : "");
        off += n_par;
    }

    free(inputs);
    free(targets);
    free(numeric);
    gpt_free(&model);
    return bad;
}

int main() {
    TEST_BEGIN("解析梯度 vs 数值梯度");

    Config c0 = {5, 4, 0, 1, 4};
    int bad0 = check_one("0 层(仅嵌入+LN+头)", c0, 1, 3, c0.vocab_size, 3);

    Config c1 = {5, 4, 1, 1, 4};   /* vocab, block, layer, head, embd */
    int bad1 = check_one("1 层", c1, 1, 3, c1.vocab_size, 42);

    Config c2 = {7, 8, 2, 2, 8};
    int bad2 = check_one("2 层", c2, 1, 5, c2.vocab_size, 7);

    print_sep();
    ASSERT_TRUE(bad0 == 0, "0 层：嵌入/最终 LN/输出头三处反向正确");
    ASSERT_TRUE(bad1 == 0, "1 层：全部参数与数值梯度一致");
    ASSERT_TRUE(bad2 == 0, "2 层：全部参数与数值梯度一致");

    TEST_END();
}
