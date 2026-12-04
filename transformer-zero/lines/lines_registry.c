/* =============================================================================
 * lines_registry.c - 学习线注册表（表序 = 阅读顺序）
 *
 * 新增一条线三步：
 *   1. 写 lines/line_NN_xxx.c，导出 int line_xxx_run(LineCtx* ctx) 和末尾的 main
 *   2. 在下表加一行 { "xxx", "line_NN_xxx", "一句话说明" }
 *   3. 在 CMakeLists.txt 的 LINE_FILES 里加该文件
 *
 * 表里只存**可执行体名**不存函数指针：每条线是独立二进制（CLion 里点绿箭头
 * 就能单跑），lines_all 只按名字 exec 它。若存函数指针，七条线就得重新链进
 * lines_all —— 一个 .c 属于两个目标时 CLion 会自选解析上下文，选错则绿箭头消失。
 * =============================================================================
 */

#include "_shared/line.h"

const LineDef g_line_registry[] = {
    {
        "embed",
        "line_01_embed",
        "机制线: token id → wte/wpe → x（词的身份卡 + 位置座次如何注入）",
    },
    {
        "ln_attn",
        "line_02_ln_attn",
        "机制线: LN → QKV → 注意力 → 投影 → 残差（手工构造「小猫追它」代词消解）",
    },
    {
        "multi_head",
        "line_03_multi_head",
        "机制线: QKV → 2 头拆分/并行/拼接 → W_proj 混合（头0看自己, 头1朝拜句首）",
    },
    {
        "causal_mask",
        "line_04_causal_mask",
        "机制线: 因果掩码防什么（掩码 vs 双向同场对比，位置0被未来污染实验）",
    },
    {
        "tiny_train",
        "line_05_tiny_train",
        "训练线: 从零训练 abab 最小 GPT（forward → 数值梯度 → AdamW → loss 0.693→≈0.03）",
    },
    {
        "trained_attn",
        "line_06_trained_attn",
        "验证线: 解剖 tiny_train 训出的模型（注意力退化为历史平均池化，奇偶规则藏在 wpe）",
    },
    {
        "generate",
        "line_07_generate",
        "验证线: 自回归生成闭环（seed a→abab..., seed b→baba...，同一套权重展开两种序列）",
    },
};

const int g_line_count = (int)(sizeof(g_line_registry) / sizeof(g_line_registry[0]));
