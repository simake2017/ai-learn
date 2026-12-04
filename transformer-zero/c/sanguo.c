/* =============================================================================
 * sanguo.c - 三国演义：预训练 → 问答微调 → 交互对话
 *
 * 用法：
 *   ./build/sanguo pretrain [steps]   三国全文预训练 → data/sanguo/base.bin
 *   ./build/sanguo finetune [steps]   载入 base.bin，问答对微调 → data/sanguo/model.bin
 *   ./build/sanguo chat               交互式：问> 关羽的义兄是谁
 *   ./build/sanguo selftest           非交互跑几条样例（可进 CI/CTest）
 *
 * ① 定位
 *   一条从零到能问答的完整流水线：字符级语料 → 解析梯度训练 → checkpoint → REPL。
 *
 * ② 源码锚点
 *   c/model.c:gpt_build_with_config / gpt_forward / gpt_backward / gpt_save_checkpoint
 *   c/backward.c:gpt_backward（解析梯度，test_13_backward 已与数值梯度对拍通过）
 *   c/dataloader.c:dataloader_init —— uint16 token 流，语料由 python/prepare_sanguo.py 生成
 *
 * ③ 动机
 *   ★ 预训练 + 微调两段式：全文让它学会「中文长什么样」，问答对让它学会「问什么答什么」。
 *     只微调不预训练，模型对中文的字符分布毫无概念，答案会碎成乱码。
 *   ★ 模型刻意做小（V≈1024, C=32, L=2, block=32 ≈ 6 万参数）：CPU 上要能几分钟跑完。
 *     代价说清楚：它的「问答」是**记住训练过的问答对**，不是推理；没学过的问题会胡答。
 *   ★ 对话是贪心解码并在「。」处停：温度采样会让同一问题每次都不同，教学演示需要可复现。
 *
 * ④ demo
 *   ./build/sanguo pretrain 1500   → loss 从 ln(1024)≈6.9 降到约 4.x
 *   ./build/sanguo finetune 2000   → 问答对 loss 降到 0.x
 *   ./build/sanguo chat
 *     问> 关羽的义兄是谁
 *     答：刘备。          ← 训练过的问法
 *     问> 谁三顾茅庐
 *     答：刘备。          ← 近义问法（能否命中取决于语料覆盖）
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "transformer.h"

/* 语料预处理在 c/sanguo_corpus.c：缺 bin 时现场从 raw.txt + qa_pairs.txt 生成 */
int sanguo_build_corpus(void);
static int file_exists(const char* p) { FILE* f = fopen(p, "rb"); if (f) fclose(f); return f != NULL; }

#define SG_DIR        "data/sanguo"
#define SG_TRAIN_BIN  SG_DIR "/train.bin"
#define SG_QA_BIN     SG_DIR "/qa.bin"
#define SG_META_BIN   SG_DIR "/meta.bin"
#define SG_BASE_CKPT  SG_DIR "/base.bin"
#define SG_QA_CKPT    SG_DIR "/model.bin"

#define SG_MAXV 4096

/* 词表：id ↔ UTF-8 单字（最长 4 字节） */
typedef struct {
    int size;
    int unk;
    char tok[SG_MAXV][8];
    int len[SG_MAXV];
} Vocab;

static int vocab_load(Vocab* v, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "打不开词表 %s（先跑 python/prepare_sanguo.py）\n", path); return 0; }
    int n = 0;
    if (fread(&n, sizeof(int), 1, f) != 1 || n <= 0 || n > SG_MAXV) {
        fprintf(stderr, "词表 %s 格式不对\n", path);
        fclose(f);
        return 0;
    }
    v->size = n;
    v->unk = n - 1;
    for (int i = 0; i < n; i++) {
        unsigned char len = 0;
        if (fread(&len, 1, 1, f) != 1 || len >= 8) { fclose(f); return 0; }
        v->len[i] = len;
        if (fread(v->tok[i], 1, len, f) != len) { fclose(f); return 0; }
        v->tok[i][len] = '\0';
    }
    fclose(f);
    return 1;
}

static int vocab_id(const Vocab* v, const unsigned char* p, int len) {
    for (int i = 0; i < v->size; i++) {
        if (v->len[i] == len && memcmp(v->tok[i], p, len) == 0) return i;
    }
    return v->unk;
}

/* 按 UTF-8 逐字切分编码；返回 token 数 */
static int vocab_encode(const Vocab* v, const char* s, int* out, int max) {
    const unsigned char* p = (const unsigned char*)s;
    int n = 0;
    while (*p && n < max) {
        int len = (*p < 0x80) ? 1
                : ((*p & 0xE0) == 0xC0) ? 2
                : ((*p & 0xF0) == 0xE0) ? 3 : 4;
        out[n++] = vocab_id(v, p, len);
        p += len;
    }
    return n;
}

static void sg_config(Config* c, int vocab) {
    c->vocab_size = vocab;
    c->block_size = 32;
    c->n_layer = 2;
    c->n_head = 2;
    c->n_embd = 32;
}

/* ★ 词表指纹：checkpoint 与语料必须同源。重跑 prep（改了 qa_pairs.txt / 换了语料）
 *   会让词表变序，旧 checkpoint 的 wte 行就对不上号 —— 此时不会崩、不会报错，
 *   只会**答非所问**，是最难查的一类坑。所以存 checkpoint 时记下 meta.bin 的指纹，
 *   加载时比对，不同源就明确拒绝。 */
static unsigned long long file_fingerprint(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    unsigned long long h = 1469598103934665603ULL;   /* FNV-1a */
    int c;
    while ((c = fgetc(f)) != EOF) { h ^= (unsigned char)c; h *= 1099511628211ULL; }
    fclose(f);
    return h;
}

static void sg_save(GPT* m, const char* path) {
    gpt_save_checkpoint(m, path);
    char stamp[512];
    snprintf(stamp, sizeof(stamp), "%s.vocab", path);
    FILE* f = fopen(stamp, "w");
    if (f) { fprintf(f, "%llu\n", file_fingerprint(SG_META_BIN)); fclose(f); }
}

static int sg_load(GPT* m, const char* path) {
    char stamp[512];
    snprintf(stamp, sizeof(stamp), "%s.vocab", path);
    FILE* f = fopen(stamp, "r");
    if (f) {
        unsigned long long saved = 0;
        if (fscanf(f, "%llu", &saved) == 1 && saved != file_fingerprint(SG_META_BIN)) {
            fclose(f);
            fprintf(stderr, "%s 是用旧词表训的，和当前 meta.bin 不同源。\n"
                            "重训： ./build/sanguo train\n", path);
            return 0;
        }
        fclose(f);
    }
    gpt_build_from_checkpoint(m, path);
    return 1;
}

static void alloc_acts(GPT* m, int B, int T) {
    int sizes[NUM_ACTIVATION_TENSORS] = {0};
    fill_in_activation_sizes(sizes, m->config, B, T);
    int total = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) total += sizes[i];
    m->num_activations = total;
    if (m->acts_memory) free(m->acts_memory);
    m->acts_memory = malloc_and_set_activations(&m->acts, sizes);
    m->batch_size = B;
    m->seq_len = T;
}

/* 通用训练循环：解析梯度（一次前向 + 一次反向），比数值梯度快两个数量级 */
static float train_loop(GPT* m, AdamW* opt, const char* data_path,
                        int B, int T, int steps, const char* tag) {
    DataLoader loader;
    dataloader_init(&loader, data_path, B, T, m->config.vocab_size);
    alloc_acts(m, B, T);

    printf("%s：%d 步, B=%d, T=%d, 参数 %d\n", tag, steps, B, T, m->num_parameters);
    clock_t t0 = clock();
    float loss = 0.0f;
    for (int s = 0; s < steps; s++) {
        dataloader_next_batch(&loader);
        gpt_forward(m, loader.inputs, loader.targets);
        loss = m->mean_loss;
        gpt_backward(m, loader.inputs, loader.targets);
        adamw_step(opt, m);

        if (s % 50 == 0 || s == steps - 1) {
            double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
            printf("  step %5d  loss %.4f  (%.1fs, %.0f 步/分)\n",
                   s, loss, sec, sec > 0 ? 60.0 * (s + 1) / sec : 0.0);
            fflush(stdout);
        }
    }
    dataloader_free(&loader);
    return loss;
}

/* ★ CLion 的 Run 工作目录可能是 build/ 也可能是项目根：从可执行体路径往上找，
 *   直到看见 data/sanguo/raw.txt 为止。找不到就保持原样（命令行从项目根跑时天然正确）。 */
static void chdir_to_project_root(void) {
    char exe[1024];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) return;
    exe[n] = '\0';
    for (int up = 0; up < 3; up++) {
        char* slash = strrchr(exe, '/');
        if (!slash) break;
        *slash = '\0';
        char probe[1200];
        snprintf(probe, sizeof(probe), "%s/data/sanguo/raw.txt", exe);
        if (file_exists(probe)) { if (chdir(exe) == 0) return; }
    }
}

static int cmd_pretrain(int steps) {
    Vocab v;
    if (!vocab_load(&v, SG_META_BIN)) return 1;

    GPT m;
    Config cfg;
    sg_config(&cfg, v.size);
    gpt_build_with_config(&m, cfg);

    AdamW opt;
    adamw_init(&opt);
    opt.lr = 3e-3f;

    train_loop(&m, &opt, SG_TRAIN_BIN, 4, cfg.block_size, steps, "预训练（三国全文）");
    sg_save(&m, SG_BASE_CKPT);
    gpt_free(&m);
    return 0;
}

static int cmd_finetune(int steps) {
    if (!file_exists(SG_BASE_CKPT)) {
        fprintf(stderr, "还没有预训练 checkpoint %s\n先跑： ./build/sanguo pretrain\n", SG_BASE_CKPT);
        return 1;
    }
    Vocab v;
    if (!vocab_load(&v, SG_META_BIN)) return 1;

    GPT m;
    if (!sg_load(&m, SG_BASE_CKPT)) return 1;   /* 结构从 checkpoint 头里恢复 */

    AdamW opt;
    adamw_init(&opt);
    opt.lr = getenv("SG_LR") ? (float)atof(getenv("SG_LR")) : 2e-3f;

    train_loop(&m, &opt, SG_QA_BIN, 4, m.config.block_size, steps, "问答微调");
    sg_save(&m, SG_QA_CKPT);
    gpt_free(&m);
    return 0;
}

/* 贪心生成：从「问：<q>答：」接着往后写，遇到「。」或满窗就停。
 * 返回生成的首 token 概率（置信度），answer 里是解码后的答案。 */
static float sg_answer(GPT* m, const Vocab* v, const char* question,
                       char* answer, int answer_cap) {
    int ids[64];
    char prompt[512];
    snprintf(prompt, sizeof(prompt), "问：%s答：", question);

    int max_prompt = m->config.block_size - 12;
    int n = vocab_encode(v, prompt, ids, max_prompt);

    if (getenv("SG_DEBUG")) {          /* 调试：看编码后模型到底读到了什么 */
        printf("[debug] prompt=%s ids:", prompt);
        for (int i = 0; i < n; i++) printf(" %d(%s)", ids[i], v->tok[ids[i]]);
        printf("\n");
    }

    answer[0] = '\0';
    int alen = 0;
    float first_prob = 0.0f;

    for (int step = 0; step < 12; step++) {
        m->batch_size = 1;
        m->seq_len = n;
        gpt_forward(m, ids, NULL);

        float* p = m->acts.probs + (n - 1) * m->config.vocab_size;
        int best = 0;
        for (int i = 1; i < m->config.vocab_size; i++) if (p[i] > p[best]) best = i;
        if (step == 0) first_prob = p[best];

        if (best == v->unk || best == 0) break;
        const char* tok = v->tok[best];
        if (strcmp(tok, "\n") == 0 || strcmp(tok, "问") == 0) break;
        for (int k = 0; tok[k] && alen < answer_cap - 1; k++) answer[alen++] = tok[k];
        answer[alen] = '\0';

        ids[n++] = best;
        if (strcmp(tok, "。") == 0 || n >= m->config.block_size) break;
    }
    return first_prob;
}

static void trim_newline(char* s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n-1] == '\n' || s[n-1] == '\r')) s[--n] = '\0';
}

/* 强制重训：语料 → 预训练 → 微调（CLion 里想完整看一遍训练过程就用它） */
static int cmd_train(int psteps, int fsteps) {
    if (sanguo_build_corpus() != 0) return 1;
    if (cmd_pretrain(psteps) != 0) return 1;
    return cmd_finetune(fsteps);
}

static int cmd_chat(void) {
    Vocab v;
    if (!vocab_load(&v, SG_META_BIN)) return 1;

    FILE* probe = fopen(SG_QA_CKPT, "rb");
    if (!probe) {
        fprintf(stderr, "还没有微调好的模型 %s\n先跑： ./build/sanguo finetune\n", SG_QA_CKPT);
        return 1;
    }
    fclose(probe);

    GPT m;
    if (!sg_load(&m, SG_QA_CKPT)) return 1;
    alloc_acts(&m, 1, m.config.block_size);

    printf("三国问答（训练过的问题才答得准）\n");
    printf("输入问题回车；输入 /quit 退出\n\n");

    char line[1024], answer[256];
    while (1) {
        printf("问> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        trim_newline(line);
        if (line[0] == '\0') continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "quit") == 0 ||
            strcmp(line, "退出") == 0) break;

        float conf = sg_answer(&m, &v, line, answer, (int)sizeof(answer));
        if (answer[0] == '\0') printf("答：（没生成出答案，可能没学过这个问题）\n");
        else printf("答：%s   [首字置信度 %.2f]\n", answer, conf);
    }
    gpt_free(&m);
    return 0;
}

static int cmd_selftest(void) {
    static const struct { const char* q; const char* expect; } cases[] = {
        {"关羽的义兄是谁", "刘备"},
        {"谁三顾茅庐请诸葛亮", "刘备"},
        {"谁草船借箭", "诸葛亮"},
        {"谁使用青龙偃月刀", "关羽"},
        {"谁使用方天画戟", "吕布"},
        {"谁在长坂坡救阿斗", "赵云"},
        {"谁在官渡以少胜多", "曹操"},
        {"谁乐不思蜀", "刘禅"},
    };

    Vocab v;
    if (!vocab_load(&v, SG_META_BIN)) return 1;
    GPT m;
    if (!sg_load(&m, SG_QA_CKPT)) return 1;
    alloc_acts(&m, 1, m.config.block_size);

    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char answer[256];
        float conf = sg_answer(&m, &v, cases[i].q, answer, (int)sizeof(answer));
        /* 判定：答案以期望答案开头（模型可能多写一个字，如「刘备。」） */
        int ok = strncmp(answer, cases[i].expect, strlen(cases[i].expect)) == 0;
        printf("%s 问：%s → 答：%s（期望 %s，置信度 %.2f）\n",
               ok ? "✅" : "❌", cases[i].q, answer[0] ? answer : "(空)",
               cases[i].expect, conf);
        if (!ok) fails++;
    }
    gpt_free(&m);
    printf("\n%d/%zu 通过\n", (int)(sizeof(cases)/sizeof(cases[0])) - fails,
           sizeof(cases) / sizeof(cases[0]));
    return fails;
}

int main(int argc, char** argv) {
    chdir_to_project_root();

    /* ★ 不带参数 = 一键全程：缺语料就建，缺 checkpoint 就训，然后进问答。
     *   CLion 里点 main 旁的绿箭头就是这个效果；已有 checkpoint 时秒进问答。 */
    if (argc < 2) {
        if (!file_exists(SG_META_BIN) || !file_exists(SG_TRAIN_BIN) || !file_exists(SG_QA_BIN)) {
            printf("== 1/3 预处理语料 ==\n");
            if (sanguo_build_corpus() != 0) return 1;
        }
        if (!file_exists(SG_BASE_CKPT)) {
            printf("\n== 2/3 预训练（三国全文）==\n");
            if (cmd_pretrain(3000) != 0) return 1;
        }
        if (!file_exists(SG_QA_CKPT)) {
            printf("\n== 3/3 问答微调 ==\n");
            if (cmd_finetune(6000) != 0) return 1;
        }
        printf("\n模型已就绪：%s（重训用 ./build/sanguo train）\n", SG_QA_CKPT);
        return cmd_chat();
    }

    int steps = (argc >= 3) ? atoi(argv[2]) : 0;
    if (strcmp(argv[1], "prep") == 0)      return sanguo_build_corpus();
    if (strcmp(argv[1], "pretrain") == 0)  return cmd_pretrain(steps > 0 ? steps : 3000);
    if (strcmp(argv[1], "finetune") == 0)  return cmd_finetune(steps > 0 ? steps : 6000);
    if (strcmp(argv[1], "train") == 0)     return cmd_train(3000, 6000) == 0 ? cmd_chat() : 1;
    if (strcmp(argv[1], "chat") == 0)      return cmd_chat();
    if (strcmp(argv[1], "selftest") == 0)  return cmd_selftest();

    fprintf(stderr, "未知模式: %s\n", argv[1]);
    printf("用法：\n");
    printf("  ./build/sanguo                 一键：缺什么建什么，然后问答（CLion 直接点绿箭头）\n");
    printf("  ./build/sanguo train          强制重建语料 + 预训练 + 微调，然后问答\n");
    printf("  ./build/sanguo prep           只重建语料\n");
    printf("  ./build/sanguo pretrain [N]   全文预训练 → %s\n", SG_BASE_CKPT);
    printf("  ./build/sanguo finetune [N]   问答微调   → %s\n", SG_QA_CKPT);
    printf("  ./build/sanguo chat           交互问答（用已有 checkpoint）\n");
    printf("  ./build/sanguo selftest       固定样例自检\n");
    return 1;
}
