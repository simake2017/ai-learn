/* =============================================================================
 * sanguo_corpus.c - 三国语料预处理（纯 C，不依赖 Python）
 *
 * ① 定位
 *    读 data/sanguo/raw.txt（全文）+ qa_pairs.txt（问答对），生成：
 *      train.bin / val.bin（正文 uint16 id 流）、qa.bin（问答流 ×30）、meta.bin（词表）
 *
 * ② 源码锚点
 *    c/dataloader.c:10 dataloader_init —— 按小端 uint16 读 token 流
 *    python/prepare_sanguo.py        —— 同一套规则的 Python 版（产物字节数一致可对拍）
 *
 * ③ 动机
 *    ★ 为什么搬进 C：CLion 里点一次 main 就应该能从源码跑完全程。若预处理留在
 *      Python，用户得先记着敲一条命令，还得保证 cwd 在项目根 —— 一次忘跑就报
 *      「打不开 train.bin」。C 版让「训练 → 问答」真正一键。
 *    ★ 词表固定 1024：uint16 上限远大于此，取 1024 是为了让 wte 只占 1024*C(32)
 *      ≈ 3.2 万参数，CPU 上才训得动；正文 8% 生僻字归 <unk>。
 *    ★ 问答对用字**强制入表**：只按正文频次取，会把「乔」「偃」这类只在问答里
 *      出现的字挤掉，unk 落进答案 = 必然答错。
 *    ★ 问答语料重复 30 遍：微调要让模型把 147 条配对反复见到，才能背住。
 *
 * ④ demo（本项目实测）
 *    raw.txt 1795281 字节 / 597962 token / 4744 个不同字 → 词表 1024，正文 unk 8.2%
 *    train.bin 538165 token，val.bin 59797 token，qa.bin 141120 token（147 对 × 30 遍 × 32）
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "transformer.h"

#define SG_VOCAB      1024
#define SG_REPEAT_QA  30
#define SG_MAX_CP     0x110000
#define SG_QA_REC     32        /* 一条问答铺满的训练窗长度，必须等于 sg_config 的 block_size */

static int utf8_decode(const unsigned char* p, unsigned int* cp) {
    if (p[0] < 0x80) { *cp = p[0]; return 1; }
    if ((p[0] & 0xE0) == 0xC0) { *cp = ((p[0] & 0x1Fu) << 6) | (p[1] & 0x3Fu); return 2; }
    if ((p[0] & 0xF0) == 0xE0) {
        *cp = ((p[0] & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
        return 3;
    }
    if ((p[0] & 0xF8) == 0xF0) {
        *cp = ((p[0] & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) |
              ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu);
        return 4;
    }
    *cp = 0xFFFD;
    return 1;
}

static int utf8_encode(unsigned int cp, unsigned char* out) {
    if (cp < 0x80) { out[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (unsigned char)(0xC0 | (cp >> 6));
        out[1] = (unsigned char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (unsigned char)(0xE0 | (cp >> 12));
        out[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (unsigned char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (unsigned char)(0xF0 | (cp >> 18));
    out[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (unsigned char)(0x80 | (cp & 0x3F));
    return 4;
}

static unsigned char* read_file(const char* path, long* size) {
    FILE* f = fopen(path, "rb");
    if (!f) { *size = 0; return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char* buf = (unsigned char*)malloc((size_t)n + 1);
    if (!buf) { fclose(f); *size = 0; return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { /* 读短了照用已读部分 */ }
    buf[n] = 0;
    fclose(f);
    *size = n;
    return buf;
}

static void write_u16(const char* path, const unsigned int* ids, long n) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "写不了 %s\n", path); return; }
    unsigned char* buf = (unsigned char*)malloc((size_t)n * 2);
    for (long i = 0; i < n; i++) {
        buf[i * 2]     = (unsigned char)(ids[i] & 0xFF);
        buf[i * 2 + 1] = (unsigned char)(ids[i] >> 8);
    }
    fwrite(buf, 1, (size_t)n * 2, f);
    fclose(f);
    free(buf);
    printf("  %s：%ld tokens\n", path, n);
}

static long encode_text(const unsigned char* s, long n,
                        const int* idmap, int unk_id, unsigned int* out, long cap) {
    long k = 0;
    for (long i = 0; i < n && k < cap; ) {
        unsigned int cp;
        int len = utf8_decode(s + i, &cp);
        i += len;
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == 0x3000) continue;
        int id = idmap[cp];
        out[k++] = (unsigned int)(id >= 0 ? id : unk_id);
    }
    return k;
}

/* 把一段 UTF-8 字节编码后追加进 dst（截到 cap 为止，超出的丢弃） */
static void emit_ids(const unsigned char* s, long n, const int* idmap, int unk_id,
                     unsigned int* dst, int* len, int cap) {
    for (long i = 0; i < n && *len < cap; ) {
        unsigned int cp;
        int l = utf8_decode(s + i, &cp);
        i += l;
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == 0x3000) continue;
        int id = idmap[cp];
        dst[(*len)++] = (unsigned int)(id >= 0 ? id : unk_id);
    }
}

/* ── 候选字排序：问答用字全部前置，组内按频次降序 ── */
typedef struct { unsigned int cp; long long key; } Cand;
static int cand_cmp(const void* a, const void* b) {
    const Cand* x = (const Cand*)a;
    const Cand* y = (const Cand*)b;
    if (x->key != y->key) return (x->key < y->key) ? 1 : -1;
    return (x->cp < y->cp) ? -1 : 1;
}

/* ① 建词表 ② 编码正文/问答 ③ 落盘。返回 0 成功。 */
int sanguo_build_corpus(void) {
    long raw_n = 0, qa_n = 0;
    unsigned char* raw = read_file("data/sanguo/raw.txt", &raw_n);
    unsigned char* qa = read_file("data/sanguo/qa_pairs.txt", &qa_n);
    if (!raw) { fprintf(stderr, "缺少 data/sanguo/raw.txt（三国演义全文）\n"); return 1; }
    if (!qa)  { free(raw); fprintf(stderr, "缺少 data/sanguo/qa_pairs.txt（问答对）\n"); return 1; }

    int* freq = (int*)calloc(SG_MAX_CP, sizeof(int));
    int* idmap = (int*)malloc((size_t)SG_MAX_CP * sizeof(int));
    unsigned char* in_qa = (unsigned char*)calloc(SG_MAX_CP, 1);
    if (!freq || !idmap || !in_qa) { fprintf(stderr, "OOM: vocab tables\n"); return 1; }
    for (int i = 0; i < SG_MAX_CP; i++) idmap[i] = -1;

    for (long i = 0; i < qa_n; ) {
        unsigned int cp;
        i += utf8_decode(qa + i, &cp);
        in_qa[cp] = 1;
        freq[cp] += 50;                 /* 问答用字加权，保证排序时不掉队 */
    }
    for (long i = 0; i < raw_n; ) {
        unsigned int cp;
        i += utf8_decode(raw + i, &cp);
        freq[cp]++;
    }

    Cand* cand = (Cand*)malloc((size_t)SG_MAX_CP * sizeof(Cand));   /* 稀疏，但一次分配够用 */
    if (!cand) { fprintf(stderr, "OOM: candidates\n"); return 1; }
    int ncand = 0;
    for (unsigned int cp = 1; cp < SG_MAX_CP; cp++) {
        if (freq[cp] == 0) continue;
        cand[ncand].cp = cp;
        cand[ncand].key = (long long)freq[cp] + (in_qa[cp] ? 1000000000LL : 0);
        ncand++;
    }
    qsort(cand, (size_t)ncand, sizeof(Cand), cand_cmp);

    unsigned int* itos = (unsigned int*)malloc(sizeof(unsigned int) * SG_VOCAB);
    int nv = 0, qa_chars = 0;
    for (int i = 0; i < ncand && nv < SG_VOCAB - 1; i++) {
        idmap[cand[i].cp] = nv;
        itos[nv++] = cand[i].cp;
        if (in_qa[cand[i].cp]) qa_chars++;
    }
    int unk_id = SG_VOCAB - 1;
    while (nv < SG_VOCAB - 1) {          /* 空位用 '?' 占位，正文不会出现 */
        itos[nv++] = '?';
    }
    idmap[0] = unk_id;                    /* cp=0 一律当未知 */

    printf("词表 %d（问答用字 %d 个强制入表），正文 %ld 字 / 不同字 %d\n",
           SG_VOCAB, qa_chars, raw_n, ncand);

    unsigned int* body = (unsigned int*)malloc(sizeof(unsigned int) * (size_t)(raw_n + 1));
    long body_len = encode_text(raw, raw_n, idmap, unk_id, body, raw_n + 1);
    long split = body_len * 9 / 10;
    write_u16("data/sanguo/train.bin", body, split);
    write_u16("data/sanguo/val.bin", body + split, body_len - split);

    /* 问答语料：每条「问：<q>答：<a>。」**正好铺满一个 SG_QA_REC token 的训练窗**
     * （不够就用换行补齐），整份重复 SG_REPEAT_QA 遍。
     * ★ 为什么必须按窗对齐：模型只看长度 32 的窗口。若问答对在字节流里任意错位，
     *   同一句话里「答：」会落到位置 0..20 的任意一处，位置编码把一个模式摊成十几种
     *   形态，微调就学不牢 —— 实测 147 条配对训 12000 步仍会答错，且答错时给出的都是
     *   「这个位置上的多数答案」（首字置信度还能到 1.00）。
     *   铺满训练窗后，训练输入与推理输入逐 token 同构：问题永远从位置 0 起，
     *   答案永远在同一位置 —— 这才是「让它背住」的前提。 */
    int nl_id = idmap[(unsigned int)'\n'];

    long npairs = 0;                     /* 先数行：缓冲按精确条数分配，别靠字节数估 */
    for (long i = 0; i < qa_n; i++) if (qa[i] == '\n') npairs++;
    if (qa_n > 0 && qa[qa_n - 1] != '\n') npairs++;

    long qa_cap = npairs * SG_REPEAT_QA * SG_QA_REC;
    unsigned int* qabuf = (unsigned int*)malloc(sizeof(unsigned int) * (size_t)qa_cap);
    long qa_len = 0;
    unsigned int rec[SG_QA_REC];

    for (int rep = 0; rep < SG_REPEAT_QA; rep++) {
        long i = 0;
        while (i < qa_n) {
            long line_start = i;
            while (i < qa_n && qa[i] != '\n') i++;
            long line_end = i;
            if (i < qa_n) i++;
            long tab = line_start;
            while (tab < line_end && qa[tab] != '\t') tab++;
            if (tab >= line_end) continue;      /* 跳过空行/坏行 */

            int rl = 0;
            emit_ids((const unsigned char*)"问：", strlen("问："), idmap, unk_id, rec, &rl, SG_QA_REC);
            emit_ids(qa + line_start, tab - line_start, idmap, unk_id, rec, &rl, SG_QA_REC);
            emit_ids((const unsigned char*)"答：", strlen("答："), idmap, unk_id, rec, &rl, SG_QA_REC);
            emit_ids(qa + tab + 1, line_end - tab - 1, idmap, unk_id, rec, &rl, SG_QA_REC);
            emit_ids((const unsigned char*)"。", strlen("。"), idmap, unk_id, rec, &rl, SG_QA_REC);
            while (rl < SG_QA_REC) rec[rl++] = (unsigned int)nl_id;   /* 补满一窗 */

            if (qa_len + SG_QA_REC > qa_cap) break;
            memcpy(qabuf + qa_len, rec, sizeof(rec));
            qa_len += SG_QA_REC;
        }
    }
    write_u16("data/sanguo/qa.bin", qabuf, qa_len);

    FILE* f = fopen("data/sanguo/meta.bin", "wb");
    if (!f) { fprintf(stderr, "写不了 meta.bin\n"); return 1; }
    int vocab_size = SG_VOCAB;          /* 宏是字面量，取不了地址 */
    fwrite(&vocab_size, sizeof(int), 1, f);
    for (int i = 0; i < SG_VOCAB; i++) {
        unsigned char buf[8];
        int len;
        if (i == unk_id) { memcpy(buf, "<unk>", 5); len = 5; }
        else len = utf8_encode(itos[i], buf);
        fwrite(&len, 1, 1, f);
        fwrite(buf, 1, (size_t)len, f);
    }
    fclose(f);

    /* 给人看的同一份词表 */
    f = fopen("data/sanguo/meta.txt", "w");
    if (f) {
        for (int i = 0; i < SG_VOCAB; i++) {
            unsigned char buf[8];
            int len;
            if (i == unk_id) { memcpy(buf, "<unk>", 5); len = 5; }
            else len = utf8_encode(itos[i], buf);
            fwrite(buf, 1, (size_t)len, f);
        }
        fclose(f);
    }

    free(raw); free(qa); free(freq); free(idmap); free(in_qa);
    free(cand); free(itos); free(body); free(qabuf);
    printf("语料就绪：data/sanguo/{train,val,qa,meta}.bin\n");
    return 0;
}
