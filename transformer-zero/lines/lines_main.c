/* =============================================================================
 * lines_main.c - 学习线合集入口（派发器）
 *
 * 用法：
 *   ./lines_all list          列出所有线
 *   ./lines_all embed         跑一条线（= exec ./line_01_embed）
 *   ./lines_all all           按注册顺序全跑
 *
 * 环境变量：
 *   LINE_QUIET=1    安静模式：过程不打印，只有 check 失败才冒一行（适合 CI）
 *
 * 退出码：失败的 check 总数（单跑 = 该线的失败数，all = 各自之和）
 *
 * ① 定位
 *    只做一件事：把 `<名字>` 翻译成同目录下的独立可执行体并 exec 它，转发退出码。
 *    "线本身怎么跑"不归它管 —— 那是各线自己的 main（CLion 里可点的那种）。
 *
 * ② 源码锚点
 *    ~/cppproject/myos/CMakeLists.txt:255-300（同一套 lines 约定的源头）
 *    → 那边用 Catch2 TEST_CASE 做可点击入口；本项目是纯 C，改用「一文件一 exe」。
 *
 * ③ 动机（为什么不把七条线链进来）
 *    ★ 链进来 = 一个 .c 同时属于 lines_all 和 line_NN 两个目标。CLion 对每个文件
 *      只挑一个目标当解析上下文，挑中 lines_all 时 main 所在的那段若被条件编译
 *      关掉，绿箭头整片消失，而命令行一切正常（myos 为此拆过一次）。
 *    ★ 派发器方案的代价只有进程数：`all` 起 7 个子进程，各线原本就要跑几十秒
 *      （三条训练线现场训练），进程启动开销可以忽略。
 *
 * ④ demo
 *    ./build/lines_all embed          → 与 ./build/line_01_embed 输出逐字节相同
 *    LINE_QUIET=1 ./build/lines_all all → 全绿时无输出，退出码 0
 *    ./build/lines_all nope           → 打印候选名单，退出码 2
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "_shared/line.h"

extern const LineDef g_line_registry[];
extern const int g_line_count;

static char g_dir[1024];   /* lines_all 所在目录：兄弟二进制都在这儿 */

/* 从 argv[0] 取目录（"build/lines_all" → "build"；纯名字 → "."）。
 * 用不到 /proc/self/exe：CLion 与脚本都按路径启动，argv[0] 够用且跨平台。 */
static void resolve_dir(const char* argv0) {
    const char* slash = strrchr(argv0, '/');
    if (slash == NULL) {
        strcpy(g_dir, ".");
        return;
    }
    size_t n = (size_t)(slash - argv0);
    if (n >= sizeof(g_dir)) n = sizeof(g_dir) - 1;
    memcpy(g_dir, argv0, n);
    g_dir[n] = '\0';
}

/* exec 一条线，返回它的退出码（失败 check 数）。 */
static int run_one(const LineDef* def) {
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "\"%s/%s\"", g_dir, def->exe);
    int rc = system(cmd);
    if (rc == -1) {
        fprintf(stderr, "无法启动 %s\n", cmd);
        return 1;
    }
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    fprintf(stderr, "%s 异常终止（信号 %d）\n", def->exe, WIFSIGNALED(rc) ? WTERMSIG(rc) : -1);
    return 1;
}

int main(int argc, char** argv) {
    resolve_dir(argv[0]);

    if (argc < 2 || strcmp(argv[1], "list") == 0 || strcmp(argv[1], "help") == 0) {
        printf("学习线列表（用法: ./lines_all <名字> | all | list）:\n");
        printf("按序号读：1-4 机制线（纯前向）→ 5 训练线 → 6-7 验证线\n\n");
        for (int i = 0; i < g_line_count; i++) {
            printf("  %d. %-13s %s\n", i + 1, g_line_registry[i].name, g_line_registry[i].title);
        }
        printf("\n直接点：在 CLion 里打开 lines/line_NN_*.c，点 main 旁的绿箭头即可单跑\n");
        printf("提示: LINE_QUIET=1 安静模式，只有校验失败才打印\n");
        return 0;
    }

    if (strcmp(argv[1], "all") == 0) {
        int fails = 0;
        for (int i = 0; i < g_line_count; i++) fails += run_one(&g_line_registry[i]);
        if (fails == 0) printf("\n\033[32m\033[1m✅ 全部 %d 条线通过\033[0m\n", g_line_count);
        else printf("\n\033[31m\033[1m❌ 共 %d 项校验失败\033[0m\n", fails);
        return fails;
    }

    for (int i = 0; i < g_line_count; i++) {
        if (strcmp(argv[1], g_line_registry[i].name) == 0) return run_one(&g_line_registry[i]);
    }

    fprintf(stderr, "Unknown line: %s\n\n可用:\n", argv[1]);
    for (int i = 0; i < g_line_count; i++) fprintf(stderr, "  %s\n", g_line_registry[i].name);
    return 2;
}
