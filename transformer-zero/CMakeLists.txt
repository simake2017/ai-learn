cmake_minimum_required(VERSION 3.16)
project(transformer-zero C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wno-unused-result")

# ============================================================
# 核心源文件（所有算子，不含 main.c）
# ============================================================
set(CORE_SOURCES
    c/matrix.c
    c/activations.c
    c/layernorm.c
    c/attention.c
    c/model.c
    c/autodiff.c
    c/backward.c
    c/optimizer.c
    c/dataloader.c
)

# ============================================================
# 主程序: ./transformer
# ============================================================
add_executable(transformer ${CORE_SOURCES} c/main.c)
target_link_libraries(transformer m)

# 三国演义流水线：预训练 → 问答微调 → 交互对话
add_executable(sanguo ${CORE_SOURCES} c/sanguo.c c/sanguo_corpus.c)
target_link_libraries(sanguo m)

# ============================================================
# 单元测试: 每个 test_XX 独立链接 CORE_SOURCES
# ============================================================
set(TESTS
    test_01_embedding
    test_02_matmul
    test_03_layernorm
    test_04_qkv
    test_05_attention
    test_06_gelu
    test_07_softmax
    test_08_crossentropy
    test_09_residual
    test_10_forward
    test_11_gradient
    test_12_adamw
    test_13_backward
)

foreach(test_name ${TESTS})
    add_executable(${test_name} test/${test_name}.c ${CORE_SOURCES})
    target_include_directories(${test_name} PRIVATE .)
    target_link_libraries(${test_name} m)
endforeach()

# ============================================================
# 学习线: lines/（端到端调用链，逐跳日志，非单元测试）
#
#   每条线 = 一个独立可执行体（目标名与源文件同名），文件末尾有无条件 main：
#   打开 lines/line_01_embed.c，CLion 会在 main 旁画绿箭头，点一下单跑，F5 单步。
#
#   ★ 每个 .c 只属于一个目标，绝不编进 lines_all —— 同一文件属于两个目标时，
#     CLion 会自选一个当解析上下文，选错则绿箭头消失（myos 踩过，见其
#     CMakeLists.txt:265-274）。lines_all 因此降级为派发器，按名字 exec 兄弟二进制。
#
#   ./lines_all list        列出所有线
#   ./lines_all <名字>      跑一条线（等价于直接跑 line_NN_xxx）
#   ./lines_all all         全跑（LINE_QUIET=1 安静模式，可进 CI）
# ============================================================
set(LINE_FILES
    lines/line_01_embed.c
    lines/line_02_ln_attn.c
    lines/line_03_multi_head.c
    lines/line_04_causal_mask.c
    lines/line_05_tiny_train.c
    lines/line_06_trained_attn.c
    lines/line_07_generate.c
)

set(LINE_TARGETS "")
foreach(line_file ${LINE_FILES})
    get_filename_component(line_target ${line_file} NAME_WE)
    add_executable(${line_target} ${line_file} lines/_shared/line.c ${CORE_SOURCES})
    target_include_directories(${line_target} PRIVATE . lines/_shared)
    target_link_libraries(${line_target} m)
    list(APPEND LINE_TARGETS ${line_target})
endforeach()

# 派发器：只链注册表与 harness，不含任何线本体
add_executable(lines_all lines/lines_main.c lines/lines_registry.c lines/_shared/line.c)
target_include_directories(lines_all PRIVATE . lines/_shared)

# 每条线同时注册成 CTest 用例：`ctest` 一次跑全部，CLion 的 CTest 面板也能按条点
enable_testing()
foreach(line_target ${LINE_TARGETS})
    add_test(NAME ${line_target} COMMAND ${line_target})
endforeach()
