# Transformer 从零实现 - 教学项目

> **用 C 手写 Transformer + 数值微分算梯度 + Python 画图**，从最底层理解大语言模型。

## 🎯 项目目标

> 📌 **下一步做什么？看 [ROADMAP.md](ROADMAP.md)** —— 从"能转的发动机"到"能跑的车"。

让你**完整实现**一个微型 GPT（600K 参数），并理解：

1. ✅ Token id 怎么变成向量
2. ✅ Q/K/V 是什么，Attention 怎么算
3. ✅ MLP / 残差 / LayerNorm 的作用
4. ✅ 交叉熵损失怎么算
5. ✅ **梯度**是什么，**数值微分**怎么算
6. ✅ AdamW 怎么用梯度更新参数
7. ✅ 训练完后怎么"生成"下一个 token

## 📁 项目结构

```
transformer-zero/
├── c/                       # C 核心代码（~600行）
│   ├── transformer.h        # 数据结构 + API
│   ├── matrix.c             # matmul + residual
│   ├── activations.c        # GELU + softmax + crossentropy
│   ├── layernorm.c          # LayerNorm
│   ├── attention.c          # 多头因果 Attention
│   ├── model.c              # 完整 GPT forward
│   ├── dataloader.c         # 数据加载器
│   ├── autodiff.c           # 数值微分（保留作梯度对拍 oracle）
│   ├── backward.c           # ★ 解析梯度：全部算子的反向 + gpt_backward
│   ├── optimizer.c          # AdamW
│   ├── sanguo.c             # ★ 三国全流程：一键建语料 → 预训练 → 微调 → 交互对话
│   ├── sanguo_corpus.c      # ★ 三国语料预处理（纯 C，在程序里现场建 bin）
│   └── main.c               # 莎士比亚 demo 入口（数值梯度，仅作对照）
├── python/                  # Python 胶水
│   ├── train.py             # 一键训练
│   ├── prepare_sanguo.py    # 早期 Python 版预处理（已被 sanguo_corpus.c 取代，留作对照）
│   ├── visualize.py         # 画 loss + attention
│   └── inference_demo.py    # "我喜欢苹果" 演示
├── data/                    # tinyshakespeare + sanguo/（三国语料与问答对）
├── docs/                    # 8 篇教学文档（建议先读！）
│   ├── 01-OVERVIEW.md
│   ├── 02-EMBEDDING.md
│   ├── 03-ATTENTION.md
│   ├── 04-MLP.md
│   ├── 05-FORWARD.md
│   ├── 06-AUTODIFF.md
│   ├── 07-OPTIMIZER.md
│   └── 08-INFERENCE.md
├── build.sh                 # 编译
├── run.sh                   # 训练 + 推理
└── README.md                # 本文件
```

## 🚀 快速开始

```bash
cd /home/magene/runtime/ai/ai-learn/transformer-zero

# 1. 编译
bash build.sh

# 2. 测试模型结构（小模型过拟合测试）
./build/transformer overfit

# 3. 三国演义全流程 —— 一条命令，从源码自举
./build/sanguo                        # 缺语料就建、缺 checkpoint 就训，然后进问答
#   首次约 110 秒（预训练 35s + 微调 72s），之后直接进问答

# 想拆开看每一步：
./build/sanguo prep                   # 只建语料（纯 C，不需要 Python）
./build/sanguo pretrain 3000          # 全文预训练 → data/sanguo/base.bin  ~35 秒
./build/sanguo finetune 6000          # 问答对微调 → data/sanguo/model.bin ~72 秒
./build/sanguo selftest               # 8 条固定样例自检
./build/sanguo chat                   # 交互：问> 关羽的义兄是谁
./build/sanguo train                  # 强制重建语料 + 重训 + 进问答

# 4. 莎士比亚老流程（数值梯度，仅作对照，很慢）
./build/transformer demo
```

### 在 CLion 里点一下就跑

- **每条学习线**：打开 `lines/line_NN_*.c`，点 `main` 旁的绿箭头。每条线是独立 CMake
  目标（`line_01_embed` …，7 条均已注册进 CTest）；`./build/lines_all <名字>` 是等价的
  多进程派发器。
- **三国问答**：打开 `c/sanguo.c`，点 `main` 旁的绿箭头。不带参数运行 = 一键自举：
  缺语料就从 `data/sanguo/raw.txt` + `qa_pairs.txt` 现场生成，缺 checkpoint 就预训练 +
  微调，然后直接进 `问>` 交互。程序会自己把工作目录切到项目根（找 `data/sanguo/raw.txt`
  为准），所以 CLion 默认的 `build/` 工作目录也能跑。

## 📚 学习路径

### 第一步：先读文档（30 分钟建立直觉）

按顺序读 `docs/`：

1. **01-OVERVIEW** — Transformer 整体架构和数据流
2. **02-EMBEDDING** — token id → 向量 + 位置编码
3. **03-ATTENTION** — Q/K/V + 因果掩码 + 多头
4. **04-MLP** — FFN + GELU + 残差
5. **05-FORWARD** — 完整 forward 流程
6. **06-AUTODIFF** — 数值微分原理
7. **07-OPTIMIZER** — AdamW 算法
8. **08-INFERENCE** — 自回归生成

### 第二步：看代码（2 小时）

读 `c/` 文件，按 `transformer.h → matrix.c → ... → main.c` 顺序。

### 第三步：跑起来（30 分钟）

```bash
bash build.sh
./build/transformer overfit
```

### 第四步：实验（持续）

- 修改 `c/model.c:config_init()`，试不同模型规模
- 改 `c/main.c` 的训练超参数
- 对比不同 n_layer、n_embd 的训练效果

## 🔧 技术决策

| 决策 | 选择 | 理由 |
|---|---|---|
| 语言 | **C + Python 胶水** | C 看底层，Python 看图 |
| Token | **字符级** | vocab=65，最简 |
| 数据 | **tinyshakespeare** | 1MB，训练快 |
| 反向 | **解析梯度**（+ 数值梯度对拍） | 快两个数量级，且可被数值梯度验证 |
| 优化器 | **AdamW** | 工业标配 |
| 规模 | vocab=65, embd=128, 6 层 | CPU 可训练 |

## ⚠️ 已知限制

1. **数值微分极慢**：120 万参数 × 2 次 forward = 每步数分钟
   - 另有解析梯度 `c/backward.c`（`test_13_backward` 与数值梯度对拍通过），
     三国模型 5.9 万参数约 12 ms/步
2. **中文只做到"记忆式问答"**：三国模型对 147 条训练问答对 **147/147 全对**（6000 步
   微调，损失 0.19），但没背过的问题会答错 —— 例：问「谁是卧龙」答「孙权」（置信度
   0.94），训练集里只有「谁被称为卧龙」。
   - ★ 关键设计：问答对必须**铺满 32 token 的训练窗**（`c/sanguo_corpus.c`）。早先按
     字节流任意错位喂，同一句话的「答：」会落在位置 0..20 各处，位置编码把一个模式
     摊成十几种形态，训 12000 步仍有答错的；对齐后 6000 步就全背下来
3. **词表 1024**：覆盖正文 91.75%，生僻字归 `<unk>`
4. **没有 KV Cache**：推理时每次重算整段 forward
5. **问答不是推理**：它是在背 `问：…答：…` 的配对，不是理解三国

## 🤔 关于"我喜欢苹果，它真好吃"

你想要的演示（中文）是真实的 GPT 任务，但本项目是字符级英文。

**要演示中文，需要**：
1. 中文语料（如宋词 1MB）
2. 字符级 vocab（4000+ 字）或 BPE vocab
3. 更大模型（>10M 参数）
4. 长时间训练（小时级）

**现在的做法（已落地）**：

```bash
./build/sanguo chat
问> 关羽的义兄是谁
答：刘备。   [首字置信度 1.00]
```

它是字符级中文（三国演义 60 万字 + 147 条问答对微调）的最小演示，
**能答学过的问法，不能推理没学过的问题** —— 置信度低于 0.6 时通常就是没学过。

真要做开放域问答，仍然建议用预训练模型（HuggingFace）。

## 📊 与其他项目对比

| 项目 | 实现 | 性能 | 教学性 |
|---|---|---|---|
| **本项目** | C + 数值微分 | ⭐ | ⭐⭐⭐⭐⭐ |
| nanoGPT | Python + autograd | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| llm.c | C/CUDA + 手写 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

**建议**：
- 想理解算法 → 本项目 + nanoGPT
- 想做实际训练 → nanoGPT
- 想理解底层 → llm.c
- 想做生产 → HuggingFace + vLLM

## 🐛 故障排查

| 问题 | 解决 |
|---|---|
| 编译失败 | `apt install gcc` |
| 找不到数据 | `ls data/` 检查 train.bin |
| 训练超慢 | 用 `overfit` 模式（小模型快速测试）|
| loss 不下降 | 检查数值微分是否正确（对比解析梯度）|

## 📝 笔记

- 数据：`/home/magene/runtime/ai/ai-learn/transformer-zero/data/`
- 模型规模：`vocab=65, n_embd=128, n_layer=6, n_head=4` ≈ 120万参数
- 单步时间：~5分钟（数值微分）
- 1 epoch：~5小时（100步）

---

**祝你学得愉快！** 🎉