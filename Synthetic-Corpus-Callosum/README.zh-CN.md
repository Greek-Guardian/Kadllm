# Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato’s Key and the Rank of the World Conjecture

[论文 PDF](paper.pdf) · [arXiv](https://arxiv.org/abs/2612.47086) · [Qwenlet r64 权重直链](https://media.githubusercontent.com/media/Greek-Guardian/Kadllm/main/Synthetic-Corpus-Callosum/checkpoints/qwenlet-r64.safetensors) · [全部权重与切点](README.md#checkpoint-guide) · [校验清单](registry/bridges.json)

新实验请从[通用训练与推理](docs/portable.md)和[数据复现](data/README.md)开始。Llama、Qwen2.5、Qwen3、Qwen3.5/3.8、Gemma 4 和 Muse 的文本主干现支持[统一适配与历史权重绑定](docs/special.md)，使用 `relay.py data`、`train`、`infer`。历史实验入口保留各自的分词方式和权重格式。

Synthetic Corpus Callosum（SCC）是我们在研发 [Kadllm](../README.zh-CN.md) 过程中衍生出的独立研究。冻结两个模型，让供体执行前几层，用一个固定仿射映射把残差流交给受体的后半段，再把生成的真实词元反馈给下一步。

## 从 Qwen3-8B-Base → Qwen3-4B-Base 的 r64 开始

8B 执行前 4 层，4B 从第 5 层继续。每个位置先把 4,096 维状态压到 64 维，再还原到 2,560 维。这个版本从全秩 KL 桥的截断 SVD 初始化，继续用纯 KL 训练 U、V 和偏置 10,000 步。因子权重衰减为 0.01，偏置为 0。发布的文件仅 1,714,496 字节，底座需单独下载。

| 论文表 4，每项 256 组 | 全秩 | r16 | r32 | **r64** | r64 相对全秩保留率 |
|---|---:|---:|---:|---:|---:|
| SQuAD EM | 83.59% | 28.12% | 51.17% | **76.17%** | 91.12% |
| GSM8K | 85.55% | 14.45% | 34.77% | **57.42%** | 67.12% |

在这组实验里，阅读与多步计算对带宽的需求不同。64 是受体宽度的 2.5%，不能直接换算成模型大小或解码耗时的降幅。

### 下载和运行

先安装 Git LFS、Python 3.11+ 和与 CUDA 匹配的 PyTorch。以下命令只下载 r64。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch https://github.com/Greek-Guardian/Kadllm.git
cd Kadllm/Synthetic-Corpus-Callosum
git lfs pull --include="Synthetic-Corpus-Callosum/checkpoints/qwenlet-r64.safetensors"
python -m pip install numpy safetensors 'transformers==5.8.1' accelerate
python bridges.py verify qwenlet-r64
python qwenlet.py --bridge qwenlet-r64 --smoke-test --max-new-tokens 24
```

示例以 BF16 加载底座，保留的层以 FP32 运行。r64 在 RTX 4090 上通过了 8 条提示的缓存与冷算校验。全程 BF16 时，第 3 条提示第 8 步的首选词元发生变化。[查看训练实现](experiments/rank64/train/train.py)。

也可以直接下载上方文件放入 checkpoints/。首次运行自动读取两个指定版本的底座。离线时可加 `--models /path/to/models`，目录内放 Qwen3-8B-Base 和 Qwen3-4B-Base。模型使用共享词元 ID，双端分别维护增量缓存。自检逐题对照前 8 步或提前结束前的全部步骤，检查首选词和对应 logp。自定义问题可以替换 `--smoke-test` 为 `--check-cache 'Once upon a time'`。

**如何选择 GSM8K 协议？** 下方 Qwenlet r64 使用四示例、512 词元；[Gemma 31B → Qwen 27B 秩实验](docs/special.md#rank-evaluation)使用苹果和铅笔两个示例、前 256 道去重题、256 词元。请在同一协议内计算相对全秩保留率。

### 在 GPU 上复现表 4 的 GSM8K

下载桥后，在本目录运行以下命令。

```bash
python gsm8k.py --output predictions.jsonl
python analysis/check_gsm8k.py predictions.jsonl
```

程序校验 GSM8K 原始数据，用训练集零基第 0、5、11、19 条构造四个分步示例，先用 8 道独立题核验双端缓存，再测筛选后零基第 64–319 题。贪心生成最多 512 词元，遇 EOS、下一题或完整答案行停止。按下一题前最后一个带标记的数字评分，未解析计错。最后一行输出正确率，论文参考值为 **147/256**。硬件、批次布局和库版本可能改变贪心选择。历史目录 `experiments/rank64` 的 256 词元井号协议另计。

离线运行可加 `--models ./models --data ./gsm8k`，分别放置上述底座和[原始 train.jsonl、test.jsonl](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data)。请使用尚不存在的输出文件名。

### 无 GPU 复核

```bash
python analysis/rank_curve.py
python analysis/paired.py
```

只需 NumPy。前者从[逐题记录](results/qwenlet-items.csv)复算表 4，后者按机器分层复算 4B→27B 回答阶段蒸馏桥的[三方数学结果](results/summary.csv)。两者都按题配对重采样 10,000 次。原始题文和模型底座不在仓库中。

### 代码入口

- [桥加载器](bridges.py) 支持全秩与低秩，先核 SHA、尺寸、浮点类型及有限性。[Qwenlet 生成示例](qwenlet.py) 只适配同词表 Qwen3。
- [研究代码导览](docs/research.md) 说明训练、评测和历史工作目录。[实验索引](experiments/README.md) 包含低秩、GRPO 和因果干预。部分脚本需要外部实验数据、切层导出或特定推理引擎。
- [权重登记](registry/bridges.json) 按实际完成块数记录切点。MiQwen 表 7 的 25→18 对应零基索引，执行时用 26→19。训练文件与推理导出的哈希分别记录，推理文件不能恢复优化器状态。
- 源码遵循仓库[许可证](../LICENSE)。底座和数据集须另行按各自条款取得。涉及 Llama 的实验为 Built with Llama，见[许可协议](docs/LLAMA-3.2-LICENSE)及[声明](NOTICE)。

## 附录 · 评测边界

我们在开发阶段迭代过提示模板、示例、生成上限、停止规则和答案解析。复现时先用独立小样检查输出，再冻结协议，对同一组基线和实验臂采用相同题目与计分规则。表 4 的 SQuAD 用三条短答示例、最多 64 词元，GSM8K 用分步示例和 Answer: 答案行、最多 512 词元。表 7 使用另一套全量口径，不能混用分母。

跨词表实验须区分可见前缀重切与逐片因果映射。共享词表则直接传递控制词元，尤其不要把思考标记拆成普通文本。4B→27B 的非思考聊天实验使用回答阶段桥、贪心解码和 2,048 词元预算。报告准确率时同时检查解析率与触长率，区分三井号答案被漏判和真实答错。匹配的对照支持该协议内的比较，换模板、底座版本、批形状或数值精度后应重新验证。
