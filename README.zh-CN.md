# Kadllm

**一个仓库，两篇论文。** 主项目 [Kadllm](src/kadllm/) 研究快手电商广告的生成式召回。第二篇论文探讨两个冻结语言模型之间需要传递多少信息。

**[Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato’s Key and the Rank of the World Conjecture](Synthetic-Corpus-Callosum/paper.pdf)**

[论文 PDF](Synthetic-Corpus-Callosum/paper.pdf) · [代码与权重位于 `Synthetic-Corpus-Callosum/`](Synthetic-Corpus-Callosum/README.zh-CN.md) · [arXiv](https://arxiv.org/abs/2612.47086)

[English](README.md) | 简体中文

**Kadllm** 开源了快手电商广告召回系统 **KAD** 中的两个组件。[WideTuning](#widetuning) 为门控前馈网络（FFN）扩展通道。[GRBeam](#grbeam共享前缀推理) 提供面向混合注意力语言模型的共享前缀解码内核。两者均可独立使用，无需接入内部训练数据或服务系统。

KAD 为每条广告创意分配一个多级语义 ID（SID）。模型根据用户交互历史逐级生成候选 SID，前缀树将每一步的扩展限制在合法前缀内。

1. **多任务持续预训练。** 物品 SID grounding 让模型双向学习物品描述与 SID 的映射，协同关系和电商领域知识提供额外监督。WideTuning 冻结原模型，在 17 层 FFN 中每层新增 64 个可训练通道，并同时训练新增词表行。开源工具负责 FFN 扩展，词表扩展需单独处理。
2. **召回 SFT。** 全参数微调的目标是预测下一件物品的 SID。InterGate 根据当前隐状态对长用户画像压缩出的四个软 token 分别加权，让不同候选前缀能侧重不同兴趣。
3. **近线召回。** GRBeam 每个请求只对交互上下文做一次预填充，从共享状态重放各束的短 SID 后缀。线上服务直接查询缓存的候选列表。

![WideTuning：冻结原分支并训练新增通道](assets/widetuning.png)

## 论文结果

以下实验分别评估 KAD 的不同阶段。开源示例展示组件用法，复现端到端结果还需要对应的数据、检查点和服务系统。

### 标题到 SID 预测与通用能力

给定视频标题，在前缀树约束下以束宽 128 解码。L1 Hit@128 统计至少有一个候选首级命中的标题占比，L1–2 Hit@128 要求同一候选的前两级依次命中。主干参数量以百万计，排除词嵌入、输出头和视觉编码器。

| 方法 | 新增 (M) | 可训练 (M) | L1 Hit@128 | L1–2 Hit@128 |
|---|---:|---:|---:|---:|
| LoRA (r=32) | 12.78 | 12.78 | 0.349 | 0.075 |
| LoRA (r=64) | 25.56 | 25.56 | 0.380 | 0.101 |
| Full fine-tuning | 0 | 498.11 | 0.435 | 0.117 |
| **WideTuning** | 3.34 | 3.34 | **0.506** | **0.174** |

在 Qwen3.5-0.8B 上，LoRA 参考配置覆盖全部 24 层的三个 FFN 投影及六个全注意力层的四个注意力投影。WideTuning 的可训练主干参数比秩 32 的 LoRA 少 73.8%。

| 模型 / 微调方式 | MMLU | C-Eval valid | HellaSwag | WinoGrande | ARC-Challenge |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B (原始基座) | 0.482 | 0.494 | 0.389 | 0.576 | 0.333 |
| LoRA (r=32) | 0.439 | 0.408 | 0.371 | 0.569 | 0.295 |
| WideTuning | 0.484 | 0.451 | 0.393 | 0.576 | 0.340 |

WideTuning 有四项分数与基座相差不超过 0.7 个百分点，C-Eval 下降 4.3 个百分点。实验缺少匹配的训练预算和方差估计。

### 个性化召回

前 128 个候选中有一个匹配下一件物品 SID 的指定深度即算命中。三组均进行召回 SFT，首组跳过持续预训练。

| 持续预训练 | L1 | L1–2 | 完整 SID |
|---|---:|---:|---:|
| 无 | 0.392 | 0.188 | 0.110 |
| 物品 SID 双向映射 | 0.440 | 0.255 | 0.197 |
| 完整配方 | **0.557** | **0.363** | **0.304** |

完整 SID 命中率提升 19.4 个百分点，反映整套预训练配方的收益。下表来自独立的画像融合实验，在同一召回负载下比较完整 SID 命中率和单卡吞吐。

| 画像输入 | 平均 token 数 | Hit@128 | 请求/秒 |
|---|---:|---:|---:|
| None | 0 | 0.288 | **85.13** |
| Text | 409.1 | 0.301 | 52.43 |
| Suffix | 4 | 0.315 | 73.52 |
| Prefix | 4 | 0.320 | 74.88 |
| Residual Fusion | 4 | 0.327 | 82.95 |
| **InterGate** | 4 | **0.335** | 79.92 |

### GRBeam 条件 SID 解码

单卡每批 32 条长度为 500 个 token 的合成提示，每个请求 256 束。每级先在 4,096 类上归一化，再为每个父节点保留 1,024 个合法子节点。每 10 毫秒采样一次整卡显存。在五种 Qwen3.5 规模上，两级 SID 解码时 GRBeam 比 OneLA 节省 30–44% 的峰值显存，吞吐最多下降 1.2%。

| 模型 | SID 级数 | GRBeam 请求/秒 | OneLA 请求/秒 | GRBeam GiB | OneLA GiB |
|---|---:|---:|---:|---:|---:|
| 27B | 2 | 12.33 | 12.47 | 64.1 | 94.7 |
| 0.8B | 3 | 134.8 | 144.3 | 5.73 | 9.11 |

另一项累积消融使用 0.8B 模型、三级 SID、每批 32 个请求、束宽 256，批内提示长度为 400–600 个 token。首步同时切换解码驱动并启用前缀共享。每行在上一行基础上增加一项改动。

| 累积配置 | 批耗时 (ms) | 请求/秒 | 峰值显存 (GiB) |
|---|---:|---:|---:|
| vLLM native beam | 130,982.0 | 0.24 | 59.04 |
| + Prefix sharing | 366.2 | 87.39 | 42.30 |
| + Stateless decoding | 392.2 | 81.59 | 6.30 |
| + SID-only head | 381.9 | 83.80 | 5.57 |
| + Beam-axis query tiling | 334.7 | 95.61 | 5.57 |

### 线上 A/B 实验

在快手电商广告场景中，完整系统使用 10% 流量进行了多周实验。相对对照组，**收入提升 2.23%**，**订单支付率提升 2.68%**。KAD 已在这些场景全量部署。

| 用户活跃度 | 收入相对提升 | 订单支付率相对提升 |
|---|---:|---:|
| 低 | +3.18% | +4.71% |
| 中 | +1.96% | +2.82% |
| 高 | +0.83% | +1.57% |

## 补充基准测试

公开的整模型脚本对全词表打分，吞吐无法与论文的条件 SID 解码直接比较。以下归档实验分别说明硬件、打分和显存统计方式。

<details>
<summary>全词表解码、内核消融及独立的分组 SID 实验</summary>

### 完整词表宽 beam 解码

所有路径使用相同随机 Qwen3.5-0.8B 权重（包含未使用视觉塔共约 853M 参数），BF16，batch **32**、前缀 **1024**、beam **256**、输出 **3**，均计算完整 **248,320 token 词表**。首个输出来自 prefill，随后执行两次 decode。

| GPU | 路径 | 整批时延，秒（95% CI） | 请求/秒 | 整卡采样峰值，GiB |
|---|---|---:|---:|---:|
| RTX 4090 | vLLM 0.19.0 原生 beam | 243.20 ± 9.80 | 0.13 | 20.17 |
| RTX 4090 | GRBeam，原始默认启动配置 | 1.889 ± 0.016 | 16.94 | 9.10 |
| RTX 4090 | OneLA 分支 | 1.575 ± 0.112 | 20.31 | 12.59 |
| H800 | vLLM 0.19.0 原生 beam | 204.93 ± 7.73 | 0.16 | 65.48 |
| H800 | GRBeam，原始默认启动配置 | 0.887 ± 0.002 | 36.08 | 9.33 |
| H800 | OneLA 分支 | 0.725 ± 0.002 | 44.13 | 12.82 |

Transformers 5.20.2 原生 beam 在该形状下两种 GPU 均 OOM。每配置三个独立进程，每进程预热三次、计时五次；置信区间基于进程均值。时延包含 prefill、decode、选束、同步和 CPU 输出转换。请求/秒 = batch / 平均时延，不是 token/s，也不是线上到达率容量。

vLLM 开启编译、CUDA Graph、chunked prefill 和前缀缓存，序列/token 调度预算为 256/8192，显存池比例为 0.8，跨调用缓存重置在计时外完成。其混合缓存块长 544 token，因此 512 token 前缀不能命中完整缓存块。较大差距包含原生 beam API 的重提交和调度成本，**不能据此对通用服务框架排名**。整卡采样显存包含预留分配及 vLLM 池，不等于活跃张量显存。

该形状下的 4090 全因子消融中，开启 gated-delta 加速后的几何时延比为 **0.248**（95% CI 0.240–0.257），对其余内核开关取平均；卷积和注意力的影响较小，且依赖形状。

该归档实验中的 OneLA 是分支实现，未验证为作者官方发布版。此组原始启动配置未进行对称调参：OneLA 分支更快，GRBeam 整卡采样显存更低，不能据此作算法本身排名。输出增加到 7 Token（batch 4、前缀 1024、beam 256）时，GRBeam / OneLA 时延为 4090 上 767 / 475 ms、H800 上 442 / 284 ms，体现后缀重放随输出增长的成本。

### 逐内核收益：完整三因子消融

归档实验对 GDN、卷积、注意力做了完整的 2³ 开关组合实验。以下是在上述 RTX 4090 配置下，开启某个内核相对关闭它的**端到端几何时延比**，对其他两个开关取平均；不是单算子的执行时长，也不是可相加的收益。

| 加速内核 | 开启 / 关闭时延比（95% CI） | 平均时延变化 | 结论 |
|---|---:|---:|---|
| **Triton gated-delta（GDN）** | **0.248（0.240–0.257）** | **降低 75.2%**，约 4.03× 加速 | 该形状下的主要加速来源。 |
| Triton 因果卷积 | 0.986（0.964–1.009） | 降低 1.4% | 区间包含 1，不能确认稳定收益。 |
| FlashAttention 前缀/后缀注意力 | 1.005（0.965–1.045） | 增加 0.5% | 区间包含 1，该形状下没有明确加速。 |

这些数据说明应按工作负载选择内核，而非假设全部开启一定最快。下方 benchmark 支持单独开启和组合开启三个内核。

### Gated-delta 分组优化

另一组两级条件 SID 实验使用 RTX 4090、每级 4,096 token、beam 256，只执行一次后缀 decode。与 GRBeam 原默认配置相比，分组前缀复用和末步 readout 展开在 **batch ≥ 8 时降低整批时延 6.6–10.4%**。部分结果：

| 前缀 | Batch | 原配置，ms | 分组优化，ms（95% CI） | 调优 OneLA 分支，ms（95% CI） |
|---:|---:|---:|---:|---:|
| 512 | 8 | 98.4 ± 4.4 | 89.2 ± 13.5 | 88.9 ± 10.3 |
| 512 | 32 | 461.2 ± 6.8 | 420.3 ± 20.3 | 422.5 ± 11.9 |
| 1024 | 8 | 172.9 ± 8.6 | 158.8 ± 3.9 | 161.6 ± 15.2 |
| 1024 | 32 | 772.4 ± 17.2 | 720.1 ± 26.5 | 722.7 ± 5.9 |

每配置三轮独立进程，每路径至少预热 50 次、交错计时 30 次，启动参数按 batch 在正式评估前选定。条件 SID 的输出头与评分口径不同于下方完整词表脚本，因此该脚本不能复现此表；算子脚本测量的是底层分组算子，不是完整应用实验。

研究中的 FP32 固定历史对照最大绝对误差低于 **1.6e-5**。BF16 候选集合并非完全相同，有限 beam 剪枝可能放大小分数差异。随机权重结果验证的是执行行为，不代表预训练模型的召回质量。

单层 GDN 微基准中，调优的逐 beam 递推为 **0.430 ms**，分组复用与末步展开降至 **0.164 ms**，调优 OneLA 为 **0.158 ms**。对称调参后的全部 16 个端到端形状中，GRBeam 相对 OneLA 从快 2.6% 到慢 1.4%；15/16 个配对 95% 区间包含持平。各形状 allocated 显存峰值相同；这里的计量口径不同于上面的整卡采样显存。

</details>

## 安装

Python 3.10+；声明的最低 PyTorch 版本为 2.2，实际验证使用了更新版本。

```bash
git clone https://github.com/Greek-Guardian/Kadllm.git
cd Kadllm
python -m pip install -e .
# NVIDIA CUDA 内核与 Qwen3.5 benchmark 依赖：
python -m pip install -e '.[cuda,benchmark]'
```

根据 PyTorch/CUDA 组合单独安装 [FlashAttention](https://github.com/Dao-AILab/flash-attention#installation-and-features)。CPU 导入不需要 Triton、Transformers 或 FlashAttention。benchmark 可选依赖固定 Transformers 5.20.2；vLLM 请使用独立环境及其兼容依赖。下文完整词表对比采用 vLLM 0.19.0。

## WideTuning

在 gated MLP 的中间维度增加独立分支：

```text
f(x) = down(act(gate(x)) * up(x))
     + extra_down(act(extra_gate(x)) * extra_up(x))
```

新增 `extra_down` 零初始化，扩展瞬间保持原函数。原参数与新增参数彼此独立，冻结原分支后，AdamW 权重衰减也不会更新它。对隐藏维度 `d`、新增宽度 `r` 的无偏置模块，新增参数量为 `3*d*r`。两个分支均参与计算；这是带输入相关门控的稠密容量扩展，没有显式专家路由器。

### 接入已有模型

```python
import torch
from kadllm import install_widetuning

# model 是已加载的 torch.nn.Module。
model.requires_grad_(False)
plan = {"model.layers.0.mlp": 256, "model.layers.1.mlp": 256}
manifest = install_widetuning(model, plan)
optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
# 接下来使用自己的 forward、loss.backward() 和 optimizer.step()。
```

从模型 `named_modules()` 中选择真实路径，不依赖模型名称猜测。`install_widetuning` 只冻结所选 MLP 的原分支；其余参数需要如上单独冻结，或显式开启希望训练的参数。必须在安装新增分支**之后**创建优化器。

单个 MLP 或自定义投影名称：

```python
from kadllm import GatedMLPSpec, WideTuningMLP

expanded = WideTuningMLP(mlp, extra_width=256)
dense = expanded.to_dense()
# 自定义名称时传入 spec=GatedMLPSpec(
#     gate="w1", up="w3", down="w2", activation="activation")
```

`to_dense()` 将通道拼接回常规的三个投影，消除双分支执行开销；加宽后的 FLOPs 仍高于原始 MLP。保存 expansion manifest、spec、冻结设置和 `state_dict`；恢复时先在新基座上安装相同扩展。合并后的 checkpoint 需要同步更新模型各层宽度及配置，再调用模型加载器；目前不自动处理 `save_pretrained()` 重建。

支持普通 `nn.Linear` gate/up/down 投影。融合投影、量化、MoE 和分片模型需要额外适配。初始化函数保持是数学意义上的保证，合并可能改变浮点舍入。冻结原权重**不代表**新增分支训练后通用语言行为完全不变。

## GRBeam：共享前缀推理

```text
每个请求 prefill 一次 → 只读前缀状态
                             ↓
beam token 历史 → 重放短后缀 → 打分/选束
                             ↑
                       复用同一前缀
```

batch 为 `B`、beam 为 `W` 时，持久前缀状态保持 `B` 份，而不是 `B*W` 份。选取父 beam 时只重排 token 历史。加速 gated-delta 内核按请求读取初始状态，不写回每个 beam 的最终状态；卷积读取共享前缀窗口；全注意力通过 log-sum-exp 统计量合并前缀和因果后缀两部分。

重放以重复计算短后缀换取更少的状态搬运，适合短输出、宽 beam；输出变长后重放成本会上升。torch 参考实现可能分配 beam 级中间张量，不承诺与加速内核具有相同显存效率。

### 无需下载模型即可运行

```python
import torch
from kadllm import grbeam_search
from kadllm.adapters import ReferenceHybridLM

model = ReferenceHybridLM(vocab_size=32).eval()
prompts = torch.randint(0, 32, (2, 5))
with torch.inference_mode():
    result = grbeam_search(model, prompts, widths=[2, 3, 4])
print(result.tokens.shape)  # [2, 4, 3]
print(result.valid)         # 约束条件下各 beam 槽位是否有效
```

这是用于展示接入方式的微型随机模型。对已加载的 dense Qwen3.5 模型：

```python
from kadllm.adapters import Qwen35GRBeamAdapter

# Qwen3_5ForConditionalGeneration；eval 模式、单设备、无 padding 文本输入。
adapter = Qwen35GRBeamAdapter(
    model.model.language_model, model.lm_head,
    gdn_backend="triton", conv_backend="triton", attention_backend="flash_attn",
    gdn_triton_config=(16, 1, 1, 8),
)
with torch.inference_mode():
    result = grbeam_search(adapter, input_ids, widths=[256, 256])
```

`Qwen3_5ForCausalLM` 的 text model 参数应传 `model.model`。启动配置含义为 `(value_tile, warps, stages, beam_group)`，请针对硬件调参。分组前缀读取和末步 readout 展开是可选优化。适配器当前支持默认 RoPE、无 padding、纯文本 dense Qwen3.5。BF16 候选排序可能与原生推理不同，上线前需要验证自己的训练 checkpoint。

其他架构可实现 `GRBeamAdapter.prefill(input_ids)`，返回 `PrefillResult(logits[B,V], state)`，以及 `decode(history[B,W,T], state)`，返回 `[B,W,V]` logits。decode 必须从只读前缀重放完整后缀，不能修改前缀。也可直接调用 `kadllm.ops` 中的算子，张量布局见函数 docstring。

| 组件 | 通用路径 | 加速路径 | 反向传播 |
|---|---|---|---|
| Gated delta | PyTorch CPU/MPS/CUDA | Triton | 仅 torch |
| 因果卷积 | PyTorch，任意正卷积宽度 | Triton，宽度 4、SiLU、无 bias | 仅 torch |
| 前缀/后缀注意力 | PyTorch，GQA、前缀 mask | FlashAttention，无 padding 前缀 | 仅 torch |
| WideTuning | PyTorch | 常规 PyTorch CUDA | 支持 |

GRBeam 支持固定深度、逐步束宽和布尔 token 约束；不包含 EOS 提前结束、长度惩罚、采样或连续批处理。约束在完整词表 log probability 上屏蔽非法 token，不对合法子集重新归一化。

## 运行自己的 benchmark

### 单算子：无需 checkpoint

```bash
python benchmarks/grbeam_kernels.py --device cpu --ops gdn conv attention --output results/cpu.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/grbeam_kernels.py --device cuda --dtype bf16 \
  --ops gdn conv attention --backends torch accelerated \
  --batches 1 8 --beams 32 256 --suffixes 1 2 --prefixes 512 1024 \
  --gdn-config 16 1 1 8 --output results/kernels.json
```

通过 `--ops`、张量维度、batch、beam、后缀和注意力前缀长度组合工作负载，参数见 `--help`。每个加速用例先与 torch 参考结果对照并检查前缀不变，再计时。JSON 保存原始时延样本、误差、形状、版本和 CUDA allocated 显存峰值。失败用例被记录且返回非零退出码，不会作为加速结果。CPU 数字仅作为本机基线。

### 整模型 beam 与内核消融

构造一份共享随机 checkpoint，所有后端使用**同一目录**：

```bash
mkdir -p models
curl -L --fail https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/config.json \
  -o models/config.json
python benchmarks/prepare_model.py --config models/config.json --original-config \
  --output models/qwen35-random
CUDA_VISIBLE_DEVICES=0 python benchmarks/grbeam.py --model models/qwen35-random \
  --backend flash --batches 1 8 16 32 --lengths 512 1024 --beam 256 --depths 2 3 \
  --warmups 3 --repeats 5 --output results/flash.json
```

省略 `--original-config` 可构造微型随机模型。准备过程不下载模型权重。请在单张空闲 GPU 上运行；beam 脚本要求整卡初始显存占用 ≤64 MiB。建议先用小 batch、小 beam；宽 beam 原生基线可能 OOM，或每次调用耗时数分钟。

| `--backend` | 后缀实现 |
|---|---|
| `torch` | 全部参考算子 |
| `gdn` / `conv` / `attn` | 仅开启对应加速算子 |
| `both` / `gdn_flash` / `conv_flash` | 对应两个算子组合 |
| `flash` | Triton GDN、卷积和 FlashAttention |
| `transformers` | 原生 Transformers beam search |
| `vllm` | 原生 vLLM beam search，使用独立环境 |
| `external` | 自定义 `--adapter-factory module:function`，返回 `(adapter, search)` |

用 `--gdn-config 16 1 1 8` 指定分组内核配置，`--cache-mode cold|warm` 区分跨调用缓存复用，`--order-seed` 可复现地打乱形状顺序。vLLM 0.19+ 可用 `--vllm-gdn-backend triton` 指定官方 Triton prefill 后端。请用不同输出文件启动多个独立进程，评估轮次间变化。beam 脚本检查候选数、唯一性并记录重复稳定性，不据此断言数值等价或召回质量。

## 许可证

Kadllm 原创代码采用 MIT；上游归属及适用条款见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [licenses](licenses)。Gated-delta 内核衍生自 Flash Linear Attention；Qwen3.5 适配器的层计算顺序参考 Apache-2.0 许可的 Transformers。FlashAttention 是可选外部依赖。
