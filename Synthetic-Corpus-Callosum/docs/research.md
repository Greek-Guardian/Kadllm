# Synthetic Corpus Callosum (SCC)

冻结两个语言模型，用接力层把 A 的中间残差流映射到 B 的后半段。这里保存训练、对齐、评测和归档分析代码。模型、数据和运行输出由外部工作目录提供。

## 安装与离线验证

项目使用 Python 3.11+。GPU 环境需匹配当地驱动的 PyTorch，历史训练使用 PyTorch 2.7.1/cu126，4090 评测使用 2.6.0/cu124。两者的 Transformers 为 5.8.1。安装 requirements.txt 后可运行以下命令：

```sh
python relay.py --help
python -m unittest discover -s tests
python relay.py inspect /path/to/bridge.pt --sha256 EXPECTED_SHA256
python relay.py compare /path/to/unpacked-evidence
```

最后一项仅需 Python 标准库，读取归档中的固定输入、三路结果、事实判定，生成八项同题 CSV、逐篇重复率、长文条件、完整案例 HTML 和 summary.json。本仓库不分发逐题证据包。

## 使用已有桥评测

为每个 checkpoint 创建单独的工作目录。把权重命名为方向键加 .pt，例如 llama-qwen.pt。将冻结底座目录放在 cross-family-assets/ 下，解开证据包里的 reference.tgz 取得 inputs.json，把 long-inputs.json.gz 放在同一工作目录。下面的最后两个数字是分片编号和总数；单 GPU 用 0 1，八卡时每张卡分别用 0…7 和 8。

```sh
python relay.py --workdir "$RUN" benchmark-base llama-qwen relay 0 1
python relay.py --workdir "$RUN" benchmark-base llama-qwen native 0 1
python relay.py --workdir "$RUN" diagnose-base llama-qwen
python relay.py --workdir "$RUN" long-base llama-qwen relay 0 1
```

Base 路径支持 llama-qwen、smol-llama、llama-smol。聊天模型使用 benchmark-instruct instruct，保留 system/user 和各自模板。Mamba/Pythia 使用 benchmark-mamba、long-mamba 和 diagnose-mamba，两个方向分别为 mamba-pythia、pythia-mamba；long-mamba 参数是方向和模式。Qwen3 同家族实验使用 qwen3-choices 和 qwen3-answers 的独立协议。NLI judge 从工作目录 results.tgz 读取写作记录，参数是本地多语 NLI 模型目录。单独隔离不同评测的工作目录以防同名分片混用。

## 训练和数据

training/ 保留经过实测的模型前后段、全词表 KL、初始化、候选切点搜索、数据构建和流式单遍训练。按模型目录使用训练脚本的相对路径，见各入口头部。外部输入包括 cross-family-assets、既有训练/验证切分 long-relay-data.jsonl、relay-expanded-data 和冻结的留出案例。单遍数据构建后发布按源去重的窗口和稳定的样本清单。模型准备、数据生产与训练分开启动。

```sh
python relay.py --workdir "$RUN" prepare-windows Qwen3.5-4B-Base
# 在有实际训练授权的 GPU 环境、完成窗口发布后执行
cd "$RUN"
torchrun --standalone --nproc-per-node=8 "$CODE/training/relay_single_pass_train.py" llama-qwen
```

CODE 为本子项目绝对路径。training/ 为第一阶段 10,000 步协议。profiles/continuation/ 包含续训阶段实际有差异的训练代码和配置；使用当前优化版时先复制 training/ 到独立代码目录，再以该 profile 的同名文件覆盖。其工作目录上一级需有第一阶段 single-pass-v1/ 以及 final-10000.pt。恢复时须核对优化器、调度器、语料游标和每卡 RNG。Mamba 准备入口为 mamba_grid_data.py、mamba_prepare_native.py，随后 mamba_train.py 独立搜索两个方向。Qwen Instruct 使用 train_instr.py；需要对应模型目录和真实消息格式数据。一次命令只启动用户选定的操作。

## 新实验的因果对齐与历史接口

新入口按[分词契约](inference.md)自动选择共享 ID 或逐读者词元因果切分，推理读取训练时绑定的模式。历史前缀重切实验保留 `Alignment.plan`。以下是旧 `common_endpoints.py` 中逐词元切分的显式接口。

```python
alignment = Alignment(donor_tokenizer, reader_tokenizer)
plan = alignment.piece_plan(reader_ids)
# 供体按 plan.ids 连续做因果前向，在序列轴用 plan.at_b 取每片末状态。
# 增量时保留供体 KV，依次追加返回的全部 ID，只读取最后一个状态。
new_ids = alignment.piece_ids(next_reader_id)
```

每个 B 词元按原始字节单独切分，禁止跨 B 边界合并；A 的上下文不重置。
EOS 映射到 A 的 EOS。无法无损表示的字节和未知特殊词元报错。
这条路径改变供体的计算轨迹。若将来启用，预填、解码、训练回放需保持一致，
并隔离旧对齐缓存。逐片计划的 pairs 为空；若要固定原监督口径，另从
`alignment.plan(reader_ids).pairs[-16:]` 取第二列作为 B 位置，
再用逐片计划的 at_b 查找 A 状态。不要复用原计划的 A 节点编号。

## 论文实验

[核心源码、版本边界及离线检查](../experiments/README.md)

## 公开版复现范围

- 从 SCC 根目录执行 `python analysis/rank_curve.py` 和 `python analysis/paired.py`，可用 NumPy 从匿名逐题记录复算两份汇总。无需 GPU 或 Git LFS 权重。
- 训练主入口的 Procrustes 校准按实际词元即时对齐。进入训练后，预计算模式必须先选择当前步的计划。新语料流按固定 4096 窗分块，末块等待来源 READY，跨来源按起点和来源名决定重复窗口归属。复用旧流无法追溯改变已发布的顺序。复现实验请新建工作目录，并保留语料流、校准集和对应计划。
- 通过 relay.py 运行 base、instruct、mamba 的 eval.py 时，每个分片会锁定 checkpoint、inputs.json、主脚本、评分器、参数和 Python/PyTorch 版本。缺少清单的非空输出或指纹不一致会拒绝续写。更换底座、分词器、硬件或其他依赖时仍需独立目录。这项保护不覆盖历史长文和外部实验脚本。
- profiles 和 experiments 为历史实现存档，需自行准备相应的外部资产和环境。公开权重只含推理参数。
