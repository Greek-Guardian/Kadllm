# 论文实验源码索引 · 12 月 18 日

这里按原实验目录保留核心实现，供审阅方法、输入约束和统计口径。目录中的脚本来自不同运行阶段，不能按文件名顺序批量执行。部分脚本在导入时就会读写文件或加载模型。请在独立实验工作目录使用副本。原有 KL 训练入口仍见 [上级说明](../README.md)。

| 问题 | 源码入口 | 核对重点 |
|---|---|---|
| 隐状态拟合与生成 | paper_append/lq 下的 fit.py、ce.py、relay.py、eval.py | Llama → Qwen 14→8 在此处用零基索引 13、7。核对拟合监督和输出分布监督的区别 |
| GRPO 和数学奖励 | grpo_h200/train.py、grounded_reward.py、continuation/process_reward.py、continuation/train.py | 历史训练版本。检查 reward_version、答案截断和组内惩罚 |
| 受体推理 | inference_trial/hopper/engine 下的 actor.py、client.py、train.py 和 grpo_speed | 完整 vLLM 接入代码片段。不能据此推断早期所有指标均由此引擎产出 |
| 六条单边及修复 | cycle_h200 下的 settings.py、models.py、kl.py、grpo.py 和 paper_wave2/repair1218 | L、Q、S 分别指 Llama、Qwen3.5、SmolLM3。修复版本须另核 checkpoint 来源 |
| 闭环与共享空间 | paper_wave2/compose.py、shared.py、shared_export.py、shared0856 | compose 读取六条独立桥及 SHA 清单，逐段累积 W₂W₁ 和 W₂b₁+b₂，用双精度逐段前向核对 24 条路径。共享训练另行留出一条边 |
| 低秩和位置监督 | paper_wave2/bias.py、singular64、positions | 区分固定截断与重学偏置。位置消融见 select_pos.py，分块 KL 见 objective.py |
| 读值、更新、关系与继承 | paper_wave2 下的 b5br2semifresh1259、update1218、relation1218、inherit1218 | 对照题族生成、答案概率和配对统计。继承评测按段落重采样。新实验代码本身不能证明结果已完成 |

## 运行边界

训练与评测依赖外部模型、切层导出、冻结输入、对齐计划及原始目录布局。基础模块见 ../training 和 ../evaluation/base。实验机专用 gated、phase1024 训练快照、各运行目录专用 relay/client 适配及部署配置未完整导出。请保留源码中的哈希断言，勿用同名文件替代旧版依赖。关系实验通过 RELAY_Q84_READER 指定受体目录，默认 models/Qwen3-4B-Base。bias.py 从 template19/train.jsonl 读训练数据，breakdown.py 从工作目录读取 relayrows1842.gz 和 relaytags1842。

在 Synthetic-Corpus-Callosum 目录可离线核对接口及分块 KL 梯度，后一项需要 PyTorch。

```sh
python3 -m unittest discover -s tests
python3 experiments/paper_wave2/positions/test_positions.py
```
