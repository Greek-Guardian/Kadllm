# D1876 评分独立复核

执行 `python3 recheck.py score_sealed`，须安装 tokenizers。将 stdout 与 audit.json 比较。代码在 Mac 端独立重建输入清单，从生成 token 重算，不调用原评分函数或模型，不证明模型确实执行了指定路径。未把输入原文、权重、生成原文写入 Git。

原生公开参照为 [OpenAI GSM8K test](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl)、[train](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl) 和 [SQuAD dev v1.1](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json)。SHA 记录按原文件字节，inputs.gz、tokenizer.gz 按解压后字节，其余按磁盘字节。输入原件为只取两任务的 JSON，整份八任务原文件 SHA 单独实查后写入脚本。outputs.tgz 解压得到 q29/run.py 和 fiber/quv64。两个 Base 模型的 tokenizer.json 同 SHA。

- GSM8K 全部 1319 题和金标与官方一致，四示范在官方训练集且无题干落入官方测试集。SQuAD 已有 512 题的上下文、问题和全部答案与官方开发集一致。所有提示都等于各自唯一固定示范头加题文与空 Solution 尾，SQuAD 还含对应段落。此项不排除模型预训练或桥蒸馏数据污染。
- 按首次出现的段落或题干去重再限 1152 token，两任务各从保留序列取零基 [64,320)，没有按表现筛题。重算抽样签名通过。前 4 个独立锚及 [4,20) 校准集无组交叉。固定序列子集不能代替完整 benchmark。
- 每题核实输入 ID、结果文件 SHA、分支名字和签名，按原始 token 重解码并检查逐步增量长度、首次边界、EOS、上限和评分。独立整行数字答案敏感性复算同分。两臂原始 token 完全一致的比例 GSM8K 0%，SQuAD 4.30%。只能确认记录，不证明无跨行计算。
- GSM8K 全秩和 r64 准确率 86.33% 和 58.59%，SQuAD 81.25% 和 66.41%。GSM8K 低秩自然 EOS 为 0%，规则边界 97.27%，触长 2.73%，全秩自然 EOS 47.27%。每 8 步检查一次边界，可能在 EOS 前结束。该指标是答案正确率，不能解释成自然结束能力。
- 盲测只发 prompts-blind.jsonl，包含 task、index、group、ids、prompt，无 gold、生成或得分。其余数据和 audit.json 不交给盲测实现者，待锁定预测后再评分。
