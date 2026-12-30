# D1876 Qwenlet r64 桥训练集泄漏核验

执行于 独立评测机，使用与 D1876 旧 A800 正式逐题文件核对的题号。扫描用 inputs.json（SHA256 4b2a2765a61908bd51a71180e3bcf8839e59c90ddf947e26421cb17d1f2d670a），每任务按 group 首现去重、无 BOS 长度≤1152、取 [64,320)。本机备份不含测试题文本。两任务题号的 JSON 哈希见 summary.py，来自独立读取 A800 formal 日志中 512 条结果的 task/i。

## 证据

- H800 父桥目录 heavy-relay-linear-10000/best.pt 的 SHA256 与远端重训机上 best.pt 完全相同，见 out.json。父文件仅含 bridge、step、mean，无内嵌配置。step 5824，mean .05253355867850284 与 H800 heavy-relay-linear-10000.log 中相应 step 精确一致。父启动代码的 linear 分支用六源训练池每源前 256 窗做 Procrustes。其后按六源配额采批。原目录 sec5uvq/files.sha 的 19 个条目在 H800 验证通过，独立评测机 再验相同材料包括原教师缓存。独立评测机 manifest SHA256 77a1be1c9b858c737f0a23148e848fa93ef9bfd7c8dc0ecb2f39a2eaac184652 全条目通过。父桥非 GRPO。重训 train.py 的 R.Corpus 读六个 npy，R.raw('val') 供验证，教师缓存按同源同行索引。代码和数据一致性可核，未从零重制全部教师缓存，不能把事后核验当成历史进程读文件行为的完整证明。
- scan.py 对六源共 42791 × 512 token 全部逐窗解码并单独扫描 120 条验证。NFKC + casefold + ASCII 英文/数字分词，另对 GSM8K 将数字归为 0。索引 5 词片段后精确延伸，短问句另索引全句。两项各 256 题无完整问句命中，GSM8K 最长 8 词，SQuAD 问句 6 词、篇章 14 词。out.json 为脱敏压缩结果，保留正式集所有命中，篇章仅存 ≥8 词的命中。每行 task、字段、inputs.json 序号、字段词数、最长连续命中词数、来源行、字段偏移、来源偏移。远端未筛选原 JSON SHA256 9ae4d31da9e5b7a70daebc80962a49c366f2f7bff0c726b2bf47a2d928ea3002。
- 事后敏感性分析，任一字段 ≥8 连续词命中即排除。GSM8K 剩 255 题，父桥 86.27%、r64 58.82%。SQuAD 剩 247 题，父桥 80.97%、r64 65.59%。不覆盖原始结果。无证据表明这些词组命中本身属于泄漏。
- 不能排除跨窗口分割、改写、语义等价、缓存历史污染、底座预训练污染或反复观察公开评测题后的研究选择偏差。结论仅限可见桥训练及验证数据的逐窗文字重合。

## 复算

本目录用 python3 summary.py out.json 和 python3 sensitivity.py out.json pairs.csv。若有私有资产，运行于重训工作目录，依赖 numpy 与 tokenizers。scan.py 第一个参数为原 inputs.json，第二个为新结果 JSON 路径。重算后用 sensitivity.py 新结果路径 pairs.csv 原inputs.json 三个参数核对全体分组哈希。skip.json 为 A800 直接提取的排除分组哈希，供无题库时核验。
