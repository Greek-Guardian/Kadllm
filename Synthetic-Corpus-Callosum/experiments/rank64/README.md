# D1876 / D1875 独立核验交接

## 独立实现者先读

第一轮只给实现者 blind 目录。不要打开历史输出、参考实现或评分文件。先锁定脚本、依赖、输入哈希与预测，再解封评分。无权重或题面入库。

供体 Qwen/Qwen3-8B-Base revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4，受体 Qwen/Qwen3-4B-Base revision 906bfd4b4dc7f14ee4320094d8b41684abff8539。分片及 tokenizer 按 q/models.sha 核对，历史 assets.sha 还列了两个临时 range 下载块，完整分片均验过。训练父纯 KL SHA 2a034348c1795d47c76741555cac6576665e7177a032efa674438fc3295ca8b0，step 5824。截断 SVD 平分奇异值热启动，两侧冻结，训练 U,V,bias 10000 步，AdamW 衰减 .01/.01/0，512 窗口末 16 位 KL，global batch 256。终点 7cfb0d2344a4a50359c742229e052fce8ed5fac119c9b85283db17f338c660d4。q.safetensors 仅三个 FP32 张量，SHA e7e611cda45b558e78f757c6cb1c7c5169468a0db3d4fad699c3cd3cde56f076。QR 小矩阵双精度 SVD 的非零奇异值范围 1.2409–2.5181。

每条 JSONL 仅 id、prompt（共享 ID 数组）、limit。不加 BOS、模板或示范。供体 embedding 和零基块 0–3 后的残差，不做末归一化。逐位置执行 h=x Vᵀ，z=h Uᵀ+bias，V[64,4096]、U[2560,64]、bias[2560]，无非线性。z 是受体零基块 4 的输入。执行 4–35、原末归一化、原 LM head。保留 tied 权重作读出，不调用受体 embedding。两端独立 KV，位置自 0 起，每步 greedy，真实输出 ID 原样反馈供体，不作字符串重切。每题清空。训练 BF16，审计推理权重按 BF16 读取后升 FP32，SDPA，TF32 关。原环境 torch 2.7.1+cu126 / transformers 5.8.1。Mac 后端不保证逐位相同。

GSM8K 256、SQuAD 160 个新词元上限。EOS 151643 立即停，另每 8 步对跳过 special 的解码检测正则 `####[ \t]*[^\n]+\n|\nQuestion:`。保留本步输出。正式题要求每题一行 JSON 含 id 和 tokens。用 anchors.jsonl 的 8 题先比对前八步冷算和缓存，首选一致、所选词 logp 绝对差至多 0.08。test.jsonl SHA 7f4e8013bb93ca31b4a7cbbeca70178bb1d40dfc2f7daf1b53013f3a1b44da55。评分按下一题前首个四井答案，GSM 数字、SQuAD 归一化 EM。格式失败计错。

## 参考实现与复算

Python 3.11，安装 torch、transformers、safetensors、tokenizers、numpy、huggingface_hub、accelerate。指定独立的足够空间磁盘作为 MODELS。fetch 需要约 13 GB，Mac 建议 CPU 优先。下列命令在此目录运行，PRIVATE 指向本地私有材料根。Mac 全流程未经实机复验。加载器仅需供体首片，已在审计机核对 45 个张量与完整加载一致。正式独立验证建议另写前向。

```sh
python3 q/fetch.py "$MODELS"
for part in anchors test; do
 python3 q/mac.py --device cpu --donor "$MODELS/Qwen3-8B-Base" --reader "$MODELS/Qwen3-4B-Base" --bridge "$PRIVATE/blind/q.safetensors" --requests "$PRIVATE/blind/$part.jsonl" --out "$part.out" || exit 1
done
shasum -a 256 test.out
python3 q/score.py "$PRIVATE/score_sealed" test.out
```

原版双臂执行文件 original/run.py SHA 5e3e339f8dfbb43860737b965c2d041f95004954b8fb1218ef4a8a936b0bb38c，依赖同级工作目录，common.py、key.py 和 code 位于 llawen 下，需原集群辅助资产。q/replay.py 为另写的单臂，使用完整底座路径，仅保留所需层。q/compare.py 接受含 *.out 的目录及原 fiber/quv64 目录。单臂执行 512/512 整序列与原低秩臂一致，GSM 150/256、SQuAD 170/256。每次执行均经过 4+32 块。八锚首八步最大差 0.000008941 nat。将 64 特征清零或反序，每种干预 8/8 首选改变。该对照不衡量消融准确率。详见 q/replay_report.json。scores 与 leak 说明边界。Llawen 独立见 llawen/README.md。勿把非零分数解读为无损或最小秩。
