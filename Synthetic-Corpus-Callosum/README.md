# Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato’s Key and the Rank of the World Conjecture

[Paper PDF](paper.pdf) · [arXiv](https://arxiv.org/abs/2612.47086) · [Download Qwenlet rank 64 (1.64 MiB)](https://media.githubusercontent.com/media/Greek-Guardian/Kadllm/main/Synthetic-Corpus-Callosum/checkpoints/qwenlet-r64.safetensors) · [All checkpoints](checkpoints/) · [中文说明](README.zh-CN.md)

For new runs start with the [portable trainer and decoder](docs/portable.md) and [data reconstruction](data/README.md). Use `relay.py data`, `train`, and `infer` for Llama, Qwen2.5, Qwen3, Qwen3.5/3.8, Gemma 4 and Muse text decoders. See [large-model profiles and checkpoint binding](docs/special.md). Named historical jobs retain their original alignment and checkpoint formats.

Synthetic Corpus Callosum (SCC) grew out of our work on [Kadllm](../README.md). It is a standalone research project. A frozen donor runs the first part of a transformer, a learned affine map translates its residual stream, and a frozen reader finishes the forward pass. The reader's chosen token feeds the next step. Neither backbone needs a weight update.

## Start with Qwenlet at rank 64

Run blocks 1–4 of **Qwen3-8B-Base**, send 64 numbers per position, then run blocks 5–36 of **Qwen3-4B-Base**. The public checkpoint contains the trained FP32 factors and bias. With column vectors, the reader receives **U(Vx) + b**, where V is 64 × 4096, U is 2560 × 64 and b has length 2560. That is 428,544 trainable parameters. The 64-dimensional message is 2.5% of the reader width. Both backbones still do computation.

We initialized from the truncated SVD of the full KL bridge and optimized **both factors and the bias** for 10,000 steps with forward KL. Weight decay was 0.01 on the factors and zero on the bias. A rank-64 post-hoc truncation is a different intervention.

| Table 4, 256 distinct groups per task | Full KL | Rank 64 | Retained | Change in percentage points, paired 95% CI |
|---|---:|---:|---:|---:|
| SQuAD exact match | 83.59% | 76.17% | 91.12% | −7.42 [−12.50, −2.34] |
| GSM8K final answer | 85.55% | 57.42% | 67.12% | −28.12 [−33.98, −22.27] |

### Fetch one bridge

Install Git LFS and a CUDA-compatible PyTorch build. Use Python 3.11+ and run commands from this directory after cloning.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch https://github.com/Greek-Guardian/Kadllm.git
cd Kadllm/Synthetic-Corpus-Callosum
git lfs pull --include="Synthetic-Corpus-Callosum/checkpoints/qwenlet-r64.safetensors"
python -m pip install numpy safetensors 'transformers==5.8.1' accelerate
python bridges.py verify qwenlet-r64
```

The [direct download](https://media.githubusercontent.com/media/Greek-Guardian/Kadllm/main/Synthetic-Corpus-Callosum/checkpoints/qwenlet-r64.safetensors) also works if saved as `checkpoints/qwenlet-r64.safetensors`. Verify the **export** SHA-256 against `26a9a690468597446d91a4158ab976b7fff0335e8ecb402ad2c609251de4f1d8`. The **training** checkpoint starts with `7cfb0d2344a4`. These files have different containers.

**Which GSM8K protocol?** The Qwenlet rank-64 row below uses four worked examples and up to 512 new tokens. The [Gemma 31B → Qwen 27B rank study](docs/special.md#rank-evaluation) uses two different examples, the first 256 unique questions and a 256-token cap. Keep each full-rank denominator with its own protocol.

### Reproduce Table 4 on GSM8K

After fetching the bridge, run the following from this directory on a CUDA device.

```bash
python gsm8k.py --output predictions.jsonl
python analysis/check_gsm8k.py predictions.jsonl
```

The script verifies the public GSM8K train and test files, builds four worked
examples from training rows 0, 5, 11 and 19, and evaluates 256 distinct test
questions (eligible offsets 64–319). It checks incremental decoding against
cold replay on eight separate prompts first. Greedy decoding stops at EOS,
the next question, a completed answer line or 512 tokens. The last marked
number before the next question is scored. Missing answers count as errors.

For offline runs add `--models ./models --data ./gsm8k` with the two base
model directories described below and the original [train and test JSONL
files](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data).
Use a new output filename. The final console line reports accuracy as a fraction.
The reference is **147/256**. Hardware, batch layout and library versions can
change greedy decisions. The older 256-token hash-marker audit in
`experiments/rank64` used a different protocol.

### Generate or use the bridge alone

```bash
python qwenlet.py --bridge qwenlet-r64 --check-cache --max-new-tokens 24 \
  $'Question: What is the capital of France?\nAnswer:'
python qwenlet.py --bridge qwenlet-r64 --smoke-test --max-new-tokens 24
```

The demo loads BF16 weights and runs the retained layers in FP32. On an RTX 4090, rank 64 passed the eight-prompt cache check in FP32. BF16 changed one greedy decision on prompt 3 at step 8. See the [training implementation](experiments/rank64/train/train.py).

The first run downloads both full base models from pinned Hugging Face revisions. Allow space for both. For offline use pass `--models /path/to/models` with subdirectories `Qwen3-8B-Base` and `Qwen3-4B-Base`. The donor output head is unused. A load report for its extra `lm_head.weight` is expected. This single-request example checks both vocabularies, passes shared IDs directly, and maintains separate incremental caches. The smoke test compares greedy tokens and their log probabilities to cold recomputation for up to eight steps on eight short prompts (absolute tolerance 0.08 nat). It tests execution, not benchmark performance.

```python
import torch
from bridges import load_bridge

bridge = load_bridge("qwenlet-r64")
x = torch.randn(1, 12, 4096)
message = bridge[0](x)          # [1, 12, 64]
reader_input = bridge[1](message)
torch.testing.assert_close(reader_input, bridge(x))
```

### Reproduce the statistics offline

Only NumPy is needed. These scripts recompute rates and paired percentile intervals from released correctness flags, without fetching models or questions.

```bash
python analysis/rank_curve.py
python analysis/paired.py
```

[Rank results](results/qwenlet.csv) use [one row per item](results/qwenlet-items.csv) with task, group hash, original index, then four fields (parsed, correct, reached limit, output length) for full, r16, r32 and r64 in order. [Response-KL math](results/summary.csv) uses [paired flags](results/math.csv) for native 4B, native 27B and the 4B→27B bridge. Each item was run on one machine for all three arms. Resampling preserves the two machine strata. Rescue is bridge success when only the reader was correct. Private gap is the complementary failure rate. Loss is bridge failure when both endpoints were correct. Both scripts use 10,000 draws and seed 1221.

## Checkpoint guide

```bash
python bridges.py list
git lfs pull --include="Synthetic-Corpus-Callosum/checkpoints/*.safetensors"
python bridges.py verify
python relay.py inspect checkpoints/qwenlet-r64.safetensors
```

[Registry](registry/bridges.json) entries include source and export SHA-256, alignment, dimensions in donor/reader order, and **completed block counts**. A cut of 4→4 means donor [:4], reader [4:]. Dense files contain weight and bias. Factorized files contain U, V and bias. The exports exclude backbone weights, optimizer states, RNG and data. They support inference, not exact training resume.

| Pair | Cuts | Bridge IDs or suffixes | Protocol |
|---|---|---|---|
| Qwen3-8B-Base → Qwen3-4B-Base | 4→4 | qwenlet-kl, qwenlet-grpo512, qwenlet-r{16,32,64,128} | Direct token IDs |
| Llama-3.2-3B → Qwen3.5-4B-Base | 14→8 | llawen-kl, llawen-grpo, llawen-grpo512, llawen-r{32,64,128,256,512,1024} | Causal prefix |
| Same pair, historical cut | 18→18 | llawen18-kl-46400, llawen18-grpo512 | Causal prefix |
| Llama-3.2-3B → SmolLM3-3B-Base | 18→20 | llama-smol-grpo512 | Causal prefix |
| Qwen3-4B-Base ↔ MiMo-7B-Base | 27→19, 26→19 | qwimo-grpo512, miqwen-grpo512 | Verified ordinary tokens only |
| Qwen3.5-4B-Base → Qwen3.8-27B | 16→32 | 4b-27b-kl-10000, 4b-27b-kl-prefix-11000, **4b-27b-kl-answer-11000** | Direct IDs including chat controls |
| Qwen3.8-27B → Qwen3.5-4B-Base | 32→16 | 27b-4b-kl-10000 | Direct IDs |
| Gemma-4-31B Dense ↔ Qwen3.8-27B | 30→32, 32→30 | gemma31b-27b-kl-10000, 27b-gemma31b-kl-10000 | Causal token pieces |

Use **4b-27b-kl-answer-11000** for Table 1 chat results. On all 2,819 math items, it scores 93.78% GSM8K, 94.10% SVAMP and 75.80% MATH-500 without a position patch. The base KL control can terminate immediately under that template. For MiQwen, Table 7 prints zero-based (25,18). The source checkpoint conversion subtracts one from each completed-block count, so use 26→19.

## Code map and scope

- [bridges.py](bridges.py) verifies and loads every published map. [qwenlet.py](qwenlet.py) implements end-to-end Qwenlet text generation. Other architectures require their own adapters.
- [training](training/) contains alignment, fitting and distillation. [profiles](profiles/) holds historical recipe overrides. [evaluation](evaluation/) contains dataset preparation, decoding and scorers. [relay.py](relay.py) launches legacy jobs in an external work directory.
- [Experiment index](experiments/README.md) covers GRPO, low-rank training, interventions and implementation studies. [Research guide](docs/research.md) describes historical workspaces. Some scripts require previously materialized models, plans, corpora, compiled extensions or engine-specific integrations. The source snapshot is not a turnkey rebuild of every paper table.
- [Tests](tests/) include split-model identity and byte alignment. Run `python -m unittest discover -s tests`. Install [research dependencies](requirements.txt) for historical jobs. Never load untrusted pickle checkpoints.
- Code follows the repository [license](../LICENSE). Obtain backbones and datasets separately under their respective terms. Llama-based experiments were **Built with Llama**. See [Llama 3.2 license](docs/LLAMA-3.2-LICENSE) and [notice](NOTICE).

## Appendix · What must match in a replication

1. **Inputs.** Freeze the same item IDs, demonstrations, prompt text, special tokens, BOS/EOS and chat mode within each comparison. The 4B→27B math suite uses non-thinking chat, greedy decoding and 2,048 tokens. Base tables use raw text. Table 4 uses three short extraction demonstrations and 64 tokens for SQuAD, and worked examples with an Answer: line and 512 tokens for GSM8K. Its full-rank denominator differs from Table 7.
2. **Alignment.** Never round-trip shared control IDs through ordinary text. For a causal-prefix bridge, retokenize only the visible prefix, crop invalid donor cache positions and replay the changed suffix. Causal-pieces bridges consume reader pieces incrementally according to the training rule. Do not interchange the two.
3. **Scoring.** Inspect a disjoint pilot for missing markers, early EOS, truncation and continuation into a later question. Freeze the parser before comparison and apply it symmetrically. Record parse and length-limit rates. A three-hash answer can disappear under a four-hash-only parser. Keep any post-hoc rescoring separate.
4. **Interpretation.** Matched comparisons support conclusions within the tested protocol. They do not establish invariance to formatting or numerical execution. Report dtype, backend, batch shape and cache checks. The compact demo uses one prompt at a time. Historical batched results can differ. The rank sweep measures trained operating points under a fixed budget, not a universal lower bound on representation dimension.
