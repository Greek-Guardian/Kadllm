# Larger text decoders

Use the same `relay.py train` and `relay.py infer` commands for all supported
pairs. A cut counts completed decoder blocks. A multimodal checkpoint is a
container here: only text inputs and the language backbone are supported.

| Decoder family | What has to survive a cut |
| --- | --- |
| Qwen2.5, Qwen3, Llama | Full attention with the original RoPE and final norm |
| Qwen3.5 and the tested Qwen3.8 | Original sequence of linear and full attention blocks, recurrent state and KV slots |
| Gemma 4 31B Dense | Sliding/global attention schedule, layer-specific RoPE, final logit soft cap |
| Muse-Glimmer 30B | Per-layer configuration and native output scaling |

Muse requires the complete multimodal snapshot. Historical binding checks model shards, configuration and index files against `data/backbones.json`. Repacked snapshots will fail verification.

The loader uses the local Transformers implementation and safetensors.
Install a Transformers build with native support for the checkpoint. The
large-model tests used Transformers 5.27.1 and PyTorch 2.11.0. The base
requirements pin an older build for the original examples. In a separate
environment install the base dependencies and then select the newer
Transformers version for Muse. No remote model code is executed. Models with
cross-layer KV sharing or extra layer input embeddings are rejected here:
a simple residual cut could leave an unaccounted information path.

## Verified tokenizer profiles

Pass local model directories. The paper profiles are selected by the SHA-256
of both tokenizer files. A renamed directory has no effect.

| Pair | Cuts in the listed direction | Token contract |
| --- | --- | --- |
| Qwen3.5 4B Base → Qwen3.8 27B | 16 → 32 | Same prompt IDs and unchanged feedback IDs in the common vocabulary |
| Gemma 4 31B → Qwen3.8 27B | 30 → 32 | One lossless donor piece sequence per reader token |
| Muse-Glimmer 30B → Gemma 4 31B | 28 → 30 | The same causal piece rule with both stream starts |

Reverse the cuts for the reverse direction. Shared Qwen tokenizers differ in
their added tokens. The trainer checks prompt agreement for text, and rejects
IDs outside the shared set. The reader controls stopping. For paper piece
profiles, a Gemma or Muse reader text prompt starts with its own BOS. A donor
with BOS receives it once, before the first piece. Reader document EOS maps
to donor document EOS. Other special spellings use the historical byte rule.
The final position of each piece is the aligned donor state. Subsequent
pieces extend the donor cache without adding another stream start. With
pretokenized input, supply the original reader IDs including any BOS.

Use the [data builder](../data/README.md) to obtain exact inputs. The
portable trainer can read the cross-tokenizer `.train` and `.val` records:
it recomputes and checks donor IDs, end indices and supervised positions
before use. Training excludes special reader positions in piece profiles
and excludes IDs at or above 248044 in ordinary shared Qwen windows.
The shared chat continuation instead supervises the full trajectory or
the prefix through its boundary. The data profile alone does not set the
historical learning-rate schedule, global batch or initialization.

## Reusing a trained bridge

Binding produces an inference artifact with the exact snapshots, precision,
cuts, tokenizer profile and EOS policy. It does not migrate optimizer state.
The original snapshots remain the caller's responsibility. First binding
and subsequent verification hash the actual backbones, so budget host RAM
and time for both models. Only the active segments move to the accelerators.

From the project root, with the official local snapshots in GEMMA31 and
QWEN27, the registered **full-rank** example is:

```sh
python relay.py bind --source checkpoints/gemma31b-27b-kl-10000.safetensors \
  --sha256 6a9d0dc686f4d02f3406905e0717ab1a5b80d88ddac6079b1ea0580d41b5a718 \
  --donor "$GEMMA31" --reader "$QWEN27" --output gemma-full.safetensors
python relay.py infer --bridge gemma-full.safetensors \
  --donor "$GEMMA31" --reader "$QWEN27" --donor-device cuda:0 --device cuda:1 \
  --smoke-test
```

For a **trusted local** historical training file, supply the SHA from an
independent training record. Never use an unknown pickle. The Gemma r64
re-embedding used for the smoke test is distinct from the full-rank download
and from the Qwenlet r64 checkpoint. This example assumes you have that file:

```sh
python relay.py bind --source "$GEMMA_R64" \
  --sha256 34bb4c869eabb9f9750c0b73daaa57848508207518392e5a40ed03c4aaee67fa \
  --donor "$GEMMA31" --reader "$QWEN27" --output gemma-r64.safetensors
python relay.py infer --bridge gemma-r64.safetensors \
  --donor "$GEMMA31" --reader "$QWEN27" --donor-device cuda:0 --device cuda:1 \
  --input prompts.jsonl --max-new-tokens 256 > answers.jsonl
```

The legacy UV path keeps the original order of the two products followed
by a separate FP32 bias addition. Use reader-rendered prompts. Generic
exact match compares the entire stripped completion, so score GSM8K with
its benchmark extractor on the saved text. For a fresh low-rank run use
`--parent gemma-full.safetensors --ranks 64,256` with matching precision
and the original cuts. Use BF16 for a smaller footprint by setting
`--dtype bfloat16` consistently in binding, training and decoding.

## Timing and numerical checks

For a controlled single-GPU comparison use two consecutive equal-shape
batches with the same supervised indices and both backbones fitting in memory.

```sh
PYTHONPATH=. python tests/benchmark_gpu.py \
  --donor "$DONOR" --reader "$READER" --donor-cut 18 --reader-cut 12 \
  --data windows.jsonl --batch 4 --ranks full,64,256 --repeats 7
```

The benchmark uses seeded initial weights. It checks every loss and gradient
against independent execution, synchronizes the device and reports medians
excluding model loading, alignment, autotuning and the optimizer. A graph or
larger projection tile must pass the numerical gate on the measured batch.
Use the cold replay gate independently for generation. Neither a short replay
nor a timing comparison establishes task accuracy or equivalence on every input.

### Interpreting a speed test

For example, on one 512-position reader window (526 donor positions) with
the 31B Gemma donor and 27B Qwen reader, the median time for two independent
forward/backward passes was 1.562 s. Sharing the frozen computation across
full rank and rank 64 with graph replay took 1.180 s on the same hardware
(1.32×). Both losses and all five parameter gradients matched bitwise.
Projection tiles of 64 and 128 failed the strict comparison on this input.
The tuner used 32. Repeat calibration for each stack and input shape.
This timing excludes optimizer steps and checkpoint I/O.

## Rank evaluation

The Gemma 31B → Qwen 27B mid-layer sweep uses a shorter prompt than
the Qwenlet rank-64 example. After binding a bridge as above, run

```sh
python rank_eval.py --bridge gemma-full.safetensors \
  --donor "$GEMMA31" --reader "$QWEN27" --donor-device cuda:0 --device cuda:1 \
  --task gsm8k --output gemma-full.jsonl
```

Add `--limit 16` for a short check or `--data ./gsm8k` to read the
checksum-verified original test.jsonl offline. The public full-rank bridge
is available via Git LFS. Rank 64 and 256 require the corresponding trained
local artifacts. For the factorized bridges this evaluator uses two FP32
linear calls with bias in the second call, matching the rank study.
The portable runner places each side on one device. The original run
split each side across two devices. Always compare actual outputs when
changing kernels or hardware.

| Task | Distinct items in source order | Examples | Max new tokens | Score |
| --- | ---: | ---: | ---: | --- |
| GSM8K | 256 questions | 2 | 256 | Numeric answer on a marked line |
| SQuAD | 256 passages | 3 | 64 | First-line normalized exact match |
| MATH-500 | 256 problems | 2 | 384 | Math-Verify equivalence |

Use plain text, no chat wrapping, no added reader BOS, and greedy decoding.
Each request has fresh donor and reader caches. The runner requires
greedy agreement and absolute log-probability error below 0.08 nat on
eight prompts for up to eight steps. The historical Gemma check used
two reading and two arithmetic prompts for four steps. EOS stops immediately.
Every eight tokens check for a completed Answer line or the next task
delimiter, or a newline for reading. GSM8K scoring takes the last Answer
line before the next question, falling back to a four-hash line. A trailing
unit or percent sign is allowed. Reject arithmetic expressions and unmarked
numbers. Unparsed answers count as errors.

For SQuAD or MATH-500, pass the corresponding task name and supply an
ordered JSONL file with `question` and `gold`. SQuAD additionally needs
`context` and a list of acceptable answers in `gold`. MATH-500 needs a
reference expression and math-verify installed. Keep symbolic and strict
string scores separate.

The archived GSM8K accuracy is 229/256 for full rank, 90/256 for rank 64
and 201/256 for rank 256. The ordered prompt list encoded with
`json.dumps(prompts, ensure_ascii=False).encode()` has SHA-256
`e8bc2534a16174e3d33047656e1463c888a92e4595d16e5974059595d6d10c57`.
