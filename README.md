# Kadllm

**Two papers, one repository.** [Kadllm](src/kadllm/) is the main project for generative ad retrieval at Kuaishou. Our second paper asks how much information two frozen language models need to exchange.

**[Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato’s Key and the Rank of the World Conjecture](Synthetic-Corpus-Callosum/paper.pdf)**

[Paper PDF](Synthetic-Corpus-Callosum/paper.pdf) · [Code and checkpoints in `Synthetic-Corpus-Callosum/`](Synthetic-Corpus-Callosum/README.md) · [arXiv](https://arxiv.org/abs/2612.47086)

English | [简体中文](README.zh-CN.md)

**Kadllm** releases two components of **KAD**, our industrial generative retrieval system. [WideTuning](#widetuning) expands gated feed-forward networks (FFNs). [GRBeam](#grbeam-shared-prefix-inference) provides shared-prefix decoding kernels for hybrid-attention language models. The examples below run independently of our training data and serving stack.

KAD represents each ad creative with a multi-level semantic ID (SID). Given a user's interaction history, the model generates candidate SIDs one level at a time. A trie restricts each extension to valid prefixes.

1. **Multi-task continued pretraining.** Item SID grounding teaches both description → SID and SID → description. Collaborative relations and commerce knowledge provide additional supervision. WideTuning freezes the original model and trains 64 added FFN channels in each of 17 layers alongside new vocabulary rows. The public FFN utility handles channel expansion. Vocabulary expansion is separate.
2. **Retrieval SFT.** We fine-tune all parameters to predict the next item's SID. InterGate uses the current hidden state to weight four soft tokens encoding a long user profile, so different candidate prefixes can emphasize different interests.
3. **Nearline retrieval.** GRBeam prefills the interaction context once per request and replays short SID suffixes from that shared state. The online service looks up cached candidates.

![WideTuning: frozen original branch and trainable added channels](assets/widetuning.png)

## Paper results

These experiments evaluate different stages of KAD. The public examples illustrate the components. Reproducing the end-to-end results requires the corresponding datasets, checkpoints and serving system.

### Title-to-SID prediction and general capabilities

With trie-constrained beam width 128, L1 Hit@128 counts titles with a matching first SID token among the candidates. L1–2 requires both tokens to match in order within one candidate. Backbone counts in millions exclude embeddings, output head and vision encoder.

| Method | Added (M) | Trainable (M) | L1 Hit@128 | L1–2 Hit@128 |
|---|---:|---:|---:|---:|
| LoRA (r=32) | 12.78 | 12.78 | 0.349 | 0.075 |
| LoRA (r=64) | 25.56 | 25.56 | 0.380 | 0.101 |
| Full fine-tuning | 0 | 498.11 | 0.435 | 0.117 |
| **WideTuning** | 3.34 | 3.34 | **0.506** | **0.174** |

On Qwen3.5-0.8B, the LoRA reference targets three FFN projections in all 24 layers and four attention projections in the six full-attention layers. WideTuning uses 73.8% fewer trainable backbone parameters than rank-32 LoRA.

| Model / adaptation | MMLU | C-Eval valid | HellaSwag | WinoGrande | ARC-Challenge |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B (base model) | 0.482 | 0.494 | 0.389 | 0.576 | 0.333 |
| LoRA (r=32) | 0.439 | 0.408 | 0.371 | 0.569 | 0.295 |
| WideTuning | 0.484 | 0.451 | 0.393 | 0.576 | 0.340 |

Four WideTuning scores are within 0.7 percentage points of the base model. C-Eval drops by 4.3 points. Matched training budgets and variance estimates are unavailable.

### Personalized retrieval

A hit requires a candidate among the top 128 to match the next item's SID through the indicated depth. All rows use retrieval SFT. The first skips continued pretraining.

| Continued pretraining | L1 | L1–2 | Full SID |
|---|---:|---:|---:|
| None | 0.392 | 0.188 | 0.110 |
| Item SID grounding | 0.440 | 0.255 | 0.197 |
| Full mixture | **0.557** | **0.363** | **0.304** |

The 19.4-point full-SID gain measures the entire recipe. A separate profile-fusion study compares full-SID Hit@128 and single-GPU throughput under the same retrieval workload.

| Profile input | Mean tokens | Hit@128 | Requests/s |
|---|---:|---:|---:|
| None | 0 | 0.288 | **85.13** |
| Text | 409.1 | 0.301 | 52.43 |
| Suffix | 4 | 0.315 | 73.52 |
| Prefix | 4 | 0.320 | 74.88 |
| Residual Fusion | 4 | 0.327 | 82.95 |
| **InterGate** | 4 | **0.335** | 79.92 |

### GRBeam under conditional SID scoring

Each single-GPU batch contains 32 synthetic 500-token prompts with 256 beams per request. Scores are normalized over 4,096 classes per level before filtering to 1,024 legal children per parent. Device memory is sampled every 10 ms. Across five Qwen3.5 sizes, two-level GRBeam uses 30–44% less peak device memory than OneLA with at most a 1.2% throughput loss.

| Model | SID levels | GRBeam req/s | OneLA req/s | GRBeam GiB | OneLA GiB |
|---|---:|---:|---:|---:|---:|
| 27B | 2 | 12.33 | 12.47 | 64.1 | 94.7 |
| 0.8B | 3 | 134.8 | 144.3 | 5.73 | 9.11 |

A separate cumulative ablation uses the 0.8B model, three SID levels, 32 requests, 256 beams and mixed prompt lengths of 400–600 tokens. The first change switches the beam driver and enables prefix sharing together. Each row builds on the previous one.

| Cumulative configuration | Batch ms | Requests/s | Peak GiB |
|---|---:|---:|---:|
| vLLM native beam | 130,982.0 | 0.24 | 59.04 |
| + Prefix sharing | 366.2 | 87.39 | 42.30 |
| + Stateless decoding | 392.2 | 81.59 | 6.30 |
| + SID-only head | 381.9 | 83.80 | 5.57 |
| + Beam-axis query tiling | 334.7 | 95.61 | 5.57 |

### Online A/B test

A multi-week experiment on 10% of Kuaishou e-commerce advertising traffic measured the complete system. Relative to control, **revenue rose 2.23%** and **order-payment rate rose 2.68%**. KAD now serves all traffic in these scenarios.

| User activity | Relative revenue lift | Relative order-payment rate lift |
|---|---:|---:|
| Low | +3.18% | +4.71% |
| Medium | +1.96% | +2.82% |
| High | +0.83% | +1.57% |

## Additional benchmarks

The public beam runner scores the full vocabulary. Its throughput cannot be compared directly with conditional SID scoring above. The archived experiments below specify their own hardware, scoring and memory accounting.

<details>
<summary>Full-vocabulary decoding, kernel ablations and a separate grouped SID study</summary>

### Full-vocabulary wide-beam decoding

Identical random Qwen3.5-0.8B weights (853M total parameters including the unused vision tower), BF16, batch **32**, prefix **1024**, beam **256**, output **3**; all paths score the full **248,320-token vocabulary**. Output token one comes from prefill, followed by two decode calls.

| GPU | Path | Batch latency, seconds (95% CI) | Requests/s | Sampled device peak, GiB |
|---|---|---:|---:|---:|
| RTX 4090 | vLLM 0.19.0 native beam | 243.20 ± 9.80 | 0.13 | 20.17 |
| RTX 4090 | GRBeam, original launch defaults | 1.889 ± 0.016 | 16.94 | 9.10 |
| RTX 4090 | OneLA branch | 1.575 ± 0.112 | 20.31 | 12.59 |
| H800 | vLLM 0.19.0 native beam | 204.93 ± 7.73 | 0.16 | 65.48 |
| H800 | GRBeam, original launch defaults | 0.887 ± 0.002 | 36.08 | 9.33 |
| H800 | OneLA branch | 0.725 ± 0.002 | 44.13 | 12.82 |

Transformers 5.20.2 native beam search ran out of memory at this shape on both GPUs. Three independent processes per configuration, three warmups and five timed calls per process; confidence intervals use process means. Latency includes prefill, decode, selection, synchronization and CPU output transfer. Requests/s = batch / mean latency; this is not tokens/s or service arrival-rate capacity.

vLLM keeps compilation, CUDA graphs, chunked prefill and prefix caching enabled, with sequence/token budgets 256/8192 and a 0.8 memory-pool fraction. Cross-call cache reset is outside timing. Its 544-token hybrid-cache blocks cannot cache a complete block from a 512-token prompt. The large gap includes native beam-API resubmission and scheduling costs and is **not a general serving-framework ranking**. Sampled device memory includes reserved allocations and vLLM pools, not just live tensors.

In the 4090 factorial ablation at this shape, enabling gated-delta acceleration reduced the geometric latency ratio to **0.248** (95% CI 0.240–0.257), averaged over the other kernel switches. Convolution and attention effects were smaller and shape dependent.

OneLA denotes a branch implementation, not verified as the authors' official release. These original launch settings were not symmetrically tuned: OneLA is faster while GRBeam uses less sampled device memory, so this is not an algorithm-only ranking. At seven output tokens (batch 4, prefix 1024, beam 256), GRBeam / OneLA latency is 767 / 475 ms on 4090 and 442 / 284 ms on H800, illustrating the growing cost of suffix replay.

### Per-kernel benefits: full factorial ablation

The archived kernel study evaluates all 2³ combinations of GDN, convolution and attention switches. At the RTX 4090 shape above, each value is the **geometric end-to-end latency ratio with a kernel enabled versus disabled**, averaged over the other switches. These are not isolated kernel runtimes or additive gains.

| Accelerated kernel | Enabled / disabled latency ratio (95% CI) | Mean latency change | Interpretation |
|---|---:|---:|---|
| **Triton gated delta (GDN)** | **0.248 (0.240–0.257)** | **75.2% lower**, approximately 4.03× speedup | Dominant acceleration at this shape. |
| Triton causal convolution | 0.986 (0.964–1.009) | 1.4% lower | Interval includes 1; a consistent benefit is not established. |
| FlashAttention prefix/suffix attention | 1.005 (0.965–1.045) | 0.5% higher | Interval includes 1; no clear acceleration at this shape. |

Kernel selection is workload dependent; enabling every kernel is not always fastest. The benchmark supports individual switches and their combinations.

### Grouped gated-delta optimization

A separate two-level conditional-SID study uses RTX 4090, 4,096 tokens per level, beam 256 and one suffix decode. Relative to the original GRBeam defaults, grouped prefix reuse and terminal-readout factoring reduce batch latency by **6.6–10.4% at batch ≥ 8**. Selected results:

| Prefix | Batch | Original, ms | Grouped, ms (95% CI) | Tuned OneLA branch, ms (95% CI) |
|---:|---:|---:|---:|---:|
| 512 | 8 | 98.4 ± 4.4 | 89.2 ± 13.5 | 88.9 ± 10.3 |
| 512 | 32 | 461.2 ± 6.8 | 420.3 ± 20.3 | 422.5 ± 11.9 |
| 1024 | 8 | 172.9 ± 8.6 | 158.8 ± 3.9 | 161.6 ± 15.2 |
| 1024 | 32 | 772.4 ± 17.2 | 720.1 ± 26.5 | 722.7 ± 5.9 |

Three process rounds, at least 50 warmups per path, 30 interleaved timed repetitions, with launch settings selected per batch before evaluation. These conditional-SID results use a different head and scoring protocol from the full-vocabulary runner below; that runner does not reproduce this table. The kernel runner measures the underlying grouped operator, not the complete application experiment.

FP32 fixed-history comparisons in the study had maximum absolute error below **1.6e-5**. BF16 candidate sets are not identical; finite-beam pruning can amplify small score differences. Random-weight results establish execution behavior, not pretrained retrieval quality.

In the single-layer GDN microbenchmark, tuned per-beam recurrence takes **0.430 ms**, grouping and terminal factoring reduce it to **0.164 ms**, and tuned OneLA takes **0.158 ms**. Across all 16 symmetrically tuned end-to-end shapes, GRBeam ranges from 2.6% faster to 1.4% slower than OneLA; 15/16 paired 95% intervals include parity. Allocated-memory peaks match at each shape; this accounting differs from sampled whole-device memory above.

</details>

## Install

Python 3.10+; PyTorch 2.2+ is the declared minimum (validation used newer versions).

```bash
git clone https://github.com/Greek-Guardian/Kadllm.git
cd Kadllm
python -m pip install -e .
# NVIDIA CUDA kernels and Qwen3.5 benchmark dependencies:
python -m pip install -e '.[cuda,benchmark]'
```

Install [FlashAttention](https://github.com/Dao-AILab/flash-attention#installation-and-features) separately for your PyTorch/CUDA combination. CPU imports do not require Triton, Transformers, or FlashAttention. The benchmark extra pins Transformers 5.20.2; run vLLM in a separate environment with its own compatible dependencies. The reported full-vocabulary comparison used vLLM 0.19.0.

## WideTuning

For a gated MLP, expand the intermediate dimension by adding a separate branch:

```text
f(x) = down(act(gate(x)) * up(x))
     + extra_down(act(extra_gate(x)) * extra_up(x))
```

`extra_down` starts at zero, preserving the initial function. Original and added parameters are separate, so freezing the base also protects it from AdamW weight decay. For a bias-free block with hidden width `d` and added width `r`, the expansion adds `3*d*r` parameters. Both branches execute; this is dense capacity expansion with input-dependent gating, without an expert router.

### Drop into an existing model

```python
import torch
from kadllm import install_widetuning

# model is your already loaded torch.nn.Module.
model.requires_grad_(False)
plan = {"model.layers.0.mlp": 256, "model.layers.1.mlp": 256}
manifest = install_widetuning(model, plan)
optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
# Run your normal forward, loss.backward(), and optimizer.step().
```

Choose paths from your model's `named_modules()`; no model-name guessing is performed. `install_widetuning` freezes only the selected original MLPs. Freeze the rest of the model separately, as above, or explicitly enable other parameters you intend to train. Create the optimizer **after** installing the new branches.

For a single MLP, or alternative projection names:

```python
from kadllm import GatedMLPSpec, WideTuningMLP

expanded = WideTuningMLP(mlp, extra_width=256)
dense = expanded.to_dense()
# Custom names: pass spec=GatedMLPSpec(
#     gate="w1", up="w3", down="w2", activation="activation")
```

`to_dense()` concatenates channels into the usual three projections. It removes split-branch execution overhead, but the wider MLP still has more FLOPs than the original. Save the expansion manifest, spec, freezing settings, and `state_dict`; install the same expansion on a fresh base before restoring. For merged checkpoints, update the model's per-layer width/configuration before using its loader. Automatic `save_pretrained()` reconstruction is not provided.

Plain `nn.Linear` gate/up/down projections are supported. Fused projections, quantization, MoE and sharded models need adapters. Initialization preserves the function mathematically; merging can change floating-point rounding. Freezing weights does **not** guarantee unchanged language behavior after training the added branch.

## GRBeam: shared-prefix inference

```text
prefill once per request → immutable prefix state
                                  ↓
beam token histories → replay short suffix → score/select tokens
                                  ↑
                       reuse the same prefix
```

With batch `B` and beam width `W`, persistent prefix states stay at `B`, rather than `B*W`. Selecting beam parents gathers token histories. The accelerated gated-delta kernel reads request-indexed initial states and does not write final per-beam states; the convolution kernel uses shared prefix taps; attention merges prefix and causal-suffix partitions using log-sum-exp statistics.

Replay trades repeated suffix computation for less state movement. It is designed for short outputs and wide beams; longer outputs can make replay expensive. The torch reference can allocate beam-sized intermediates and is not a claim of identical memory efficiency.

### Run without downloading a model

```python
import torch
from kadllm import grbeam_search
from kadllm.adapters import ReferenceHybridLM

model = ReferenceHybridLM(vocab_size=32).eval()
prompts = torch.randint(0, 32, (2, 5))
with torch.inference_mode():
    result = grbeam_search(model, prompts, widths=[2, 3, 4])
print(result.tokens.shape)  # [2, 4, 3]
print(result.valid)         # validity of constrained beam slots
```

This adapter is a tiny random model illustrating integration. For a loaded dense Qwen3.5 model:

```python
from kadllm.adapters import Qwen35GRBeamAdapter

# Qwen3_5ForConditionalGeneration; eval mode, single device, unpadded text.
adapter = Qwen35GRBeamAdapter(
    model.model.language_model, model.lm_head,
    gdn_backend="triton", conv_backend="triton", attention_backend="flash_attn",
    gdn_triton_config=(16, 1, 1, 8),
)
with torch.inference_mode():
    result = grbeam_search(adapter, input_ids, widths=[256, 256])
```

For `Qwen3_5ForCausalLM`, pass `model.model` as the text model. The launch tuple is `(value_tile, warps, stages, beam_group)`; tune it for your hardware. Grouped prefix loads and terminal-readout factoring are optional. Default RoPE, no padding, and text-only dense Qwen3.5 are the adapter's current scope. BF16 candidate rankings can differ from native inference; validate your trained checkpoint before deployment.

For another architecture, implement `GRBeamAdapter.prefill(input_ids)` returning `PrefillResult(logits[B,V], state)` and `decode(history[B,W,T], state)` returning logits `[B,W,V]`. Decode must replay the complete suffix without mutating the prefix. Operators can also be called directly from `kadllm.ops`; their docstrings specify tensor layouts.

| Component | Portable path | Accelerated path | Backward |
|---|---|---|---|
| Gated delta | PyTorch CPU/MPS/CUDA | Triton | torch only |
| Causal convolution | PyTorch, arbitrary positive width | Triton width 4, SiLU, no bias | torch only |
| Prefix/suffix attention | PyTorch, GQA and prefix masks | FlashAttention, unpadded prefix | torch only |
| WideTuning | PyTorch | ordinary PyTorch CUDA | yes |

GRBeam supports fixed depth, width schedules and boolean token constraints. It has no EOS stopping, length penalty, sampling, or continuous batching. Constraints mask full-vocabulary log probabilities without renormalizing the allowed subset.

## Run your own benchmarks

### Individual kernels: no checkpoint required

```bash
python benchmarks/grbeam_kernels.py --device cpu --ops gdn conv attention --output results/cpu.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/grbeam_kernels.py --device cuda --dtype bf16 \
  --ops gdn conv attention --backends torch accelerated \
  --batches 1 8 --beams 32 256 --suffixes 1 2 --prefixes 512 1024 \
  --gdn-config 16 1 1 8 --output results/kernels.json
```

Choose `--ops`, tensor dimensions, batches, beams, suffixes and attention prefixes independently (`--help`). Each accelerated case compares outputs with the torch reference and checks that the prefix is unchanged before timing. JSON includes raw latency samples, errors, shapes, versions and CUDA allocated-memory peaks. Failures are recorded and produce a nonzero exit code; they are not reported as speedups. CPU numbers are only local baselines.

### Full-model beam search and kernel ablations

Create one shared random checkpoint, then use the **same directory** for every backend:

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

Omit `--original-config` to construct a small random model. Preparation downloads no weights. Run on one otherwise idle GPU; the beam runner requires a device-memory baseline ≤64 MiB. Start with small batches and beams; wide-beam native baselines can exhaust memory or take minutes per call.

| `--backend` | Suffix implementation |
|---|---|
| `torch` | all reference operators |
| `gdn` / `conv` / `attn` | only that accelerated operator |
| `both` / `gdn_flash` / `conv_flash` | the corresponding pair |
| `flash` | Triton GDN + convolution + FlashAttention |
| `transformers` | native Transformers beam search |
| `vllm` | native vLLM beam search, separate environment |
| `external` | your `--adapter-factory module:function` returning `(adapter, search)` |

Use `--gdn-config 16 1 1 8` for an explicit grouped launch, `--cache-mode cold|warm` to distinguish cross-call reuse, and `--order-seed` to shuffle cases reproducibly. In vLLM 0.19+, `--vllm-gdn-backend triton` selects the official Triton prefill backend. Repeat commands in independent processes with different output files to estimate between-run variation. The beam runner checks candidate counts/uniqueness and records repeat stability; it does not assert numerical equivalence or retrieval quality.

## License

MIT for Kadllm's original code; see [LICENSE](LICENSE), [NOTICE](NOTICE) and [licenses](licenses) for upstream attribution and applicable terms. The gated-delta kernel derives from Flash Linear Attention; Qwen3.5 adapter ordering follows Transformers under Apache-2.0. FlashAttention is an optional external dependency.
