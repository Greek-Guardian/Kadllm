# Train and decode an affine relay

Run from the project directory on Linux or macOS with Python 3.11+ and the dependencies in
[requirements.txt](../requirements.txt). No experiment workspace, network service
or prior run is required. Use two local, immutable Hugging Face snapshots with
fast tokenizers and safetensors. For decoder support, architecture-specific
dependencies and historical weights see [large-model profiles](special.md).
Use the smoke tests before benchmarking a new accelerator.

## An offline check

```sh
python -m unittest discover -s tests -p 'test_portable.py'
```

This fits three bridges on tiny random networks, compares continuous and
resumed weights exactly, warm-starts a low-rank bridge, and compares cached
generation with cold replay on eight prompts. It does not download weights.

## Your own models

Set DONOR and READER to the snapshot directories. Each JSONL record contains
either a nonempty `text` string or an `ids` array of reader tokens. Include any
required template and BOS yourself. Generic profiles add no chat template or special token. Pinned profiles handle stream starts as documented.
The [paper recipes](../data/README.md) are separate from this miniature example.

```sh
printf '%s\n' '{"text":"A frozen reader predicts the next token."}' \
  '{"text":"An affine bridge translates a hidden state."}' > examples.jsonl
python relay.py data local --src examples.jsonl --out corpus
python relay.py train --donor "$DONOR" --reader "$READER" \
  --donor-cut 4 --reader-cut 4 --data corpus/train.jsonl \
  --output parent --steps 2 --ranks full
python relay.py train --donor "$DONOR" --reader "$READER" \
  --donor-cut 4 --reader-cut 4 --data corpus/train.jsonl \
  --parent parent/rfull-2.safetensors --output sweep --steps 2 \
  --ranks 16,64,128 --autotune
python relay.py infer --donor "$DONOR" --reader "$READER" \
  --bridge sweep/r64-2.safetensors --smoke-test
python relay.py infer --donor "$DONOR" --reader "$READER" \
  --bridge sweep/r64-2.safetensors --prompt 'The capital of France is'
```

Cuts count completed blocks. Choose valid internal cuts and ranks for your
models. The examples reuse two windows for illustration. Use a separate stream
for a real continuation. Each step reads `--batch` records per worker, in file
order, without cycling. Keep tokenizer snapshots fixed. Use `--mode shared_ids`
for known shared tokenizers to require compatibility. Otherwise auto selects
verified shared IDs or independent causal pieces. Ambiguous shared vocabularies with conflicting special-token roles fail closed. See [alignment and
decoding](inference.md). Archived checkpoints without the new metadata stay
with their original drivers and cannot silently inherit a new alignment.

The default `--objective response` covers every supervised position. On records with
an integer `boundary` (last prompt index), `--objective prefix` keeps the
same forward input and masks KL after that index. Plain rows use every
position under either setting. Use the mixed file directly, never the
trajectory metadata file. Pinned profiles additionally apply their historical masks and accept verified Gemma plans.

## Scaling and restart

* Set `--device cuda --dtype bfloat16` on both commands for BF16 backbones.
  The bridge stays FP32. For separate training devices use `--donor-device cuda:0
  --device cuda:1`. Each backbone must fit its device.
* For data parallelism replace `python relay.py train` with
  `torchrun --standalone --nproc-per-node=2 -m layer_relay.train` and use
  `--device cuda`. The global loss weights every reader position equally.
  Each process reads the global batch and computes its own strided share.
* A rank list shares both frozen forwards. Set `--microbatch` for equal-length
  rows, `--chunk` for vocabulary projection and `--checkpoint-suffix` to
  trade recomputation for memory. See [engine](engine.md) for the numerical
  gate on larger projection tiles. Changing batch shape can change rounding.
* With a full parent, factors split the singular values equally and inherit
  its bias. Without a parent, linear layers use seeded PyTorch initialization.
  AdamW uses weight decay 0.01 on matrices and zero on biases.
* Use a fresh directory per run on a filesystem supporting advisory locks. Rank zero holds an exclusive writer lock. To resume, repeat the same invocation with
  `--resume` and a larger total step count. Keep input bytes, execution
  environment and worker count fixed. The authoritative local checkpoint is
  `latest.pt` (step, cursor, tuning choice, parameters and optimizer).
  Use only your own trusted restart files. Publish only the per-rank
  safetensors. Never include raw prompts, access tokens or local paths in
  published artifacts.

On a CUDA reader, `--cuda-graph` requests a verified graph and enables
autotuning. Capture is process-local. A restart reuses the selected eager
tile size without restoring a graph. Inspect the tuning record before
attributing a speedup to capture.
