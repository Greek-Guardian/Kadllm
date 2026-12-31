# Relay decoding

Run these commands from `Synthetic-Corpus-Callosum/`. Use a bridge exported by
the portable trainer and the **same** two frozen model snapshots, tokenizer files
and precision. See [supported architectures](special.md) for hybrid and rolling-cache decoders. The default device is CPU, the default dtype
is float32. Both models load on CPU for fingerprint checks before the active
segments move to the requested device. Do not load untrusted custom code.

```sh
python -m layer_relay.inference --donor ./donor --reader ./reader \
  --bridge ./bridge.safetensors --device cuda --smoke-test

python -m layer_relay.inference --donor ./donor --reader ./reader \
  --bridge ./bridge.safetensors --device cuda --max-new-tokens 128 \
  --prompt 'The most important difference is'
```

Use `--dtype bfloat16` only for a bridge bound to BF16 backbones. Prompts are
literal text without chat templating. Pinned Gemma and Muse reader profiles add an initial BOS if absent. For chat, first
render the reader's template with the same settings used for training. Output is
one JSON object per prompt. `tokens` contains completion IDs excluding terminal
EOS. The trace records the actual greedy ID including EOS, both cache lengths,
added tokens, donor rollback and elapsed times in seconds. The reader's
`generation_config.eos_token_id` defines all stop IDs. Only if absent or null
does the decoder fall back to the reader tokenizer's EOS. The resolved set
must be nonempty and every ID must exist in both the vocabulary and the output
head. Bridge metadata binds that set, so a changed or missing stop policy fails
validation. No KV is shared
between prompts. For the first eight decoding steps (or until EOS), cold replay
must agree on the top token and its log probability within 0.08 nat. The smoke
test checks eight fixed prompts capped at eight steps. This gate checks execution
consistency, not task quality. Test prompt formatting, stopping and parsing on
separate development examples before scoring a benchmark.

## Alignment is part of the checkpoint

At inference, `--mode auto` reads the bound mode. An override must match the
artifact. A cut counts completed blocks, before the donor's final normalization.
Use `relay.py bind` for supported historical weights. The table below describes generic modes. The [paper profiles](special.md) take precedence for verified pairs.

| Mode | Training and generation contract |
| --- | --- |
| `shared_ids` | A shared fast-tokenizer backend, vocabulary and special-token map are required. Use the same prefill and feed back each reader ID unchanged. |
| `causal_pieces` | Independently encode each reader token's bytes into donor pieces and select the final donor state. Keep the donor stream continuous. No merge crosses a reader boundary. Use ByteLevel or SentencePiece byte-fallback tokenizers. |
| `causal_prefix` | Legacy ByteLevel protocol. Re-tokenize each visible prefix, crop donor KV to the longest common prefix, then append the changed suffix. Reader KV remains incremental. Branching histories need the original tree trainer. |

During training, automatic selection uses shared IDs only when the tokenizer
checks agree. If the full or base vocabulary matches but the tokenizer backend
or special-token roles differ, automatic training stops. Inspect the exact
snapshots and control tokens before choosing a protocol. A difference in the
model's generation stop list alone does not change the tokenizer. Distinct
vocabularies use lossless causal pieces. Cross-vocabulary
BOS and EOS map by role, other control tokens require matching special spellings.
Unsupported bytes or unknown IDs fail closed. For legacy prefix mode an
incomplete final UTF-8 sequence is handled separately, but malformed byte
streams fail. For the piece mode even an isolated byte is preserved where
the donor has byte tokens. The decoded display string can replace incomplete
Unicode, so use the recorded IDs for replay.

## Evaluate a JSONL file

Supply one JSON object per line with a unique integer or nonempty string
`id`, a nonempty string `prompt`, and optionally a string `answer`.

```json
{"id":1,"prompt":"Two plus two equals","answer":"4"}
{"id":2,"prompt":"Once upon a time"}
```

```sh
python -m layer_relay.inference --donor ./donor --reader ./reader \
  --bridge ./bridge.safetensors --device cuda --max-new-tokens 128 \
  --input questions.jsonl > predictions.jsonl
```

Requests run independently in file order. The first eight requests (or all
if fewer) pass the cold replay check described above before any predictions
are emitted. Later requests use only cached decoding. Per-row outputs omit
the input prompt and reference. Treat completions and IDs as sensitive if
the model could repeat private text. The last line gives the scored count
and exact-match fraction in [0, 1], or null for no labels. Only leading
and trailing whitespace is ignored. This generic score does not reproduce
the paper's task-specific answer extraction or equivalence rules.
