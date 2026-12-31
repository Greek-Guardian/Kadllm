# Rebuilding the training inputs

Run from the directory containing `layer_relay/` with Python 3.10+ and the project requirements. Use a separate working directory for generated data. Each output directory must be new. The commands publish it only after their checks succeed.

## Local input

```sh
printf '%s\n' '{"text":"A small example."}' > example.jsonl
python -m layer_relay.data local --src example.jsonl --out example-data
```

The result is UTF-8 `train.jsonl`. Each line carries one nonempty `text` string or one nonempty `ids` array in **reader** token space. The local command preserves an optional zero-based `boundary` on ID rows. It must index the last prompt token with at least one answer token following. Inputs carrying a `valid` mask are rejected so it cannot be silently lost. Other metadata is removed. It does not verify dataset identity, tokenizer provenance or test overlap.

## Six-source recipe

The following recipe reconstructs the general-text windows for the Qwen 4B/27B shared-ID pair and both Gemma 31B/Qwen 27B directions. Other paper runs can have different recipes. Obtain the data and model tokenizers under their respective terms. No text, user identifiers, model weights or credentials are included here.

| Source | Windows in each batch of 256 |
|---|---:|
| English Wikipedia | 32 |
| Chinese Wikipedia | 64 |
| TinyStories | 16 |
| SkyPile | 64 |
| CC-News | 32 |
| OpenWebText | 48 |

`six_sources.json` pins repository revisions, filenames, tokenizer hashes and the historical batch order through the order of the source keys. Preserve that order. The 15 compressed row masks reconstruct the selected text in shard order. Each mask uses one bit per input row, most significant bit first, with zero padding, zlib compression and base64 encoding. The original filtering removed short or malformed text, normalized duplicates, pilot validation overlap, held-out hashes and probe matches, and required lossless tokenizer round trips. The masks replay those decisions for the specified files only. They cannot detect semantic overlaps in new data.

```sh
python -m layer_relay.data download --out raw
python -m layer_relay.data clean --src raw --out clean
python -m layer_relay.data pack --pair shared --src clean --out shared \
    --donor "$QWEN4" --reader "$QWEN27"
python -m layer_relay.data pack --pair g30-32 --src clean --out forward \
    --donor "$GEMMA31" --reader "$QWEN27"
python -m layer_relay.data pack --pair Q32-30 --src clean --out reverse \
    --donor "$QWEN27" --reader "$GEMMA31"
```

Set the model variables to local directories containing the original tokenizer files. To work offline, replace the download step with the pinned Parquet files named `<source-key>-<zero-based-index>.parquet` in `raw/`. Both paths verify each raw SHA-256. Cleaning verifies all 2,439,834 selected documents through the original per-shard JSONL digests. Validation uses a deterministic normalized-text hash split. Documents concatenate within each source and split. One seeded shuffle (1402) fixes the batch layout for 10,000 batches of 512-token windows.

Each pack produces `train.jsonl` and `val.jsonl` with reader IDs. The shared recipe retains only documents with identical token sequences at both endpoints and appends ID 248044. The verified binary arrays are little-endian unsigned 32-bit integers, with 512 validation windows. The cross-vocabulary recipes reproduce the original independent causal encoding of each reader token, including document boundaries, byte fallback, donor end indices and valid loss positions. The verified `*.train` and `*.val` plans include those fields, with 256 validation windows. Use these plans for exact historical alignment and loss masking. The reader-only JSONL does not encode the original loss mask. Dataset construction alone does not provide model-specific training backend support.

## Response-phase continuation

For the Qwen 4B to 27B continuation, point `$CHAT` at a licensed local copy of the first four Chinese-general JSONL shards of UltraData-SFT-2605 (`data/think/Chinese-general`). The original filenames and SHA-256 hashes are in `response.json`. The local copy is required because an upstream revision was not recorded.

```sh
python -m layer_relay.data response --src "$CHAT" --base shared/train.bin \
    --donor "$QWEN4" --reader "$QWEN27" --out response-data
```

The first user message is rendered with an empty thinking block. Only the first assistant's answer content is appended, clipped to fit 512 tokens. The separate reasoning field is ignored. Both endpoints must agree on the IDs. The historical selection excluded normalized test-question matches. The 25,600 trajectories replace 10% of the first 1,000 general-text batches, preserving all other slots. The builder verifies the trajectory file and slot mask against archived digests and checks the 5,422,246 added answer positions.

`train.jsonl` is the mixed input. `prefixes.jsonl` contains the local source identifiers, IDs and last prompt index (`boundary`) in replacement order. `mask.npy` marks the replaced slots. Keep generated files private. The prefix control uses positions through the boundary inclusive, while the response treatment includes all answer positions as well. Both use the frozen model's distributions as KL targets. The portable CLI illustrates both objectives on supported dense Llama and Qwen3 backbones. It cannot load the historical Qwen3.5/3.8 hybrid pair. For that pair, the archived runner also excludes document separators from general-text KL. Use `python -m layer_relay.train` with `--objective prefix` for this control or `--objective response` (default) for the treatment on supported models. The mixed JSONL includes `boundary` only for trajectory rows. Neither mode truncates inputs. Ordinary rows use the same full loss in both modes. Both arms used the same inputs.

## Training with the historical Gemma plans

The archived single-bridge trainer uses the entire plan, including the valid loss positions. Run from the same directory as above. The two commands below are independent full training jobs. Each assumes a single node with eight sufficiently large CUDA devices, compatible local model snapshots and a Transformers build supporting both architectures. Run them separately. The shared objective module lives in the parent of `gem/`, so put that directory on the Python import path.

```sh
export GEMMA31 QWEN27
FAST="$PWD/experiments/paper_wave2/fast29"
export PYTHONPATH="$FAST${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import json, os
g, q = os.environ["GEMMA31"], os.environ["QWEN27"]
for name, donor, reader, i, j in [
    ("g30-32", g, q, 30, 32), ("Q32-30", q, g, 32, 30)
]:
    cfg = dict(donor=donor, reader=reader, i=i, j=j, seed=1402,
               batch=256, eval_batch=256, steps=10000, interval=64,
               warmup=32, lr=0.0002, chunk=16)
    with open(name + ".json", "x") as f:
        json.dump(cfg, f, indent=2)
PY
torchrun --standalone --nproc-per-node=8 "$FAST/gem/train.py" \
    g30-32.json forward/g30-32.train forward/g30-32.val run-forward
torchrun --standalone --nproc-per-node=8 "$FAST/gem/train.py" \
    Q32-30.json reverse/Q32-30.train reverse/Q32-30.val run-reverse
```

The cut indices count completed blocks. The global batch and validation batch are each 256 windows. The trainer uses AdamW with weight decay 0.01 on the matrix and zero on the bias. Append `--resume` to the same command only with the original recipe, verified plans, model snapshots and matching `latest.pt`. Keep the generated recipes local as they contain model paths.
