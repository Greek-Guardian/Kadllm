# Shared frozen forwards for affine KL distillation

Use `python -m layer_relay.train --help` from the subproject root. The engine
supports dense Hugging Face Llama and Qwen3 decoders with a linear reader
head. It keeps native attention masks and rotary embeddings. Other model
families, special logit scaling, quantized heads and sharded backbones
require separate model-specific validation.

Cuts count completed blocks. For example, 4→4 takes the donor residual after
block 4 and starts the reader at block 5. The alignment supplies one **zero-based,
inclusive** donor endpoint per reader token. Each row is an unpadded sequence.
Construct these inputs with the same tokenizer revisions and mode used for
decoding. The engine checks endpoint bounds and monotonicity. These checks
alone cannot establish that a tokenizer mapping is causal.

## What is shared

Each microbatch runs one frozen donor prefix and one unmodified reader
teacher. Both use evaluation mode without gradients. The student suffix
runs separately for each FP32 bridge. The bridge output is cast to the
reader's activation dtype. The reader and teacher share frozen parameters.
The teacher hidden states are retained, so each rank can project them in
small tiles without retaining full-sequence vocabulary logits. Only one
student suffix needs an activation graph at a time.

For every supervised reader position the objective is the forward KL from the
teacher's distribution to the student's over the entire vocabulary.
`--chunk` bounds the number of rows normalized together. The backward
pass computes the gradient at the student hidden state tile by tile,
then propagates it through the suffix once. Vocabulary storage scales
with the projection tile size times the vocabulary size. Hidden states,
attention workspaces and suffix activations still depend on sequence
length. `--checkpoint-suffix` trades additional suffix computation for
activation storage.

`--device cuda:1 --donor-device cuda:0` places the donor and reader on
separate devices in a single process. Independent forwards are submitted
before transferring the aligned states. Actual overlap depends on the
devices and their interconnect. This option does not shard one backbone
across GPUs. In distributed data-parallel training use one colocated pair
per process instead.

## Numeric gate

The default projection tile equals the KL chunk. With `--autotune`, the
first real microbatch is used to test larger projection tiles. The KL
reduction chunk and input microbatch stay fixed. Deterministic mode is
required. The reference is replayed and each candidate must match the
unscaled losses and every trainable gradient exactly on three repetitions.
Only a faster median wall time wins. Timings are seconds including backward
and device synchronization. A null timing means mismatch or insufficient
device memory. Unsupported shapes retain the reference. Calibration
preserves incoming gradients and never calls the optimizer. Use deterministic
affine bridges without dropout or mutable training buffers.

The gate covers the measured batch on that runtime. Matching one batch
does not guarantee equality across future inputs, devices, or resumed
runs. Keep tuning disabled for a fixed projection schedule. Historically
validated architecture-specific implementations under
`experiments/paper_wave2/fast29/` have their own numerical gates.

## Optional CUDA Graph

With `--autotune --cuda-graph`, the engine also times a graph for full
tiles of the selected projection size. It captures the two frozen output
projections, KL reductions and student hidden gradient. The last partial
tile runs eagerly. Each replay receives fresh hidden states, the current
loss scale and the running loss sum. Bridge gradients and optimizer
state stay outside the graph.

The same three-run exactness and speed checks apply. Inspect `graph_status`
and `graph_seconds` in the tuning report. CPU, small batches, failed
capture, numerical mismatch and slower replay retain the eager path.
A recoverable replay failure disables further graph use for that shape.
A device fault still requires restarting from a checkpoint. Use the pair
from one execution stream and keep frozen weights and precision fixed.
Graph buffers use extra device memory and are local to this process.
Restoring the selected projection size alone leaves graph replay off.

## Standalone use

```python
from layer_relay.engine import FrozenPair, enable_strict

enable_strict()  # before initializing CUDA or loading the two backbones
# Load a donor decoder, a reader causal LM and the desired affine bridges.
pair = FrozenPair(donor, reader, donor_cut=4, reader_cut=4)
# Release the original donor when no longer needed to free unused blocks.
del donor
optimizer.zero_grad(set_to_none=True)
losses = pair.backward(donor_ids, reader_ids, ends, bridges, chunk_size=16)
optimizer.step()
```

All three inputs are two-dimensional LongTensors. For gradient accumulation,
pass `scale=reader_ids.numel() / total_reader_tokens` for each microbatch
when gradients will be summed. The returned loss for each bridge is the
unscaled microbatch mean. Check finiteness and clip gradients before
applying an update in a production loop. The CLI handles both.

Run `python -m unittest discover -s tests -p test_engine.py` to test real
randomly initialized HF decoders on CPU. The reference inserts the bridge
via a block hook and computes a full vocabulary loss without chunking.
