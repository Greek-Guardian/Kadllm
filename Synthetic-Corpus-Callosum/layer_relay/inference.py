"""Greedy relay decoding with independent, request-local donor and reader caches."""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch
from torch import nn

from .alignment import Aligner, MODES
from .artifacts import reader_eos_ids
from .engine import _core, _segment, enable_strict


def _clone(module):
    """Share immutable parameters, never change the caller's module tree or layer indices."""
    new = copy.copy(module)
    new._modules = module._modules.copy()
    return new


def _side(lm, cut, donor):
    base = _core(lm, cut)
    kinds = getattr(base.config, "layer_types", None)
    if getattr(base.config, "use_sliding_window", False) or (
        kinds and any(k != "full_attention" for k in kinds)
    ):
        raise ValueError("Only full-attention layers support this cache adapter")
    backbone = _segment(base, 0, cut) if donor else _segment(base, cut, None)
    selected = backbone.layers
    backbone.layers = nn.ModuleList()
    for i, original in enumerate(selected):
        layer = _clone(original)
        layer.self_attn = _clone(original.self_attn)
        layer.self_attn.config = backbone.config
        layer.self_attn.layer_idx = i
        backbone.layers.append(layer)
    return backbone


class RelayDecoder:
    """Reusable model split. Each call starts with empty KV on both sides."""

    def __init__(self, donor, reader, bridge, aligner, donor_cut, reader_cut):
        if donor.training or reader.training:
            raise ValueError("Call eval() on both frozen backbones before decoding")
        self.a = _side(donor, donor_cut, True)
        self.b = _side(reader, reader_cut, False)
        self.head = reader.lm_head
        self.bridge = bridge
        self.aligner = aligner
        self.device = self.a.embed_tokens.weight.device
        if (
            self.device != self.head.weight.device
            or next(bridge.parameters()).device != self.device
        ):
            raise ValueError(
                "The inference adapter requires both models and the bridge on one device"
            )
        self.eos = set(reader_eos_ids(reader, aligner))

    def _lower(self, ids, past=None, cache=True):
        return self.a(
            input_ids=torch.tensor([ids], device=self.device),
            past_key_values=past,
            use_cache=cache,
            return_dict=True,
        )

    def _upper(self, states, past=None, cache=True):
        z = self.bridge(states.float()).to(self.head.weight.dtype)
        o = self.b(
            inputs_embeds=z, past_key_values=past, use_cache=cache, return_dict=True
        )
        logits = self.head(o.last_hidden_state[:, -1]).float()[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite relay logits")
        return logits, o.past_key_values

    def _cold(self, ids):
        # Retokenized history may branch: evaluate each reader endpoint independently.
        if self.aligner.mode == "causal_prefix":
            states = torch.cat(
                [
                    self._lower(
                        self.aligner.prefix(ids[:i]), cache=False
                    ).last_hidden_state[:, -1:]
                    for i in range(1, len(ids) + 1)
                ],
                dim=1,
            )
        else:
            donor, ends = self.aligner.plan(ids)
            states = self._lower(donor, cache=False).last_hidden_state[:, ends]
        return self._upper(states, cache=False)[0]

    def _prefix_step(self, history, ids, past):
        new = self.aligner.prefix(ids)
        common = 0
        for x, y in zip(history, new):
            if x != y:
                break
            common += 1
        if common == len(new):
            raise ValueError("Reader token did not advance the aligned donor prefix")
        if common < len(history):
            past.crop(common)
        o = self._lower(new[common:], past)
        return new, o.past_key_values, o.last_hidden_state[:, -1:], common

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=64, check_cache=True):
        ids = self.aligner.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids or max_new_tokens < 1:
            raise ValueError("Use a nonempty prefill and a positive generation budget")
        generated, trace, history = [], [], []
        donor_kv = reader_kv = None
        stop = "length"
        for step in range(max_new_tokens):
            start = time.perf_counter()
            consumed = 0 if step == 0 else len(ids) - 1
            old = len(history)
            if self.aligner.mode == "causal_prefix":
                states = []
                rollback = 0
                for j in range(consumed + 1, len(ids) + 1):
                    before = len(history)
                    history, donor_kv, hidden, reuse = self._prefix_step(
                        history, ids[:j], donor_kv
                    )
                    rollback += before - reuse
                    states.append(hidden)
                h = torch.cat(states, dim=1)
            else:
                new, ends = self.aligner.plan(ids[consumed:])
                o = self._lower(new, donor_kv)
                h = o.last_hidden_state[:, ends]
                donor_kv = o.past_key_values
                history.extend(new)
                rollback = 0
            logits, reader_kv = self._upper(h, reader_kv)
            if donor_kv.get_seq_length() != len(
                history
            ) or reader_kv.get_seq_length() != len(ids):
                raise RuntimeError("Incorrect donor or reader KV length")
            token = logits.argmax().item()
            info = dict(
                token=token,
                donor_length=len(history),
                reader_length=len(ids),
                donor_rollback=rollback,
                donor_added=len(history) - old + rollback,
                reader_added=len(ids) - consumed,
                seconds=time.perf_counter() - start,
            )
            if check_cache and step < 8:
                start = time.perf_counter()
                cold = self._cold(ids)
                error = (
                    (cold.log_softmax(-1)[token] - logits.log_softmax(-1)[token])
                    .abs()
                    .item()
                )
                info.update(logp_error=error, cold_seconds=time.perf_counter() - start)
                if token != cold.argmax().item() or not error <= 0.08:
                    raise RuntimeError(
                        f"Cold replay failed at step {step}, logp error {error}"
                    )
            trace.append(info)
            if token in self.eos:
                stop = "eos"
                break
            if token not in self.aligner.reader_ids:
                raise ValueError("The reader sampled an unmapped vocabulary row")
            generated.append(token)
            ids.append(token)
        return dict(
            text=self.aligner.reader.decode(generated, skip_special_tokens=False),
            tokens=generated,
            stop=stop,
            trace=trace,
        )


def generate(
    donor,
    reader,
    bridge,
    aligner,
    donor_cut,
    reader_cut,
    prompt,
    max_new_tokens=64,
    check_cache=True,
):
    return RelayDecoder(donor, reader, bridge, aligner, donor_cut, reader_cut).generate(
        prompt, max_new_tokens, check_cache
    )


def evaluate(decoder, path, max_new_tokens):
    """Validate the manifest, gate the first eight requests, then stream results."""
    samples, seen = [], set()
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                key, prompt = row["id"], row["prompt"]
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid JSONL record on line {line_no}") from None
            if (
                type(key) not in (int, str)
                or key == ""
                or key in seen
                or not isinstance(prompt, str)
                or not prompt
                or ("answer" in row and not isinstance(row["answer"], str))
            ):
                raise ValueError(f"Invalid fields or duplicate ID on line {line_no}")
            seen.add(key)
            samples.append((key, prompt, row.get("answer")))
    if not samples:
        raise ValueError("Empty evaluation file")

    checks = min(len(samples), 8)
    pending = []
    scored = correct = 0
    for number, (key, prompt, answer) in enumerate(samples, 1):
        result = decoder.generate(prompt, max_new_tokens, check_cache=number <= checks)
        match = None
        if answer is not None:
            scored += 1
            match = result["text"].strip() == answer.strip()
            correct += int(match)
        pending.append(dict(type="prediction", id=key, exact_match=match, **result))
        if number >= checks:
            yield from pending
            pending.clear()
    yield dict(
        type="summary",
        count=len(samples),
        cache_checked=checks,
        scored=scored,
        correct=correct,
        exact_match=correct / scored if scored else None,
    )


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .artifacts import bridge_metadata, load_bridge

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", required=True)
    parser.add_argument("--reader", required=True)
    parser.add_argument("--bridge", required=True)
    parser.add_argument("--mode", choices=MODES, default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--input", help="JSONL with id, prompt and optional answer")
    prompts.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    mode = bridge_metadata(args.bridge)["mode"] if args.mode == "auto" else args.mode
    names = (args.donor, args.reader)
    al = Aligner(
        *(AutoTokenizer.from_pretrained(n, trust_remote_code=False) for n in names),
        mode=mode,
    )
    enable_strict()
    a, b = (
        AutoModelForCausalLM.from_pretrained(
            n,
            dtype=getattr(torch, args.dtype),
            attn_implementation="sdpa",
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()
        for n in names
    )
    bridge, meta = load_bridge(args.bridge, a, b, al)
    decoder = RelayDecoder(a, b, bridge, al, meta["donor_cut"], meta["reader_cut"])
    # Only move the active decoder blocks to the accelerator.
    decoder.a.to(args.device)
    decoder.b.to(args.device)
    decoder.head.to(args.device)
    decoder.bridge.to(args.device)
    decoder.device = decoder.head.weight.device
    del a, b
    if args.input is not None:
        for row in evaluate(decoder, args.input, args.max_new_tokens):
            print(json.dumps(row, ensure_ascii=False), flush=True)
        return
    texts = [args.prompt]
    if args.smoke_test:
        texts = [
            f"Question: What is the capital of {c}?\nAnswer:"
            for c in (
                "France",
                "Italy",
                "Japan",
                "Germany",
                "China",
                "Spain",
                "Canada",
                "India",
            )
        ]
    for prompt in texts:
        result = decoder.generate(
            prompt,
            min(8, args.max_new_tokens) if args.smoke_test else args.max_new_tokens,
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
