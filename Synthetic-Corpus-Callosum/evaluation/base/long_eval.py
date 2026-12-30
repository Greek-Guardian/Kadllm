"""Run fixed bilingual long-input scoring or generation, one shard per process."""

import gzip
import json
import sys
from pathlib import Path

import eval as runtime
from fast_plan import accelerate

key, mode, shard, total = sys.argv[1:]
long_shard, long_total = int(shard), int(total)
torch, DynamicCache = runtime.torch, runtime.DynamicCache
bt, B, head, t, full = runtime.bt, runtime.B, runtime.head, runtime.t, runtime.full
relay = runtime.relay
cross = relay and key == "llama-qwen"
if relay:
    A, map_h = runtime.A, runtime.map_h
if cross:
    align, at, source_ids = runtime.align, runtime.at, runtime.source_ids


def render(text):
    return bt.encode(text, add_special_tokens=False)


def prefill(ids, cache=None):
    if relay and not cross:
        ah = A(t(ids), use_cache=False).last_hidden_state
        return B(
            inputs_embeds=map_h(ah), past_key_values=cache, use_cache=cache is not None
        ).last_hidden_state
    return full(ids, cache)


if cross:
    for spelling, idx in bt.get_added_vocab().items():
        if idx not in align.bbytes and idx not in bt.all_special_ids:
            text = bt.decode([idx], clean_up_tokenization_spaces=False)
            assert (
                text == spelling
                and at.decode(at.encode(text, add_special_tokens=False)) == text
            )
            align.bbytes[idx] = text.encode("utf-8")
    align.plan = accelerate(align)


def sample(ids, temp, seed):
    bc = DynamicCache(config=B.config)
    ac = DynamicCache(config=A.config) if relay else None
    if relay and not cross:
        ah = A(t(ids), past_key_values=ac, use_cache=True).last_hidden_state
        h = B(
            inputs_embeds=map_h(ah), past_key_values=bc, use_cache=True
        ).last_hidden_state
    else:
        h = prefill(ids, bc)
        if cross:
            prev = source_ids(ids)
            last = A(t(prev), past_key_values=ac, use_cache=True).last_hidden_state[
                :, -1:
            ]
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    reason = "limit"
    stops = set([bt.eos_token_id])
    stops.update(
        x
        for x in bt.all_special_ids
        if bt.convert_ids_to_tokens(x) in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"]
    )
    # Only text vocabulary and EOS participate, in all conditions.
    legal = torch.zeros(head.weight.shape[0], device="cuda", dtype=torch.bool)
    legal[list(set(bt.get_vocab().values()) - set(bt.all_special_ids) | stops)] = True
    for j in range(1024):
        logits = head(h[:, -1]).float()[0].masked_fill(~legal, -torch.inf)
        if temp:
            vals, ix = torch.sort(logits / temp, descending=True)
            probs = vals.softmax(-1)
            probs.masked_fill_(probs.cumsum(0) - probs >= 0.95, 0)
            tok = int(ix[torch.multinomial(probs, 1, generator=g)])
        else:
            tok = int(logits.argmax())
        if tok in stops:
            reason = "eos"
            break
        out.append(tok)
        if j == 1023:
            break
        if not relay:
            h = B(t([tok]), past_key_values=bc, use_cache=True).last_hidden_state
            continue
        if cross:
            nxt = source_ids(ids + out)
            k = 0
            for a1, b1 in zip(prev, nxt):
                if a1 != b1:
                    break
                k += 1
            if k < len(prev):
                k = min(k, len(nxt) - 1)
                ac.crop(k)
            if k < len(nxt):
                last = A(
                    t(nxt[k:]), past_key_values=ac, use_cache=True
                ).last_hidden_state[:, -1:]
            prev = nxt
        else:
            last = A(t([tok]), past_key_values=ac, use_cache=True).last_hidden_state
        h = B(
            inputs_embeds=map_h(last), past_key_values=bc, use_cache=True
        ).last_hidden_state
    return out, reason


import gzip

step = int(runtime.ck["step"])
dst = Path(f"long-{key}-{mode}-{step}-{long_shard}.jsonl")
seen = (
    {json.loads(l)["id"] for l in dst.read_text().splitlines()}
    if dst.exists()
    else set()
)
with torch.inference_mode(), dst.open("a", buffering=1) as f:
    for n, r in enumerate(json.load(gzip.open("long-inputs.json.gz", "rt"))):
        if n % long_total != long_shard or r["id"] in seen:
            continue
        ids = render(r["prompt"])
        r["input_tokens"] = len(ids)
        if r["type"] == "read":
            labs = [
                bt.encode(c, add_special_tokens=False) for c in (" A", " B", " C", " D")
            ]
            assert all(len(v) == 1 for v in labs)
            pred = int(
                head(prefill(ids)[:, -1]).float()[0, [v[0] for v in labs]].argmax()
            )
            r.update(pred=pred, correct=pred == r["gold"])
            del r["prompt"]
        else:
            out, stop = sample(ids, r["temp"], r.get("seed", 811))
            grams = list(zip(out, out[1:], out[2:], out[3:]))
            r.update(
                text=bt.decode(out),
                stop=stop,
                tokens=len(out),
                rep=1 - len(set(grams)) / len(grams) if grams else 0,
            )
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
