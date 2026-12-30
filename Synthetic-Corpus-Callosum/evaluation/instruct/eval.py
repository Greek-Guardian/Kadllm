from scoring import *
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    DynamicCache,
)
import sys, torch, os


key, mode, shard, parts = sys.argv[1:]
shard = int(shard)
parts = int(parts)
relay = mode == "relay"
from resume_guard import claim
import scoring
_result_path = Path(f"{key}-{mode}-{shard}.jsonl")
_result_lock = claim(_result_path, [key + ".pt", "inputs.json", __file__, scoring.__file__], sys.argv[1:])
ck = torch.load(key + ".pt", map_location="cpu", weights_only=True)
a, b = ck["models"]
i, j = ck["cuts"]
assert (
    ck["step"] == 10000
    and a == "Qwen3.5-2B"
    and b == "Qwen3.5-0.8B"
    and tuple((i, j)) == (11, 11)
)


def load(name):
    path = Path("cross-family-assets") / name
    cls = (
        AutoModelForImageTextToText if name.startswith("Qwen") else AutoModelForCausalLM
    )
    m = (
        cls.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
        .to("cuda")
        .eval()
    )
    return (
        m.model.language_model if name.startswith("Qwen") else m.model,
        m.lm_head,
        AutoTokenizer.from_pretrained(path),
    )


def cut(stack, start, end):
    stack.layers = stack.layers[start:end]
    kinds = getattr(stack.config, "layer_types", None)
    if kinds is not None:
        stack.config.layer_types = kinds[start:end]
    stack.config.num_hidden_layers = len(stack.layers)
    for index, block in enumerate(stack.layers):
        for sub in block.modules():
            if hasattr(sub, "layer_idx"):
                sub.layer_idx = index


def t(ids):
    return torch.tensor([ids], device="cuda")


B, head, bt = load(b)
if relay:
    A, other, at = load(a)
    del other
    cut(A, 0, i + 1)
    A.norm = torch.nn.Identity()
    cut(B, j + 1, None)
    assert (
        at.backend_tokenizer.to_str() == bt.backend_tokenizer.to_str()
        and at.chat_template == bt.chat_template
    )
    W = ck["bridge"]["linear.weight"].cuda()
    bias = ck["bridge"]["linear.bias"].cuda()


def map_h(x):
    return torch.nn.functional.linear(x.float(), W, bias).to(x.dtype)


def full(ids, cache=None):
    kw = dict(use_cache=cache is not None, past_key_values=cache)
    if not relay:
        return B(t(ids), **kw).last_hidden_state
    return B(
        inputs_embeds=map_h(A(t(ids), use_cache=False).last_hidden_state), **kw
    ).last_hidden_state


def chat(prompt):
    return bt.apply_chat_template(
        [
            dict(role="system", content="You are a helpful assistant."),
            dict(role="user", content=prompt),
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prefix_ids(prompt):
    return bt.encode(chat(prompt), add_special_tokens=False)


def article_ids(text):
    return prefix_ids(
        "Continue the following passage in its original language. Return only the continuation.\n\n"
        + text
    )


def gen(ids, limit, pattern):
    bc = DynamicCache(config=B.config)
    out = []
    stop = "limit"
    if relay:
        ac = DynamicCache(config=A.config)
        h = B(
            inputs_embeds=map_h(
                A(t(ids), past_key_values=ac, use_cache=True).last_hidden_state
            ),
            past_key_values=bc,
            use_cache=True,
        ).last_hidden_state
    else:
        h = full(ids, bc)
    for n in range(limit):
        token = int(head(h[:, -1:]).argmax())
        if pattern and token == bt.eos_token_id:
            stop = "eos"
            break
        out.append(token)
        if pattern and (n + 1) % 8 == 0:
            txt = bt.decode(out)
            _, mark = trim(txt, pattern)
            if NEXT.search(txt) or (mark and "\n" in txt[mark.end() :]):
                stop = "answer" if mark else "next_question"
                break
        if n + 1 == limit:
            break
        if relay:
            last = A(t([token]), past_key_values=ac, use_cache=True).last_hidden_state
            h = B(
                inputs_embeds=map_h(last), past_key_values=bc, use_cache=True
            ).last_hidden_state
        else:
            h = B(t([token]), past_key_values=bc, use_cache=True).last_hidden_state
    return out, stop


@torch.inference_mode()
def main():
    data = json.load(open("inputs.json"))
    f = _result_path
    seen = {
        (x["task"], x["index"])
        for l in (f.read_text().splitlines() if f.exists() else [])
        for x in [json.loads(l)]
    }
    with f.open("a", buffering=1) as stream:
        for task, lo, hi in (
            [("articles", 0, None)]
            + [(k, 0, 64) for k in data if k != "articles"]
            + [(k, 64, None) for k in data if k != "articles"]
        ):
            for n, row in enumerate(data[task][lo:hi], lo):
                if n % parts != shard or (task, n) in seen:
                    continue
                v = dict(task=task, index=n, step=ck["step"])
                if task in ("arc", "hella", "wino", "lambada"):
                    choices, gold = row
                    scores = []
                    for ctx, cont in choices:
                        pref = prefix_ids(ctx)
                        start = len(pref)
                        ids = pref + bt.encode(cont, add_special_tokens=False)
                        logits = head(full(ids)[:, start - 1 : -1]).float()[0]
                        targets = t(ids[start:])[0]
                        exact = logits.argmax(-1).equal(targets)
                        sc = (
                            logits.log_softmax(-1)
                            .gather(-1, targets[:, None])
                            .sum()
                            .item()
                        )
                        scores.append(
                            sc / len(cont.strip()) if task in ("hella", "arc") else sc
                        )
                    pred = max(range(len(scores)), key=scores.__getitem__)
                    v.update(
                        gold=gold,
                        pred=pred,
                        correct=exact if task == "lambada" else pred == gold,
                    )
                elif task == "articles":
                    ids = article_ids(row["prompt"])
                    out, stop = gen(ids, 256, None)
                    v.update(
                        **row,
                        output=bt.decode(out),
                        tokens=out,
                        stop=stop,
                        first_eos=(
                            out.index(bt.eos_token_id)
                            if bt.eos_token_id in out
                            else None
                        ),
                    )
                else:
                    orig, question, gold, prompt, _ = row
                    pat = ANSWER if task in ("math500", "squad") else NUMBER
                    out, stop = gen(
                        prefix_ids(prompt),
                        {"math500": 512, "squad": 160}.get(task, 256),
                        pat,
                    )
                    text, mark = trim(bt.decode(out), pat)
                    pred = mark.group(1).strip() if mark else None
                    if task in ("math500", "squad"):
                        pred = complete_answer(task, text, pred)
                        if task == "math500":
                            correct = grade_math(gold, pred)
                        else:
                            correct, v["f1"] = squad_score(gold, pred)
                    else:
                        correct = pred is not None and Decimal(
                            pred.replace(",", "")
                        ) == Decimal(gold)
                    v.update(
                        orig=orig,
                        question=question,
                        gold=gold,
                        pred=pred,
                        correct=correct,
                        output=text,
                        stop=stop,
                    )
                stream.write(json.dumps(v, ensure_ascii=False) + "\n")


main()
