import json, sys, time
from pathlib import Path
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)
from common_endpoints import Alignment
from arch_helpers import branch_forward, gather, layers

key = sys.argv[1]
root = Path("cross-family-assets")
ck = torch.load(key + ".pt", map_location="cpu", weights_only=True)
a, b = ck["config"]["models"]
i, j = ck["config"]["cuts"]


def load(name):
    cls = (
        AutoModelForImageTextToText if name.startswith("Qwen") else AutoModelForCausalLM
    )
    m = (
        cls.from_pretrained(
            root / name, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    stack = m.model.language_model if name.startswith("Qwen") else m.model
    return stack, m.lm_head, AutoTokenizer.from_pretrained(root / name)


A, unused, at = load(a)
A.layers = A.layers[: i + 1]
A.norm = torch.nn.Identity()
del unused
B, head, bt = load(b)
align = Alignment(at, bt)
W = ck["bridge"]["linear.weight"].cuda()
bias = ck["bridge"]["linear.bias"].cuda()


def ident(ids):
    return torch.tensor([ids], device="cuda")


def hidden(ids, relay):
    if not relay:
        return B(ident(ids), use_cache=False).last_hidden_state
    plan = align.plan(ids)
    x = branch_forward(A, [plan])[:, plan.at_b]
    h = torch.nn.functional.linear(x.float(), W, bias).to(x.dtype)
    with layers(B, j + 1, None):
        return B(inputs_embeds=h, use_cache=False).last_hidden_state


import torch.nn.functional as F

with torch.inference_mode(), open(key + "-diag.jsonl", "w", buffering=1) as dst:
    for n, row in enumerate(json.load(open("inputs.json"))["articles"]):
        ids = bt.encode(row["prompt"], add_special_tokens=False)
        p = align.plan(ids)
        sel = [k for _, k in p.pairs[-16:]]
        metrics = {}
        for mode in [False, True]:
            h = hidden(ids, mode)
            if mode:
                s = h
            else:
                t = h
        for name, idx in [
            ("common", sel),
            ("last16", list(range(len(ids) - 16, len(ids)))),
        ]:
            teacher = head(t[:, idx]).float().log_softmax(-1)
            student = head(s[:, idx]).float().log_softmax(-1)
            loss = F.kl_div(student, teacher, log_target=True, reduction="sum") / len(
                idx
            )
            metrics[name] = [
                loss.item(),
                (teacher.argmax(-1) == student.argmax(-1)).float().mean().item(),
            ]
        dst.write(json.dumps(dict(index=n, **metrics)) + "\n")
