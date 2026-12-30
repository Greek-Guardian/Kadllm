"""Frozen Qwen base-model bridge with full-vocabulary continuation KL."""

import copy
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from chat_alignment import ridge

A_GRID = (3, 9, 17)
B_GRID = (3, 9, 17)
LENGTH = 512
TAIL = 32
STEPS = 32


def emit(stage, **payload):
    print(
        "RESULT",
        json.dumps(dict(stage=stage, **payload), ensure_ascii=False),
        flush=True,
    )


def load_models():
    names = ("Qwen3-8B-Base", "Qwen3-4B-Base")
    toks = [AutoTokenizer.from_pretrained(name) for name in names]
    assert toks[0].get_vocab() == toks[1].get_vocab()
    models = [
        AutoModelForCausalLM.from_pretrained(
            name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        )
        .eval()
        .requires_grad_(False)
        for name in names
    ]
    for m in models:
        assert set(m.config.layer_types) == {"full_attention"}
    emit(
        "models",
        names=names,
        vocab=len(toks[0].get_vocab()),
        widths=[m.config.hidden_size for m in models],
        layers=[m.config.num_hidden_layers for m in models],
        kv_heads=[m.config.num_key_value_heads for m in models],
        head_dims=[m.config.head_dim for m in models],
    )
    return (*models, toks[0])


def documents(tokenizer, split, count, seed):
    lines = pq.read_table(f"wiki-{split}.parquet", columns=["text"])["text"].to_pylist()
    docs, section = [], []
    for line in lines:
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and s.count("=") == 2:
            if section:
                docs.append("".join(section))
            section = []
        section.append(line)
    docs.append("".join(section))
    rng = random.Random(seed)
    rng.shuffle(docs)
    rows = []
    for doc in docs:
        ids = tokenizer.encode(doc, add_special_tokens=False, verbose=False)
        if len(ids) >= LENGTH + 1:
            start = rng.randrange(len(ids) - LENGTH) if split == "train" else 0
            rows.append(ids[start : start + LENGTH + 1])
        if len(rows) == count:
            break
    assert len(rows) == count, (split, len(rows))
    return torch.tensor(rows, device="cuda")


def blocks(model, h, start, end, past=0, cache=None, collect=()):
    size = h.shape[1]
    pos = torch.arange(past, past + size, device=h.device)[None]
    rot = model.model.rotary_emb(h, pos)
    mask = None
    if past and size > 1:
        key = torch.arange(past + size, device=h.device)
        mask = h.new_zeros((1, 1, size, past + size))
        mask.masked_fill_(key > pos[0, :, None], torch.finfo(h.dtype).min)
    states = {}
    for i in range(start, end):
        h = model.model.layers[i](
            h,
            attention_mask=mask,
            position_ids=pos,
            position_embeddings=rot,
            past_key_values=cache,
        )
        if i in collect:
            states[i] = h
    return h, states


def logits(model, h):
    return model.lm_head(model.model.norm(h)).float()


def lower(model, ids, cut, past=0, cache=None):
    return blocks(model, model.model.embed_tokens(ids), 0, cut + 1, past, cache)[0]


class Bridge(nn.Module):
    def __init__(self, da, db, mlp=False):
        super().__init__()
        self.linear = nn.Linear(da, db)
        self.mlp = (
            nn.Sequential(nn.Linear(da, 768), nn.GELU(), nn.Linear(768, db))
            if mlp
            else None
        )
        if self.mlp is not None:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h):
        x = h.float()
        y = self.linear(x)
        if self.mlp is not None:
            y = y + self.mlp(x)
        return y.to(h.dtype)


def initialize(x, y):
    mapping = ridge(x, y)
    bridge = Bridge(x.shape[-1], y.shape[-1])
    bias = mapping(torch.zeros(1, x.shape[-1]))
    with torch.no_grad():
        bridge.linear.bias.copy_(bias[0])
        bridge.linear.weight.copy_((mapping(torch.eye(x.shape[-1])) - bias).T)
    return bridge.cuda()


def split_logits(b, mapped, cut, window=TAIL):
    h, _ = blocks(b, mapped, cut + 1, len(b.model.layers))
    return logits(b, h[:, -window:])


def kl(student, target):
    # Each row is the full next-token vocabulary distribution of native B.
    return F.kl_div(
        student.log_softmax(-1),
        target.log_softmax(-1),
        log_target=True,
        reduction="sum",
    ) / (target.shape[0] * target.shape[1])


@torch.no_grad()
def choose(a, b, fit_ids, val_ids):
    def gather(model, ids, cuts):
        _, hs = blocks(
            model, model.model.embed_tokens(ids), 0, max(cuts) + 1, collect=cuts
        )
        return hs

    ax, bx = gather(a, fit_ids, A_GRID), gather(b, fit_ids, B_GRID)
    va = gather(a, val_ids, A_GRID)
    target = b(val_ids, use_cache=False, logits_to_keep=TAIL).logits.float()
    best = None
    for i in A_GRID:
        for j in B_GRID:
            x = ax[i][:, ::4].flatten(0, 1).float().cpu()
            y = bx[j][:, ::4].flatten(0, 1).float().cpu()
            bridge = initialize(x, y)
            score = kl(split_logits(b, bridge(va[i]), j), target).item()
            emit("grid", a=i, b=j, kl=score, fit_tokens=len(x))
            if best is None or score < best[0]:
                best = score, i, j, bridge
    return best


@torch.no_grad()
def rollout(a, b, bridge, ids, ac, bc, steps):
    c_a, c_b = DynamicCache(config=a.config), DynamicCache(config=b.config)
    h = bridge(lower(a, ids, ac, cache=c_a))
    h, _ = blocks(b, h, bc + 1, len(b.model.layers), cache=c_b)
    generated = []
    t = ids.shape[1]
    for j in range(steps):
        token = logits(b, h[:, -1:]).argmax(-1)
        generated.append(token)
        h = bridge(lower(a, token, ac, t + j, c_a))
        h, _ = blocks(b, h, bc + 1, len(b.model.layers), t + j, c_b)
    assert c_a.get_seq_length(ac + 1) == 0
    assert c_b.get_seq_length(bc) == 0
    assert c_b.get_seq_length(bc + 1) == t + steps
    return torch.cat(generated, dim=1)


def fit_kl(a, b, bridge, rows, ac, bc, steps, mode, seed):
    opt = torch.optim.AdamW(bridge.parameters(), lr=6e-5, weight_decay=0.0)
    rng = random.Random(seed)
    for step in range(steps):
        idx = rng.sample(range(len(rows)), 2)
        ids = rows[idx, :LENGTH]
        if mode == "rollout":
            prompt = ids[:, :-16]
            generated = rollout(a, b, bridge, prompt, ac, bc, 16)
            ids = torch.cat((prompt, generated), 1)
        with torch.no_grad():
            h = lower(a, ids, ac)
            teacher = b(ids, use_cache=False, logits_to_keep=TAIL).logits.float()
        loss = kl(split_logits(b, bridge(h), bc), teacher)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        if step % 16 == 0 or step == steps - 1:
            emit("train", mode=mode, step=step, loss=loss.item())
    return bridge


@torch.no_grad()
def evaluate(a, b, bridge, ac, bc, rows, tokenizer, name):
    for i in range(0, len(rows), 2):
        ids = rows[i : i + 2, :LENGTH]
        teacher = b(ids, use_cache=False, logits_to_keep=TAIL).logits.float()
        student = split_logits(b, bridge(lower(a, ids, ac)), bc)
        prompt = ids[:, :-STEPS]
        candidate = rollout(a, b, bridge, prompt, ac, bc, STEPS)
        history = torch.cat((prompt, candidate[:, :-1]), dim=1)
        on_target = b(history, use_cache=False, logits_to_keep=STEPS).logits.float()
        on_student = split_logits(b, bridge(lower(a, history, ac)), bc, STEPS)
        native = b.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=STEPS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=None,
        )[:, prompt.shape[1] :]
        for j in range(len(ids)):
            emit(
                "eval",
                name=name,
                index=i + j,
                kl=kl(student[j : j + 1], teacher[j : j + 1]).item(),
                agree=(student[j].argmax(-1) == teacher[j].argmax(-1))
                .float()
                .mean()
                .item(),
                rollout_kl=kl(on_student[j : j + 1], on_target[j : j + 1]).item(),
                rollout_agree=(on_student[j].argmax(-1) == on_target[j].argmax(-1))
                .float()
                .mean()
                .item(),
                nll=F.cross_entropy(student[j], rows[i + j, -TAIL:]).item(),
                native_nll=F.cross_entropy(teacher[j], rows[i + j, -TAIL:]).item(),
                native=native[j].tolist(),
                candidate=candidate[j].tolist(),
                prompt_tail=tokenizer.decode(prompt[j, -48:]),
                text=tokenizer.decode(candidate[j]),
                native_text=tokenizer.decode(native[j]),
            )


def main():
    torch.manual_seed(227)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    a, b, tok = load_models()
    train = documents(tok, "train", 144, 17)
    val = documents(tok, "validation", 8, 28)
    test = documents(tok, "test", 16, 39)
    score, ac, bc, warm = choose(a, b, train[:8, :LENGTH], val[:, :LENGTH])
    emit(
        "selected",
        a=ac,
        b=bc,
        kl=score,
        sequence=LENGTH,
        tail=TAIL,
        count=[len(train), len(val), len(test)],
    )
    evaluate(a, b, warm, ac, bc, test, tok, "activation")
    for kind in ("linear", "mlp"):
        bridge = Bridge(
            a.config.hidden_size, b.config.hidden_size, kind == "mlp"
        ).cuda()
        bridge.linear.load_state_dict(warm.linear.state_dict())
        fit_kl(a, b, bridge, train[8:], ac, bc, 64, "teacher", 77)
        evaluate(a, b, bridge, ac, bc, test, tok, kind + "_teacher")
        extra = copy.deepcopy(bridge)
        fit_kl(a, b, extra, train[8:], ac, bc, 24, "teacher_more", 88)
        evaluate(a, b, extra, ac, bc, test, tok, kind + "_teacher_more")
        fit_kl(a, b, bridge, train[8:], ac, bc, 24, "rollout", 88)
        evaluate(a, b, bridge, ac, bc, test, tok, kind + "_rollout")
        torch.save(bridge.state_dict(), Path(f"base-kl-{kind}.pt"))


if __name__ == "__main__":
    main()
