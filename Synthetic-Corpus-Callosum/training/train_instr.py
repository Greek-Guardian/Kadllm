"""Qwen Instruct relay with full chat prefill and held-out assistant-token KL."""

from pathlib import Path
import json, hashlib, random, time, math
import torch
import pyarrow.parquet as pq
from transformers import AutoModelForImageTextToText, AutoTokenizer
from cross_family_grid import layers
from base_kl import Bridge, kl
from heavy_relay_train import atomic_save

root = Path("instruct-relay")
assets = root / "assets"
names = ["Qwen3.5-2B", "Qwen3.5-0.8B"]


def tokenizer(n):
    return AutoTokenizer.from_pretrained(assets / n)


ta, tb = map(tokenizer, names)


def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()


assert ta.backend_tokenizer.to_str() == tb.backend_tokenizer.to_str()
assert ta.chat_template == tb.chat_template
print(
    "models",
    names,
    "tokenizer",
    digest(ta.backend_tokenizer.to_str()),
    "template",
    digest(ta.chat_template),
    flush=True,
)
system = "You are a helpful assistant."


def first_turn(messages):
    user = next((i for i, m in enumerate(messages) if m["role"] == "user"), None)
    if (
        user is None
        or user + 1 >= len(messages)
        or messages[user + 1]["role"] != "assistant"
    ):
        return
    prefix = messages[: user + 1]
    if not any(m["role"] == "system" for m in prefix):
        prefix = [dict(role="system", content=system), *prefix]
    return prefix, messages[user + 1]["content"]


def identity(prefix):
    return digest(" ".join(prefix[-1]["content"].casefold().split()))


def render(prefix, answer):
    text = tb.apply_chat_template(
        prefix, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tb.encode(text, add_special_tokens=False)
    assert ids
    remaining = 512 - len(ids)
    if remaining < 16:
        return
    tail = (tb.encode(answer, add_special_tokens=False) + [tb.eos_token_id])[:remaining]
    if len(tail) < 16:
        return
    # Include the final prefill position and fifteen teacher-forced answer positions.
    end = len(ids) + len(tail) - 2
    pos = [len(ids) - 1] + [len(ids) + (end - len(ids)) * i // 14 for i in range(15)]
    return ids + tail, pos


def turns(split):
    for f in sorted((root / "data").glob(split + "*.parquet")):
        for rb in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["messages"]):
            for messages in rb.column(0).to_pylist():
                pair = first_turn(messages)
                if pair:
                    yield pair


reserved = set()
held = []
for prefix, ans in turns("test_sft"):
    k = identity(prefix)
    if k in reserved:
        continue
    reserved.add(k)
    if len(held) < 96:
        row = render(prefix, ans)
        if row:
            held.append(row)
assert len(held) == 96
from relay_single_pass_data import protect, norm

protected, _, _ = protect()


def training():
    seen = set()
    for pre, ans in turns("train_sft"):
        k = identity(pre)
        if (
            k in reserved
            or k in seen
            or next(protected.iter(norm(pre[-1]["content"])), None) is not None
            or next(protected.iter(norm(ans)), None) is not None
        ):
            continue
        row = render(pre, ans)
        if row:
            seen.add(k)
            yield row


def load(n):
    model = (
        AutoModelForImageTextToText.from_pretrained(
            assets / n,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        )
        .eval()
        .requires_grad_(False)
    )
    return model.model.language_model, model.lm_head


A, unused = load(names[0])
del unused
B, head = load(names[1])
width = A.config.hidden_size
target = B.config.hidden_size


def tensors(rows):
    n = max(len(ids) for ids, _ in rows)
    ids = torch.tensor(
        [ids + [tb.eos_token_id] * (n - len(ids)) for ids, _ in rows], device="cuda"
    )
    pos = torch.tensor([pos for _, pos in rows], device="cuda")
    return ids, torch.arange(len(rows), device="cuda")[:, None], pos


def objective(rows, ca, cb, m):
    ids, r, p = tensors(rows)
    with torch.no_grad():
        with layers(A, 0, ca + 1, False):
            h = A(ids, use_cache=False).last_hidden_state
        teacher = head(B(ids, use_cache=False).last_hidden_state[r, p]).float()
    with layers(B, cb + 1, None):
        y = B(inputs_embeds=m(h), use_cache=False).last_hidden_state
    return kl(head(y[r, p]).float(), teacher)


def cuts(net):
    return [len(net.layers) * i // 4 - 1 for i in (1, 2, 3)]


torch.manual_seed(811)
stream = training()
fit = [next(stream) for _ in range(32)]


@torch.no_grad()
def grid():
    cache = []
    for ca in cuts(A):
        xs = []
        for row in fit:
            ids, r, p = tensors([row])
            with layers(A, 0, ca + 1, False):
                xs.append(
                    A(ids, use_cache=False)
                    .last_hidden_state[r, p]
                    .reshape(-1, width)
                    .float()
                )
        x = torch.cat(xs)
        xm = x.mean(0)
        x = x - xm
        for cb in cuts(B):
            ys = []
            for row in fit:
                ids, r, p = tensors([row])
                with layers(B, 0, cb + 1, False):
                    ys.append(
                        B(ids, use_cache=False)
                        .last_hidden_state[r, p]
                        .reshape(-1, target)
                        .float()
                    )
            y = torch.cat(ys)
            ym = y.mean(0)
            y = y - ym
            u, _, v = torch.linalg.svd(y.T @ x, full_matrices=False, driver="gesvd")
            m = Bridge(width, target).cuda()
            w = (u @ v) * (y.norm() / x.norm())
            m.linear.weight.copy_(w)
            m.linear.bias.copy_(ym - w @ xm)
            loss = (
                sum(
                    objective(held[i : i + 4], ca, cb, m).item()
                    for i in range(0, 32, 4)
                )
                / 8
            )
            print("grid", ca, cb, loss, flush=True)
            cache.append((loss, ca, cb, m))
    return min(cache, key=lambda z: z[0])


state = None
if (root / "latest.pt").exists():
    state = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
    assert state["models"] == names
    ca, cb = state["cuts"]
    m = Bridge(width, target).cuda()
    m.load_state_dict(state["bridge"])
else:
    _, ca, cb, m = grid()
print("chosen", ca, cb, flush=True)
opt = torch.optim.AdamW(
    [
        dict(params=[m.linear.weight], weight_decay=0.01),
        dict(params=[m.linear.bias], weight_decay=0.0),
    ],
    lr=0.0001,
    fused=True,
)
target_steps = 10000
batch = 8
start = 0
if state is not None:
    opt.load_state_dict(state["optim"])
    start = state["step"]
    for _ in range(start * batch):
        next(stream)
    print("resumed", start, flush=True)
for step in range(start + 1, target_steps + 1):
    lr = (
        1e-4 * step / 128
        if step <= 128
        else 1e-5
        + 4.5e-5 * (1 + math.cos(math.pi * (step - 128) / (target_steps - 128)))
    )
    for pg in opt.param_groups:
        pg["lr"] = lr
    rows = []
    for _ in range(batch):
        row = next(stream, None)
        if row is None:
            break
        rows.append(row)
    if not rows:
        break
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, len(rows), 2):
        micro = rows[i : i + 2]
        loss = objective(micro, ca, cb, m) * len(micro) / len(rows)
        loss.backward()
        total += loss.detach().item()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        m.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    if step <= 4 or step % 16 == 0:
        print("train", step, total, float(grad_norm), lr, flush=True)
    if step == 1 or step % 64 == 0 or step == target_steps:
        with torch.no_grad():
            val = (
                sum(
                    objective(held[i : i + 4], ca, cb, m).item()
                    for i in range(32, 96, 4)
                )
                / 16
            )
        print("val", step, val, flush=True)
        atomic_save(
            dict(
                step=step,
                bridge=m.state_dict(),
                optim=opt.state_dict(),
                models=names,
                cuts=(ca, cb),
                val=val,
            ),
            root / "latest.pt",
        )
