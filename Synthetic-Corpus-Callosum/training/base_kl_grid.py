"""Equal-budget layer sweep and paired 128/256-token closed-loop evaluation."""

import argparse

import torch

import base_kl as exp


@torch.no_grad()
def calibrate(a, b, ids, ac, bc):
    x = exp.lower(a, ids, ac)[:, ::4].flatten(0, 1).float().cpu()
    y = exp.lower(b, ids, bc)[:, ::4].flatten(0, 1).float().cpu()
    return exp.initialize(x, y)


@torch.no_grad()
def references(b, rows, tokenizer, steps):
    values = []
    for i in range(0, len(rows), 2):
        prompt = rows[i : i + 2, : exp.LENGTH]
        full = b.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            max_new_tokens=steps,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=None,
        )
        values.extend(full[:, prompt.shape[1] :].tolist())
    return values


@torch.no_grad()
def results(a, b, bridge, ac, bc, rows, native, tok, steps):
    for i in range(0, len(rows), 2):
        prompt = rows[i : i + 2, : exp.LENGTH]
        native_logits = b(
            prompt, use_cache=False, logits_to_keep=exp.TAIL
        ).logits.float()
        hybrid_logits = exp.split_logits(b, bridge(exp.lower(a, prompt, ac)), bc)
        continuation = exp.rollout(a, b, bridge, prompt, ac, bc, steps)
        for j, ids in enumerate(continuation.tolist()):
            exp.emit(
                "eval",
                name=f"{ac + 1}->{bc + 1}",
                index=i + j,
                kl=exp.kl(hybrid_logits[j : j + 1], native_logits[j : j + 1]).item(),
                agree=(hybrid_logits[j].argmax(-1) == native_logits[j].argmax(-1))
                .float()
                .mean()
                .item(),
                candidate=ids,
                native=native[i + j],
                prompt_tail=tok.decode(prompt[j, -48:]),
                text=tok.decode(ids),
                native_text=tok.decode(native[i + j]),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=int, required=True, choices=exp.A_GRID)
    p.add_argument("--updates", type=int, default=64)
    args = p.parse_args()
    torch.manual_seed(227)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    a, b, tok = exp.load_models()
    train = exp.documents(tok, "train", 144, 17)
    test = exp.documents(tok, "test", 16, 39)
    steps = 256
    native = references(b, test, tok, steps)
    exp.emit(
        "budget",
        a=args.a,
        updates=args.updates,
        sequences=len(test),
        context=exp.LENGTH,
        eval_steps=steps,
        weight_decay=0.0,
    )
    for bc in exp.B_GRID:
        bridge = calibrate(a, b, train[:8, : exp.LENGTH], args.a, bc)
        exp.emit("start_pair", a=args.a, b=bc)
        exp.fit_kl(a, b, bridge, train[8:], args.a, bc, args.updates, "teacher", 77)
        results(a, b, bridge, args.a, bc, test, native, tok, steps)


if __name__ == "__main__":
    main()
