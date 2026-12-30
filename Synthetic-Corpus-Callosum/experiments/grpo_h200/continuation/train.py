"""On-policy GRPO for a frozen cross-tokenizer relay and one trainable affine map."""

import argparse
import codecs
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    DynamicCache,
)
from arch_helpers import branch_forward
from common_endpoints import Alignment
from fast_plan import accelerate
from scoring import ANSWER, NEXT, complete_answer, grade_math, squad_score, trim


def read_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return yaml.safe_load(Path(parser.parse_args().config).read_text())


def load_model(root, name, receiver):
    cls = AutoModelForImageTextToText if receiver else AutoModelForCausalLM
    model = cls.from_pretrained(
        root / name, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    stack = model.model.language_model if receiver else model.model
    return stack, model.lm_head, AutoTokenizer.from_pretrained(root / name)


def cut(stack, start, end):
    stack.layers = stack.layers[start:end]
    if getattr(stack.config, "layer_types", None):
        stack.config.layer_types = stack.config.layer_types[start:end]
    stack.config.num_hidden_layers = len(stack.layers)
    for index, block in enumerate(stack.layers):
        for layer in block.modules():
            if hasattr(layer, "layer_idx"):
                layer.layer_idx = index


def repeat4(ids):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(set(grams)) / max(len(grams), 1) if grams else 0.0


def reward(row, ids, text):
    repetition = repeat4(ids)
    if row["task"] == "continue":
        # All trajectories have exactly the same length.
        return -repetition, False, False, repetition
    text, mark = trim(text, ANSWER)
    pred = complete_answer(row["task"], text, mark.group(1).strip() if mark else None)
    if row["task"] == "math500":
        correct = grade_math(row["gold"], pred)
        f1 = 0.0
    else:
        correct, f1 = squad_score(row["gold"], pred)
    score = float(correct) + 0.25 * f1 - 0.25 * repetition
    return score, correct, pred is not None, repetition


class Relay:
    def __init__(self, cfg, ck, device):
        self.dev = device
        self.temp = cfg["temperature"]
        root = Path(cfg["model_dir"])
        a, b = ck["config"]["models"]
        i, j = ck["config"]["cuts"]
        A, _, self.at = load_model(root, a, False)
        B, head, self.bt = load_model(root, b, True)
        cut(A, 0, i + 1)
        cut(B, j + 1, None)
        A.norm = torch.nn.Identity()
        self.A, self.B, self.head = [
            m.requires_grad_(False).eval().to(device) for m in (A, B, head)
        ]
        self.align = Alignment(self.at, self.bt)
        for spelling, idx in self.bt.get_added_vocab().items():
            if idx not in self.align.bbytes and idx not in self.bt.all_special_ids:
                assert (
                    self.bt.decode([idx], clean_up_tokenization_spaces=False)
                    == spelling
                )
                self.align.bbytes[idx] = spelling.encode()
        self.align.plan = accelerate(self.align)
        self.ref = torch.nn.Linear(
            A.config.hidden_size, B.config.hidden_size, device=device
        )
        self.ref.load_state_dict(
            {k.removeprefix("linear."): v for k, v in ck["bridge"].items()}, strict=True
        )
        self.ref.requires_grad_(False)
        self.bridge = torch.nn.Linear(
            A.config.hidden_size, B.config.hidden_size, device=device
        )
        self.bridge.load_state_dict(self.ref.state_dict())
        self.mask_cache = {}

    def mask(self, pending, eos_allowed):
        # UTF-8 validator states are keyed by the allowed continuation range and remaining length.
        if pending:
            first = pending[0]
            full_len = 2 if first < 224 else 3 if first < 240 else 4
            state = (
                full_len - len(pending),
                first if len(pending) == 1 and first in (224, 237, 240, 244) else None,
            )
        else:
            state = (0, None)
        key = (state, eos_allowed)
        if key not in self.mask_cache:
            valid = []
            for i, spelling in self.align.bbytes.items():
                try:
                    codecs.utf_8_decode(pending + spelling, "strict", False)
                except UnicodeDecodeError:
                    continue
                valid.append(i)
            if eos_allowed and not pending:
                valid.append(self.bt.eos_token_id)
            mask = torch.zeros(self.head.weight.shape[0], dtype=torch.bool)
            mask[valid] = True
            self.mask_cache[key] = mask.to(self.dev)
        return self.mask_cache[key]

    def tensor(self, ids):
        return torch.tensor([ids], device=self.dev)

    def mapped(self, x, bridge):
        return bridge(x.float()).to(x.dtype)

    @torch.no_grad()
    def sample(self, ids, row, limit):
        p = self.align.plan(ids)
        donor = branch_forward(self.A, [p])[:, p.at_b]
        features = [donor]
        bc = DynamicCache(config=self.B.config)
        ac = DynamicCache(config=self.A.config)
        z = self.B(
            inputs_embeds=self.mapped(donor, self.bridge),
            past_key_values=bc,
            use_cache=True,
        ).last_hidden_state
        raw = b"".join(self.align.bbytes[t] for t in ids)
        prev = self.align.encode_prefix(raw)
        last = self.A(
            self.tensor(prev), past_key_values=ac, use_cache=True
        ).last_hidden_state[:, -1:]
        pending = b""
        tokens, masks, sampled_logps = [], [], []
        eos_allowed = row["task"] != "continue"
        for n in range(limit):
            mask = self.mask(pending, eos_allowed)
            logits = (
                self.head(z[:, -1:])
                .float()
                .flatten()
                .div_(self.temp)
                .masked_fill_(~mask, -torch.inf)
            )
            logp = logits.log_softmax(-1)
            token = int(logp.argmax()) if getattr(self, "greedy", False) else int(torch.multinomial(logp.exp(), 1))
            tokens.append(token)
            masks.append(mask)
            sampled_logps.append(logp[token])
            if token == self.bt.eos_token_id or n + 1 == limit:
                break
            if eos_allowed and row["task"] != "long_write" and len(tokens) % 8 == 0:
                txt = self.bt.decode(tokens)
                _, mark = trim(txt, ANSWER)
                if NEXT.search(txt) or (mark and "\n" in txt[mark.end() :]):
                    break
            piece = self.align.bbytes[token]
            joined = pending + piece
            _, consumed = codecs.utf_8_decode(joined, "strict", False)
            pending = joined[consumed:]
            raw += piece
            nxt = self.align.encode_prefix(raw)
            k = 0
            while k < min(len(prev), len(nxt)) and prev[k] == nxt[k]:
                k += 1
            if k < len(prev):
                k = min(k, len(nxt) - 1)
                ac.crop(k)
            if k < len(nxt):
                last = self.A(
                    self.tensor(nxt[k:]), past_key_values=ac, use_cache=True
                ).last_hidden_state[:, -1:]
            prev = nxt
            features.append(last)
            z = self.B(
                inputs_embeds=self.mapped(last, self.bridge),
                past_key_values=bc,
                use_cache=True,
            ).last_hidden_state
        return (
            torch.cat(features, 1),
            tokens,
            torch.stack(masks),
            torch.stack(sampled_logps),
        )

    def verified_answer_loss(self, row):
        # Only verified training answer content is a supervised target. The delimiter is context.
        gold = row["gold"]
        if isinstance(gold, list):
            gold = min((g for g in gold if g.strip()), key=len, default="")
        if not gold:
            return None
        prefix = self.bt.encode(row["prompt"] + "\n####", add_special_tokens=False)
        target = self.bt.encode(" " + gold.strip(), add_special_tokens=False)
        if not 0 < len(target) <= 96:
            return None
        return self.target_loss(prefix, target)

    def worked_solution_loss(self, row, budget):
        from process_reward import reference_reasoning

        work = reference_reasoning(row["reference_work"])
        if not work:
            return None
        prefix = self.bt.encode(row["prompt"], add_special_tokens=False)
        target = self.bt.encode(
            " " + work + "\n#### " + row["gold"], add_special_tokens=False
        )
        # Long solutions supervise a true prefix, with no synthetic premature ending.
        return self.target_loss(prefix, target[:budget])

    def target_loss(self, prefix, target):
        if not target or any(t not in self.align.bbytes for t in prefix + target):
            return None
        with torch.no_grad():
            plan = self.align.plan(prefix + target[:-1])
            donor = branch_forward(self.A, [plan])[:, plan.at_b]
        h = self.B(
            inputs_embeds=self.mapped(donor, self.bridge), use_cache=False
        ).last_hidden_state
        logits = self.head(h[0, -len(target) :]).float()
        return torch.nn.functional.cross_entropy(logits, self.tensor(target)[0])

    def replay(self, trajectory, bridge):
        h, tokens, masks, _ = trajectory
        z = self.B(
            inputs_embeds=self.mapped(h, bridge), use_cache=False
        ).last_hidden_state
        logits = (
            self.head(z[0, -len(tokens) :])
            .float()
            .div_(self.temp)
            .masked_fill_(~masks, -torch.inf)
        )
        return logits.log_softmax(-1).gather(1, self.tensor(tokens).T).flatten()


def main():
    cfg = read_config()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    torch.manual_seed(cfg["seed"] + rank)
    ck = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True)
    assert ck["step"] == cfg.get("expected_parent", 46400)
    model = Relay(cfg, ck, dev)
    if cfg.get("reference_checkpoint"):
        reference = torch.load(
            cfg["reference_checkpoint"], map_location="cpu", weights_only=True
        )
        assert reference["step"] == cfg.get("expected_reference", 46400)
        model.ref.load_state_dict(
            {k.removeprefix("linear."): v for k, v in reference["bridge"].items()},
            strict=True,
        )
    out = Path(cfg["output"])
    out.mkdir(exist_ok=True)
    opt = torch.optim.AdamW(
        [
            dict(params=[model.bridge.weight], weight_decay=cfg["matrix_decay"]),
            dict(params=[model.bridge.bias], weight_decay=cfg["bias_decay"]),
        ],
        lr=cfg["learning_rate"],
    )
    if cfg.get("resume_optimizer"):
        opt.load_state_dict(ck["optimizer"])
        assert [g["lr"] for g in opt.param_groups] == [cfg["learning_rate"]] * 2
        assert [g["weight_decay"] for g in opt.param_groups] == [
            cfg["matrix_decay"],
            cfg["bias_decay"],
        ]
    rows = {t: [] for t in cfg["limit"]}
    for line in Path(cfg["train"]).read_text().splitlines():
        r = json.loads(line)
        if (
            cfg.get("reward_version") == "grounded"
            and r["task"] == "squad"
            and int(r["id"][:8], 16) % 2 == 0
        ):
            # An invented, train-only worked example demonstrates the answer delimiter.
            # Half of all reading prompts retain the original zero-shot evaluation protocol.
            r["prompt"] = r["prompt"].replace(
                "Passage:",
                "Passage: Mira left her notebook in the green drawer.\nQuestion: Where did Mira leave her notebook?\nSolution: The passage says she left it in the green drawer.\n#### the green drawer\n\nPassage:",
                1,
            )
        if r["task"] not in rows:
            continue
        ids = model.bt.encode(r["prompt"], add_special_tokens=False)
        if 0 < len(ids) <= cfg.get("prompt_limits", {}).get(
            r["task"], cfg["max_prompt"]
        ) and all(i in model.align.bbytes for i in ids):
            rows[r["task"]].append((r, ids))
    seq = [
        "squad",
        "math500",
        "continue",
        "squad",
        "math500",
        "continue",
        "squad",
        "math500",
    ]
    seq = cfg.get("task_sequence", seq)
    used = {t: 0 for t in rows}
    for task in rows:
        needed = sum(
            seq[((step - 1) * world + r + step - 1) % len(seq)] == task
            for step in range(1, cfg["steps"] + 1)
            for r in range(world)
        )
        if len(rows[task]) < needed:
            raise ValueError(
                f"{task}: {len(rows[task])} eligible prompts for {needed} planned"
            )
    if cfg.get("reward_version") == "grounded":
        from grounded_reward import score as grounded_score
    print(
        json.dumps(
            dict(
                rank=rank,
                step=0,
                parent=ck["step"],
                gpu=torch.cuda.get_device_name(dev),
                rows={k: len(v) for k, v in rows.items()},
                weight_decay=[g["weight_decay"] for g in opt.param_groups],
                lr=opt.param_groups[0]["lr"],
            )
        ),
        flush=True,
    )
    cumulative_seconds = 0.0
    clock_budget = cfg.get("clock_budget_seconds")
    instrument = bool(cfg.get("measure_budget"))
    with (out / f"rank-{rank}.jsonl").open("x", buffering=1) as log:
        for step in range(1, cfg["steps"] + 1):
            start = time.monotonic()
            if instrument:
                torch.cuda.reset_peak_memory_stats(dev)
            batch = []
            for r in range(world):
                task = seq[((step - 1) * world + r + step - 1) % len(seq)]
                idx = used[task]
                used[task] += 1
                if idx >= len(rows[task]):
                    raise ValueError(f"Insufficient unique train prompts for {task}")
                if r == rank:
                    row, ids = rows[task][idx]
            for _ in range(cfg["group_size"]):
                traj = model.sample(ids, row, cfg["limit"][row["task"]])
                text = model.bt.decode(traj[1], skip_special_tokens=True)
                if row["task"] in ("long_qa", "long_write"):
                    from rewards import score as long_score

                    result = long_score(row, traj[1], text, repeat4(traj[1]))
                elif cfg.get("reward_version") == "grounded":
                    result = grounded_score(row, traj[1], text, repeat4(traj[1]))
                else:
                    result = reward(row, traj[1], text)
                if cfg.get("math_work_tokens") and row["task"] == "math500":
                    from process_reward import adjust_math_reward

                    result = adjust_math_reward(row, text, result)
                batch.append((traj, result, text))
            costs = [0.0] * len(batch)
            fallback = False
            if cfg.get("collapse_penalty") and row["task"] not in (
                "long_qa",
                "long_write",
            ):
                from grounded_reward import group_penalties

                costs, fallback = group_penalties(
                    row["task"], batch, cfg["collapse_penalty"]
                )
            rewards = torch.tensor(
                [item[1][0] - cost for item, cost in zip(batch, costs)], device=dev
            )
            adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)
            # When no candidate has verified partial content, do not invent a preference from
            # small repetition/format differences between four uniformly failed candidates.
            if fallback and not any(item[1][0] > 0 for item in batch):
                adv.zero_()
            worked_fallback = bool(
                cfg.get("math_work_tokens")
                and row["task"] == "math500"
                and not any(item[1][1] for item in batch)
            )
            if worked_fallback:
                from process_reward import math_work

                if not any(math_work(row, item[2]) for item in batch):
                    adv.zero_()
            long_fallback = bool(
                row["task"] in ("long_qa", "long_write")
                and not any(item[1][1] for item in batch)
                and not any(item[1][0] > 0 for item in batch)
            )
            if long_fallback:
                adv.zero_()
            opt.zero_grad()
            kls, deviations = [], []
            for a, (trajectory, result, txt) in zip(adv, batch):
                with torch.no_grad():
                    reference = model.replay(trajectory, model.ref)
                current = model.replay(trajectory, model.bridge)
                old = trajectory[-1]
                ratio = (current - old).exp()
                surrogate = torch.minimum(
                    ratio * a,
                    ratio.clamp(1 - cfg["clip_epsilon"], 1 + cfg["clip_epsilon"]) * a,
                )
                delta = reference - current
                kl = delta.exp() - 1 - delta
                loss = (-surrogate + cfg["kl_beta"] * kl).mean() / len(batch)
                loss.backward()
                kls.append(float(kl.detach().mean()))
                deviations.append(float((current.detach() - old).abs().mean()))
            answer_ce = None
            if long_fallback:
                target = model.bt.encode(
                    " " + row["reference"], add_special_tokens=False
                )
                supervised = model.target_loss(
                    ids, target[: cfg["long_reference_tokens"]]
                )
                if supervised is not None:
                    (cfg["failed_group_answer_ce"] * supervised).backward()
                    answer_ce = float(supervised.detach())
            elif worked_fallback or fallback:
                supervised = (
                    model.worked_solution_loss(row, cfg["math_work_tokens"])
                    if worked_fallback
                    else model.verified_answer_loss(row)
                )
                if supervised is not None:
                    (cfg["failed_group_answer_ce"] * supervised).backward()
                    answer_ce = float(supervised.detach())
            for param in model.bridge.parameters():
                dist.all_reduce(param.grad)
                param.grad.div_(world)
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.bridge.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            opt.step()
            update = float((model.bridge.weight - model.ref.weight).detach().norm())
            assert update > 0
            elapsed = time.monotonic() - start
            if instrument:
                maximum = torch.tensor(elapsed, device=dev, dtype=torch.float64)
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
                cumulative_seconds += float(maximum)
            final_update = step == cfg["steps"] or bool(
                clock_budget
                and step >= cfg["min_clock_steps"]
                and cumulative_seconds >= clock_budget
            )
            record = dict(
                step=step,
                rank=rank,
                task=row["task"],
                id=row["id"],
                group_size=len(batch),
                grad=norm,
                failed_group=fallback,
                worked_fallback=worked_fallback,
                answer_ce=answer_ce,
                mean_collapse_penalty=sum(costs) / len(costs),
                mean_absolute_advantage=float(adv.abs().mean()),
                delta_weight=update,
                kl=sum(kls) / len(kls),
                sample_replay_logp_mae=sum(deviations) / len(deviations),
                seconds=time.monotonic() - start,
                rollouts=[
                    dict(
                        reward=res[0] - cost,
                        collapse_penalty=cost,
                        correct=res[1],
                        parsed=res[2],
                        repeat4=res[3],
                        length=len(traj[1]),
                        text=txt,
                    )
                    for (traj, res, txt), cost in zip(batch, costs)
                ],
            )
            if instrument:
                record.update(
                    prompt_tokens=len(ids),
                    peak_allocated_gib=torch.cuda.max_memory_allocated(dev) / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved(dev) / 2**30,
                    cumulative_seconds=cumulative_seconds,
                    long_fallback=long_fallback,
                )
            log.write(json.dumps(record) + "\n")
            if rank == 0:
                print(
                    json.dumps({k: v for k, v in record.items() if k != "rollouts"}),
                    flush=True,
                )
                if step == 1 or step % cfg["save_every"] == 0 or final_update:
                    dest = out / f"step-{step:04}.pt"
                    torch.save(
                        dict(
                            step=step,
                            parent_step=ck["step"],
                            config=ck["config"],
                            bridge={
                                "linear." + k: v.cpu()
                                for k, v in model.bridge.state_dict().items()
                            },
                            grpo=cfg,
                            optimizer=opt.state_dict(),
                        ),
                        dest.with_suffix(".part"),
                    )
                    os.replace(dest.with_suffix(".part"), dest)
                if final_update and instrument:
                    marker = out / "training_end.json"
                    marker.with_suffix(".partial").write_text(
                        json.dumps(
                            dict(
                                step=step,
                                cumulative_seconds=cumulative_seconds,
                                world_size=world,
                                reserved_gpu_seconds=cumulative_seconds * world,
                                clock_budget=clock_budget,
                            )
                        )
                    )
                    os.replace(marker.with_suffix(".partial"), marker)
            if final_update:
                break
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
