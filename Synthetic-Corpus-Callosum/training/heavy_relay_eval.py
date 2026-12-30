"""Evaluate the heavy bridge at the independently selected checkpoint."""

import argparse
import time
from pathlib import Path

import torch

import base_kl as exp
from diverse_relay import Relay
from long_relay import raw, observed
from relay_graph import RelayDecoder


@torch.inference_mode()
def main(run, linear=False):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    a, b, tok = exp.load_models()
    state = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
    bridge = Relay("linear" if linear else "mlp", 1536).cuda().eval()
    bridge.load_state_dict(state["bridge"])
    if linear:
        sigma = torch.linalg.svdvals(bridge.linear.weight.float(), driver="gesvd")
        tolerance = (
            sigma[0] * max(bridge.linear.weight.shape) * torch.finfo(sigma.dtype).eps
        )
        exp.emit(
            "linear_rank",
            rank=int((sigma > tolerance).sum()),
            sigma_min=sigma[-1].item(),
            sigma_max=sigma[0].item(),
        )
    test = raw("test")
    reference = {
        r["index"]: r
        for r in observed(Path("long-eval-parent.log"))
        if r["stage"] == "eval"
    }
    previous = (
        {
            r["index"]: r
            for r in observed(Path("heavy-relay-eval.log"))
            if r["stage"] == "eval"
        }
        if linear
        else {}
    )
    assert len(reference) == len(test)
    assert not linear or len(previous) == len(test)
    exp.emit(
        "heavy_eval_setup", step=state["step"], val=state["mean"], articles=len(test)
    )
    decoder = RelayDecoder(a, b, bridge).eval()
    accelerated = linear
    for i in range(0, len(test), 10):
        rs = test[i : i + 10]
        ids = torch.tensor([r["ids"] for r in rs], device="cuda")
        teacher = b(ids, use_cache=False, logits_to_keep=16).logits.float()
        student = exp.split_logits(b, bridge(exp.lower(a, ids, 3)), 3, 16)
        if accelerated:
            try:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = decoder.generate(ids, 256, "static_view")
                torch.cuda.synchronize()
                decoder_sec = time.perf_counter() - start
                if i == 0:
                    start = time.perf_counter()
                    eager = exp.rollout(a, b, bridge, ids, 3, 3, 256)
                    torch.cuda.synchronize()
                    eager_sec = time.perf_counter() - start
                    accelerated = torch.equal(eager, out) and decoder_sec < eager_sec
                    exp.emit(
                        "decode_benchmark",
                        mode="static_view",
                        decoder_seconds=decoder_sec,
                        eager_seconds=eager_sec,
                        equal=torch.equal(eager, out),
                        enabled=accelerated,
                    )
                    if not accelerated:
                        out = eager
            except (ImportError, RuntimeError, ValueError) as error:
                accelerated = False
                exp.emit("decode_acceleration_unavailable", error=str(error))
                out = exp.rollout(a, b, bridge, ids, 3, 3, 256)
        else:
            out = exp.rollout(a, b, bridge, ids, 3, 3, 256)
        for j, r in enumerate(rs):
            old = reference[i + j]
            assert (r["source"], r["id"]) == (old["source"], old["article_id"])
            compare = {}
            if linear:
                prior = previous[i + j]
                assert (prior["source"], prior["article_id"]) == (r["source"], r["id"])
                compare = {"mlp_4096": prior["candidate"], "mlp_4096_kl": prior["kl"]}
            exp.emit(
                "eval",
                name="linear_10000" if linear else "heavy",
                index=i + j,
                source=r["source"],
                article_id=r["id"],
                candidate=out[j].tolist(),
                native=old["native"],
                baseline=old["candidate"],
                kl=exp.kl(student[j : j + 1], teacher[j : j + 1]).item(),
                agree=(student[j].argmax(-1) == teacher[j].argmax(-1))
                .float()
                .mean()
                .item(),
                text=tok.decode(out[j]),
                native_text=old["native_text"],
                prompt_tail=old["prompt_tail"],
                **compare,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="heavy-relay-w1536-v1")
    p.add_argument("--linear", action="store_true")
    args = p.parse_args()
    main(args.run, args.linear)
