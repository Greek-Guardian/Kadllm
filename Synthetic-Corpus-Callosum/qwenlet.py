"""Single-prompt Qwen3-8B-Base → 4B-Base relay. Run from Synthetic-Corpus-Callosum/."""

import argparse
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from bridges import BRIDGES, load_bridge

DONOR = ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")
READER = ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539")


def split(donor, reader, cut=4):
    """Consume two Qwen3 models, keeping only blocks needed for decoding."""
    for model in (donor, reader.model):
        cfg = model.config
        if (
            cfg.model_type != "qwen3"
            or not 0 < cut < len(model.layers)
            or cfg.use_sliding_window
        ):
            raise ValueError("Expected full-attention Qwen3 with an interior cut")
        model.layers = model.layers[:cut] if model is donor else model.layers[cut:]
        cfg.num_hidden_layers = len(model.layers)
        cfg.layer_types = ["full_attention"] * len(model.layers)
        for i, layer in enumerate(model.layers):
            layer.self_attn.layer_idx = i
    donor.norm = torch.nn.Identity()
    return donor.eval(), reader.eval()


@torch.inference_mode()
def forward(donor, reader, bridge, ids, past=(None, None)):
    a = donor(input_ids=ids, past_key_values=past[0], use_cache=True)
    states = bridge(a.last_hidden_state.float()).to(reader.dtype)
    b = reader(
        inputs_embeds=states, past_key_values=past[1], use_cache=True, logits_to_keep=1
    )
    return b.logits[:, -1].float(), (a.past_key_values, b.past_key_values)


def load_pair(name_arg, models, device):
    device = torch.device(device)
    bridge = load_bridge(name_arg, device)
    sources = (DONOR, READER)
    if models:
        from pathlib import Path

        sources = [
            (str((Path(models) / name.split("/")[-1]).resolve(strict=True)), None)
            for name, _ in sources
        ]
    tok_a, tok_b = [
        AutoTokenizer.from_pretrained(name, revision=rev) for name, rev in sources
    ]
    if (
        tok_a.get_vocab() != tok_b.get_vocab()
        or tok_a.all_special_ids != tok_b.all_special_ids
    ):
        raise ValueError("Shared IDs could not be verified")
    kwargs = dict(dtype=torch.bfloat16, attn_implementation="sdpa")
    a = AutoModel.from_pretrained(sources[0][0], revision=sources[0][1], **kwargs)
    b = AutoModelForCausalLM.from_pretrained(
        sources[1][0], revision=sources[1][1], **kwargs
    )
    a, b = split(a, b)
    # Match the rank study: promote stored BF16 weights before execution.
    torch.set_float32_matmul_precision("highest")
    b.model.embed_tokens = None  # reader always receives inputs_embeds
    a.to(device=device, dtype=torch.float32)
    b.to(device=device, dtype=torch.float32)
    return a, b, bridge, tok_a, tok_b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Check eight fixed prompts against cold decoding",
    )
    parser.add_argument(
        "--models", help="Parent of local Qwen3-{8,4}B-Base directories"
    )
    parser.add_argument(
        "--bridge",
        choices=sorted(k for k in BRIDGES if k.startswith("qwenlet-")),
        default="qwenlet-r64",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-cache", action="store_true")
    opts = parser.parse_args()
    if bool(opts.prompt) == opts.smoke_test or opts.max_new_tokens < 1:
        parser.error("Choose one prompt or --smoke-test and a positive token budget")
    device = torch.device(opts.device)
    a, b, bridge, tok_a, tok_b = load_pair(opts.bridge, opts.models, device)
    prompts = [opts.prompt]
    if opts.smoke_test:
        prompts = [
            f"Question: What is the capital of {country}?\nAnswer:"
            for country in (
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
    for prompt in prompts:
        if opts.smoke_test:
            print(prompt, flush=True)
        decode(
            a,
            b,
            bridge,
            tok_a,
            tok_b,
            prompt,
            device,
            opts.max_new_tokens,
            opts.check_cache or opts.smoke_test,
        )


def decode(a, b, bridge, tok_a, tok_b, prompt, device, limit, check_cache):
    ids = tok_b.encode(prompt, add_special_tokens=False)
    if not ids or ids != tok_a.encode(prompt, add_special_tokens=False):
        raise ValueError("Incompatible prefill")
    prefix = torch.tensor([ids], device=device)
    chunk, past, generated = prefix, (None, None), []
    for step in range(limit):
        logits, past = forward(a, b, bridge, chunk, past)
        token = logits.argmax(-1).item()
        if check_cache and step < 8:
            cold, _ = forward(a, b, bridge, prefix)
            error = (
                (logits.log_softmax(-1) - cold.log_softmax(-1))[0, token].abs().item()
            )
            if cold.argmax(-1).item() != token or not error <= 0.08:
                raise RuntimeError(
                    f"Cache mismatch at step {step}, cached={token}, cold={cold.argmax(-1).item()}, logp error {error}"
                )
        if token == tok_b.eos_token_id:
            break
        generated.append(token)
        chunk = torch.tensor([[token]], device=device)
        prefix = torch.cat((prefix, chunk), dim=1)
    print(tok_b.decode(generated, skip_special_tokens=False))


if __name__ == "__main__":
    main()
