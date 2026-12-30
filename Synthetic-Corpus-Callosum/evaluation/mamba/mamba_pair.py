from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.nn.functional import linear


def load(name):
    path = Path("cross-family-assets") / name
    model = (
        AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    model.requires_grad_(False)
    return (
        model.base_model,
        model.get_output_embeddings(),
        AutoTokenizer.from_pretrained(path),
    )


def is_mamba(stack):
    return stack.config.model_type == "mamba"


def cut(stack, start, stop, donor=False):
    stack.layers = stack.layers[start:stop]
    stack.config.num_hidden_layers = len(stack.layers)
    for index, block in enumerate(stack.layers):
        for module in block.modules():
            if hasattr(module, "layer_idx"):
                module.layer_idx = index
    if donor:
        setattr(
            stack,
            "norm_f" if is_mamba(stack) else "final_layer_norm",
            torch.nn.Identity(),
        )


def forward(stack, inp, cache=None, cached=False):
    kwargs = {
        "input_ids" if inp.ndim == 2 else "inputs_embeds": inp,
        "use_cache": cached,
    }
    field = "cache_params" if is_mamba(stack) else "past_key_values"
    kwargs[field] = cache
    result = stack(**kwargs)
    return result.last_hidden_state, getattr(result, field, None)


class Pair:
    def __init__(self, key, relay):
        ck = torch.load(key + ".pt", map_location="cpu", weights_only=True)
        assert ck["step"] == 10000
        self.step = ck["step"]
        a, b = ck["config"]["models"]
        self.B, self.head, self.bt = load(b)
        self.relay = relay
        if relay:
            self.A, _, at = load(a)
            assert at.get_vocab() == self.bt.get_vocab()
            self.special = set(at.all_special_ids) | set(self.bt.all_special_ids)
            i, j = ck["config"]["cuts"]
            cut(self.A, 0, i + 1, donor=True)
            cut(self.B, j + 1, None)
            self.w = ck["bridge"]["linear.weight"].float().cuda()
            self.bias = ck["bridge"]["linear.bias"].float().cuda()
        self.valid_ids = torch.tensor(
            sorted(self.bt.get_vocab().values()), device="cuda"
        )
        self.invalid = torch.ones(
            self.head.weight.shape[0], dtype=torch.bool, device="cuda"
        )
        self.invalid[self.valid_ids] = False

    def run(self, ids, caches=(None, None), cached=False):
        inp = torch.tensor([ids], device="cuda")
        ca, cb = caches
        if self.relay:
            h, ca = forward(self.A, inp, ca, cached)
            dtype = (
                torch.float32
                if is_mamba(self.B) and self.B.config.residual_in_fp32
                else self.head.weight.dtype
            )
            inp = linear(h.float(), self.w, self.bias).to(dtype)
        h, cb = forward(self.B, inp, cb, cached)
        return h.to(self.head.weight.dtype), (ca, cb)
