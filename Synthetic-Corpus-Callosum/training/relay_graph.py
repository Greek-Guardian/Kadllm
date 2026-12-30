"""Inference for A's lower blocks, the bridge, and B's upper blocks."""

from contextlib import contextmanager

import torch
from torch import nn
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def flash_decode(
    module, query, key, value, attention_mask, *, scaling, relay_lengths, **kwargs
):
    from flash_attn import flash_attn_with_kvcache

    output = flash_attn_with_kvcache(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        cache_seqlens=relay_lengths,
        softmax_scale=scaling,
    )
    return output, None


def narrow_sdpa(
    module, query, key, value, attention_mask, *, relay_end, relay_contiguous, **kwargs
):
    key, value = key[:, :, :relay_end], value[:, :, :relay_end]
    if relay_contiguous:
        key, value = key.contiguous(), value.contiguous()
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


class RelayDecoder(nn.Module):
    def __init__(self, a, b, bridge):
        super().__init__()
        self.embedding = a.model.embed_tokens
        self.lower = a.model.layers[:4]
        self.upper = b.model.layers[4:]
        self.rotary_a = a.model.rotary_emb
        self.rotary_b = b.model.rotary_emb
        self.bridge = bridge
        self.norm = b.model.norm
        self.head = b.lm_head
        self.config_a = a.config
        self.config_b = b.config

    def hidden(
        self, ids, positions, cache_a=None, cache_b=None, mask=None, **attention
    ):
        h = self.embedding(ids)
        rotary = self.rotary_a(h, positions)
        for block in self.lower:
            h = block(
                h,
                attention_mask=mask,
                position_ids=positions,
                position_embeddings=rotary,
                past_key_values=cache_a,
                **attention,
            )
        h = self.bridge(h)
        rotary = self.rotary_b(h, positions)
        for block in self.upper:
            h = block(
                h,
                attention_mask=mask,
                position_ids=positions,
                position_embeddings=rotary,
                past_key_values=cache_b,
                **attention,
            )
        return self.norm(h)

    def forward(self, ids, positions, cache_a=None, cache_b=None, **attention):
        return self.head(
            self.hidden(ids, positions, cache_a, cache_b, **attention)[:, -1:]
        )

    @contextmanager
    def attention_backend(self, backend):
        configs = (self.config_a, self.config_b)
        implementations = [config._attn_implementation for config in configs]
        try:
            for config in configs:
                config._attn_implementation = backend
            yield
        finally:
            for config, implementation in zip(configs, implementations):
                config._attn_implementation = implementation

    def session(self, ids, steps, mode):
        return DecodeSession(self, ids, steps, mode)

    @torch.inference_mode()
    def generate(self, ids, steps, mode="static_view"):
        session = self.session(ids, steps, mode)
        output = torch.empty((ids.shape[0], steps), dtype=ids.dtype, device=ids.device)
        output[:, :1] = token = session.first.argmax(-1)
        for j in range(1, steps):
            token = session.advance(token).argmax(-1)
            output[:, j : j + 1] = token
        return output


class DecodeSession:
    def __init__(self, model, ids, steps, mode):
        self.model = model
        self.mode = mode
        self.end = ids.shape[1]
        self.capacity = self.end + max(steps, 2)
        self.keys = torch.arange(self.capacity, device=ids.device)
        self.position = self.keys[self.end : self.end + 1].clone()[None, :]
        configs = (model.config_a, model.config_b)
        self.caches = [DynamicCache(config=c) for c in configs]
        self.first = model(ids, self.keys[None, : self.end], *self.caches)
        self.backend = {
            "dynamic": "sdpa",
            "static_narrow": "relay_narrow_sdpa",
            "static_view": "relay_narrow_sdpa",
            "static_mask": "sdpa",
            "flash_dynamic": "relay_flash_decode",
            "flash_static": "relay_flash_decode",
            "flash_poison": "relay_flash_decode",
            "flash_graph": "relay_flash_decode",
        }[mode]
        ALL_ATTENTION_FUNCTIONS.register("relay_flash_decode", flash_decode)
        ALL_ATTENTION_FUNCTIONS.register("relay_narrow_sdpa", narrow_sdpa)
        if mode not in ("dynamic", "flash_dynamic"):
            caches = [
                StaticCache(config=c, max_cache_len=self.capacity) for c in configs
            ]
            for source, dest in zip(self.caches, caches):
                for i, layer in enumerate(source.layers):
                    if layer.is_initialized:
                        dest.update(layer.keys, layer.values, i)
            self.caches = caches
        if mode == "flash_poison":
            for cache in self.caches:
                for layer in cache.layers:
                    if layer.is_initialized:
                        layer.keys[:, :, self.end :].fill_(32)
                        layer.values[:, :, self.end :].fill_(32)
        self.graph = None
        if mode == "flash_graph" and steps > 1:
            self.input = self.first.argmax(-1)
            self.capture()

    def step(self, token):
        options = {}
        if self.backend == "relay_flash_decode":
            options["relay_lengths"] = (
                (self.position.flatten() + 1)
                .to(torch.int32)
                .expand(token.shape[0])
                .contiguous()
            )
        if self.backend == "relay_narrow_sdpa":
            options["relay_end"] = self.end + 1
            options["relay_contiguous"] = self.mode == "static_narrow"
        if self.mode == "static_mask":
            options["mask"] = (self.keys <= self.position[:, :, None]).unsqueeze(1)
        logits = self.model(token, self.position, *self.caches, **options)
        self.position.add_(1)
        return logits

    def capture(self):
        device = self.input.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with self.model.attention_backend(self.backend):
            with torch.cuda.stream(stream):
                self.step(self.input)
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.step(self.input)
        for cache in self.caches:
            for layer in cache.layers:
                if layer.is_initialized:
                    layer.cumulative_length.fill_(self.end)
        self.position.fill_(self.end)

    def advance(self, token):
        if self.graph is None:
            with self.model.attention_backend(self.backend):
                result = self.step(token)
        else:
            self.input.copy_(token)
            self.graph.replay()
            result = self.output
        self.end += 1
        return result


class ExactGraphDecoder:
    """Reusable decode graphs with one fixed SDPA key length per position.

    Calls must be sequential because they share the graph pool and KV storage.
    Changing the batch shape, prompt length or maximum horizon requires recapture.
    """

    @torch.inference_mode()
    def __init__(self, model, example, steps):
        self.model = model
        self.shape = example.shape
        self.steps = steps
        self.session = session = model.session(example, steps, "static_view")
        self.token = session.first.argmax(-1)
        self.graphs = []
        initial_length = self.shape[1]
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=example.device)
        stream.wait_stream(torch.cuda.current_stream(example.device))
        with model.attention_backend(session.backend):
            with torch.cuda.stream(stream):
                session.step(self.token)
            torch.cuda.current_stream(example.device).wait_stream(stream)
            for j in range(1, steps):
                session.end = initial_length + j - 1
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    self.token.copy_(session.step(self.token).argmax(-1))
                self.graphs.append(graph)

    @torch.inference_mode()
    def generate(self, ids, steps):
        if ids.shape != self.shape or not 1 <= steps <= self.steps:
            raise ValueError("Inputs must match the captured batch and prompt shapes")
        session = self.session
        prompt = self.shape[1]
        fresh = [
            DynamicCache(config=c) for c in (self.model.config_a, self.model.config_b)
        ]
        self.token.copy_(
            self.model(ids, session.keys[None, :prompt], *fresh).argmax(-1)
        )
        for source, dest in zip(fresh, session.caches):
            for left, right in zip(source.layers, dest.layers):
                if left.is_initialized:
                    right.keys[:, :, :prompt].copy_(left.keys)
                    right.values[:, :, :prompt].copy_(left.values)
                    right.cumulative_length.fill_(prompt)
        session.position.fill_(prompt)
        output = torch.empty((ids.shape[0], steps), dtype=ids.dtype, device=ids.device)
        output[:, :1] = self.token
        for j, graph in enumerate(self.graphs[: steps - 1], 1):
            graph.replay()
            output[:, j : j + 1] = self.token
        return output
