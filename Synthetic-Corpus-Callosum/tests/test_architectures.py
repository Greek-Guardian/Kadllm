"""Architecture boundaries against native decoder outputs, without downloads."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import torch
from torch import nn
import transformers as hf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layer_relay.architectures import core, output_head, segment
from layer_relay.engine import FrozenPair
from layer_relay.inference import RelayDecoder
from test_relay_inference import tokenizer
from layer_relay.alignment import Aligner


class AdapterTests(unittest.TestCase):
    def setUp(self):
        prev = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prev)
        torch.manual_seed(119)
        self.tok = tokenizer()
        self.cfg = dict(
            vocab_size=len(self.tok),
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            eos_token_id=self.tok.eos_token_id,
            head_dim=16,
        )

    def verify(self, model):
        model.eval().requires_grad_(False)
        ids = torch.tensor([[10, 41, 75, 89, 143]])
        base = core(model, 2)
        a, b = segment(base, 0, 2), segment(base, 2, None)
        h = a(input_ids=ids, use_cache=False).last_hidden_state
        z = b(inputs_embeds=h, use_cache=False).last_hidden_state
        native = model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(output_head(model)(z), native, atol=0, rtol=0)
        bridge = nn.Linear(32, 32)
        pair = FrozenPair(model, model, 2, 2).to("cpu")
        with self.assertRaisesRegex(ValueError, "shared backbone"):
            pair.to("cpu", "meta")
        positions = (0, 1, 4)
        target = native[:, positions, :].float().log_softmax(-1)
        answer = output_head(model)(
            b(inputs_embeds=bridge(h), use_cache=False).last_hidden_state
        )
        loss = nn.functional.kl_div(
            answer[:, positions, :].float().log_softmax(-1),
            target,
            log_target=True,
            reduction="sum",
        ) / len(positions)
        loss.backward()
        ref = bridge.weight.grad.clone()
        bridge.zero_grad()
        value = pair.backward(
            ids, ids, torch.arange(ids.numel())[None], [bridge], 2, positions=positions
        )[0]
        self.assertAlmostEqual(value, loss.item(), places=5)
        torch.testing.assert_close(bridge.weight.grad, ref, atol=1e-6, rtol=1e-5)
        align = Aligner(self.tok, self.tok)
        nn.init.eye_(bridge.weight)
        nn.init.zeros_(bridge.bias)
        decoder = RelayDecoder(model, model, bridge, align, 2, 2)
        out = decoder.generate(ids[0].tolist(), max_new_tokens=5)
        self.assertEqual(out["trace"][0]["token"], native[0, -1].argmax().item())
        self.assertTrue(all(t["logp_error"] < 0.08 for t in out["trace"]))

    def test_qwen2(self):
        self.verify(hf.Qwen2ForCausalLM(hf.Qwen2Config(**self.cfg)))

    @unittest.skipUnless(hasattr(hf, "Gemma4TextConfig"), "Requires Gemma 4 support")
    def test_gemma4(self):
        cfg = hf.Gemma4TextConfig(
            **self.cfg,
            sliding_window=4,
            global_head_dim=16,
            hidden_size_per_layer_input=0,
            final_logit_softcapping=2.0,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        self.verify(hf.Gemma4ForCausalLM(cfg))

    @unittest.skipUnless(hasattr(hf, "Qwen3_5TextConfig"), "Requires Qwen3.5 support")
    def test_qwen35(self):
        cfg = hf.Qwen3_5TextConfig(
            **self.cfg,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            layer_types=[
                "full_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
            },
        )
        self.verify(hf.Qwen3_5ForCausalLM(cfg))

    def test_muse_head(self):
        model = Mock(lm_head=nn.Linear(32, 64))
        model.config.text_config.model_type = "muse_glimmer_text"
        model.config.text_config.output_multiplier = 0.2
        model.config.text_config.final_logit_softcapping = 2.0
        states = torch.randn(4, 32)
        result = output_head(model)(states)
        expected = 2.0 * torch.tanh((model.lm_head(states) * 0.2) / 2.0)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
