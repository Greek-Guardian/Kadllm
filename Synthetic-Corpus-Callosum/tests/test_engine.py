"""Exercise real HF layers on random local weights. No network or checkpoints."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from layer_relay import engine
from layer_relay.engine import FrozenPair


def tiny(config, cls, hidden):
    cfg = config(
        vocab_size=41,
        hidden_size=hidden,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=3,
        intermediate_size=32,
        max_position_embeddings=32,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    return cls(cfg).eval()


def native_loss(a, b, batch, bridge):
    """Replace one block output in an unsplit forward. Materialize all vocab logits."""
    donor, reader, ends = batch
    with torch.no_grad():
        target = b(reader, use_cache=False).logits.float()
        x = a.model(donor, output_hidden_states=True, use_cache=False).hidden_states[1]
        x = x.gather(1, ends[..., None].expand(-1, -1, x.size(-1)))
    value = bridge(x)

    def patch_hidden(_module, _inputs, output):
        return (value, *output[1:]) if isinstance(output, tuple) else value

    hook = b.model.layers[1].register_forward_hook(patch_hidden)
    try:
        y = b(reader, use_cache=False).logits.float()
    finally:
        hook.remove()
    return (
        F.kl_div(
            y.log_softmax(-1), target.log_softmax(-1), reduction="sum", log_target=True
        )
        / reader.numel()
    )


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(99)
        self.a = tiny(LlamaConfig, LlamaForCausalLM, 24)
        self.b = tiny(Qwen3Config, Qwen3ForCausalLM, 16)
        self.batch = (
            torch.randint(41, (2, 9)),
            torch.randint(41, (2, 5)),
            torch.tensor([[1, 2, 4, 5, 8], [0, 2, 3, 6, 8]]),
        )

    def test_boundary_mask(self):
        pair = FrozenPair(self.a, self.b, 1, 2)
        bridge = nn.Linear(24, 16)
        a, b, ends = self.batch
        loss = pair.backward(a, b, ends, [bridge], 4, positions=3)
        grad = bridge.weight.grad.clone()
        other = b.clone()
        other[:, 3:] = (other[:, 3:] + 1) % 41
        bridge.zero_grad()
        self.assertEqual(loss, pair.backward(a, other, ends, [bridge], 4, positions=3))
        self.assertTrue(torch.equal(grad, bridge.weight.grad))
        self.assertNotEqual(loss, pair.backward(a, other, ends, [bridge], 4))

    def test_shared_full_vocab_vs_native(self):
        for a, b, recompute in [(self.a, self.b, False), (self.b, self.a, True)]:
            d, r = a.config.hidden_size, b.config.hidden_size
            pair = FrozenPair(a.model, b, 1, 2, checkpoint_suffix=recompute)
            bridges = [
                nn.Sequential(nn.Linear(d, k, bias=False), nn.Linear(k, r))
                for k in (3, 7)
            ]
            counts = []
            hooks = [
                m.register_forward_hook(lambda *_: counts.append(1))
                for m in (a.model.layers[0], b.model.layers[0])
            ]
            with torch.no_grad():
                snap = [p.clone() for p in b.parameters()]
            for scale in (0.25, 0.75):
                got = pair.backward(*self.batch, bridges, chunk_size=3, scale=scale)
            for h in hooks:
                h.remove()
            self.assertEqual(len(counts), 4)
            for actual, bridge in zip(got, bridges):
                loss = native_loss(a, b, self.batch, bridge)
                self.assertAlmostEqual(actual, loss.item(), places=6)
                refs = torch.autograd.grad(loss, list(bridge.parameters()))
                for p, ref in zip(bridge.parameters(), refs):
                    torch.testing.assert_close(p.grad, ref, atol=1e-7, rtol=1e-5)
            self.assertTrue(all(p.grad is None for m in (a, b) for p in m.parameters()))
            self.assertTrue(
                all(torch.equal(p, orig) for p, orig in zip(b.parameters(), snap))
            )
            self.assertEqual(len(b.model.layers), 3)

    def test_tuning_rejects_gradient_drift(self):
        was_strict = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, was_strict)
        torch.use_deterministic_algorithms(True)
        pair = FrozenPair(self.a, self.b, 1, 2)
        bridge = nn.Linear(24, 16)
        pair.backward(*self.batch, [bridge], 2)
        original = bridge.weight.grad.clone()
        real = engine._chunked_backward

        def perturb(head, student, teacher, chunk, projection, scale, graph=None):
            value = real(head, student, teacher, chunk, projection, scale)
            if projection == 4:
                bridge.weight.grad.add_(0.001)
            return value

        with patch.object(engine, "_chunked_backward", side_effect=perturb):
            report = pair.autotune(*self.batch, [bridge], 2, candidates=(4,))
        self.assertEqual(report["selected"], 2)
        self.assertIsNone(report["timings"][4])
        self.assertTrue(torch.equal(bridge.weight.grad, original))

    def test_graph_request_on_cpu_and_replay_failure(self):
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )
        torch.use_deterministic_algorithms(True)
        pair = FrozenPair(self.a, self.b, 1, 2)
        bridge = nn.Linear(24, 16)
        opt = torch.optim.AdamW(bridge.parameters())
        expected = pair.backward(*self.batch, [bridge], 3)
        saved = [p.grad for p in bridge.parameters()]
        with patch.object(engine, "_HeadGraph") as capture:
            result = pair.autotune(
                *self.batch, [bridge], 3, candidates=(), cuda_graph=True
            )
            capture.assert_not_called()
        self.assertEqual(result["graph_status"], "ineligible")
        self.assertFalse(opt.state)
        for param, grad in zip(bridge.parameters(), saved):
            self.assertIs(param.grad, grad)

        class FailedGraph:
            failed = False

            def replay(self, *args):
                raise RuntimeError("unsupported replay")

        opt.zero_grad(set_to_none=True)
        key = pair._key(*self.batch[:2], [bridge], 3)
        graph = pair._graphs[key] = FailedGraph()
        self.assertEqual(pair.backward(*self.batch, [bridge], 3), expected)
        self.assertTrue(graph.failed)
        for param, grad in zip(bridge.parameters(), saved):
            self.assertTrue(torch.equal(param.grad, grad))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_dynamic_inputs_scale_and_partial_tile(self):
        head = nn.Linear(16, 41, device="cuda").requires_grad_(False)
        graph = engine._HeadGraph(head, 2, 4)
        for scale in (0.25, 0.75):
            x = torch.randn(2, 5, 16, device="cuda", requires_grad=True)
            target = torch.randn_like(x)
            ref = engine._chunked_backward(head, x, target, 2, 4, scale)
            grad = x.grad
            x.grad = None
            got = engine._chunked_backward(head, x, target, 2, 4, scale, graph)
            self.assertFalse(graph.failed)
            self.assertTrue(torch.equal(ref, got))
            self.assertTrue(torch.equal(x.grad, grad))

    def test_invalid_endpoints(self):
        pair = FrozenPair(self.a, self.b, 1, 2)
        with self.assertRaises(ValueError):
            pair.backward(
                *self.batch[:2], torch.zeros_like(self.batch[2]), [nn.Linear(24, 16)], 3
            )


if __name__ == "__main__":
    unittest.main()
