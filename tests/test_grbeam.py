import itertools
import unittest
import torch
from kadllm import PrefillResult, grbeam_search


class TinyDecoder:
    table = torch.tensor([[1., 0., -2.], [0.4, 1.1, -1.], [0., 2., 3.]])

    def prefill(self, ids):
        self.prefix = ids.clone()
        return PrefillResult(self.table[ids[:, -1]], self.prefix)

    def decode(self, history, state):
        return self.table[history[:, :, -1]]


class BeamTest(unittest.TestCase):
    def test_all_paths(self):
        model = TinyDecoder()
        ids = torch.tensor([[0], [2]])
        result = grbeam_search(model, ids, [3, 9])
        logp = model.table.double().log_softmax(-1)
        for i, start in enumerate([0, 2]):
            expected = {(a, b): logp[start, a] + logp[a, b]
                        for a, b in itertools.product(range(3), repeat=2)}
            for pair, score in zip(result.tokens[i], result.scores[i]):
                self.assertAlmostEqual(score.item(), expected.pop(tuple(pair.tolist())).item(), places=5)
            self.assertFalse(expected)
        self.assertTrue(torch.equal(ids, model.prefix))

    def test_empty_and_sparse(self):
        def allowed(history, logits):
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[0, :, 2] = True
            return mask
        out = grbeam_search(TinyDecoder(), torch.tensor([[0], [1]]), [2, 2], allowed=allowed)
        self.assertEqual(out.valid.tolist(), [[True, False], [False, False]])
        self.assertEqual(out.tokens[0, 0].tolist(), [2, 2])
        logp = TinyDecoder.table.double().log_softmax(-1)
        self.assertAlmostEqual(out.scores[0, 0].item(), (logp[0, 2] + logp[2, 2]).item(), places=5)

    def test_prefix_attention_matches_independent_causal_replay(self):
        from kadllm import prefix_attention
        rng = torch.Generator().manual_seed(1221)
        def values(batch, length):
            return torch.randn(batch, length, 2, 16, generator=rng)
        q, k, v = (values(4, 3) for _ in range(3))
        pk, pv = values(2, 128), values(2, 128)
        before = pk.clone(), pv.clone()
        got = prefix_attention(q, pk, pv, k, v, beam_width=2)
        expected = torch.empty_like(q)
        for beam in range(4):
            for t in range(3):
                keys = torch.cat([pk[beam//2], k[beam, :t+1]]).double()
                vals = torch.cat([pv[beam//2], v[beam, :t+1]]).double()
                scores = (keys * q[beam,t].double()).sum(-1) / 4
                expected[beam,t] = (scores.softmax(0)[...,None] * vals).sum(0)
        self.assertGreater(expected.abs().max().item(), 0.1)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(pk, before[0]) and torch.equal(pv, before[1]))
