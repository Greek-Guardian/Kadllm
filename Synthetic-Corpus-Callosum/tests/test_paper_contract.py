"""Small fixtures for migration, precomputed plans and reader loss masks."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from layer_relay import bind, train
from layer_relay.artifacts import digest, make_bridge, save_bridge, load_bridge, binding
from layer_relay.alignment import Aligner
from test_relay_inference import tiny, tokenizer


class PaperTests(unittest.TestCase):
    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            shard = Path(root) / "model.safetensors"
            shard.write_bytes(b"one")
            expected = {shard.name: digest(shard)}
            bind.verify_snapshot(Path(root), expected)
            shard.write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "backbone mismatch"):
                bind.verify_snapshot(Path(root), expected)

    def test_original_factor_order(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            left, right, bias = torch.randn(16, 3), torch.randn(3, 16), torch.randn(16)
            torch.save(
                dict(
                    config=dict(i=1, j=2),
                    bridge=dict(left=left, right=right, bias=bias),
                ),
                path,
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                bind.paper_weights(path, "0" * 64)
            cuts, rank, state = bind.paper_weights(path, digest(path))
            self.assertEqual(cuts, [1, 2])
            tok = tokenizer()
            al = Aligner(tok, tok)
            a, b = tiny(tok), tiny(tok, True)
            m = make_bridge(16, 16, rank)
            m.load_state_dict(state)
            meta = dict(
                binding(a, b, al),
                rank=rank,
                donor_cut=1,
                reader_cut=2,
                separate_bias=True,
            )
            export = Path(root) / "bridge.safetensors"
            save_bridge(export, m, meta)
            bridge, _ = load_bridge(export, a, b, al)
            x = torch.randn(2, 5, 16)
            self.assertTrue(torch.equal(bridge(x), (x @ right.T) @ left.T + bias))

    def test_cannot_override_plan(self):
        tok = tokenizer()
        al = Aligner(tok, tok)
        al.valid = lambda ids, trajectory: (0, 2)
        row = dict(donor=[4, 5, 6], reader=[4, 5, 6], ends=[0, 1, 2], valid=[0, 2])
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "plan"
            p.write_text(json.dumps(row))
            self.assertEqual(next(train.rows(p, al))[0][-1], (0, 2))
            for k in ("donor", "ends", "valid"):
                p.write_text(json.dumps(dict(row, **{k: [0]})))
                with self.assertRaisesRegex(ValueError, "Prepared plan"):
                    next(train.rows(p, al))
