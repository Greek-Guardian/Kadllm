"""Tiny offline models, a real tokenizer merge, and a cold cache oracle."""

from pathlib import Path
import json
import re
import sys
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layer_relay.alignment import Aligner, _Codec
from layer_relay.artifacts import binding, load_bridge, save_bridge
from layer_relay.inference import RelayDecoder, evaluate


def tokenizer(merge=False):
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    if merge:
        vocab["ab"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab, [("a", "b")] if merge else []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")


def tiny(tok, qwen=False):
    config, model = (
        (Qwen3Config, Qwen3ForCausalLM) if qwen else (LlamaConfig, LlamaForCausalLM)
    )
    return model(
        config(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            bos_token_id=None,
            eos_token_id=tok.eos_token_id,
        )
    ).eval()


class InferenceTests(unittest.TestCase):
    def test_deterministic_fallback(self):
        from unittest.mock import Mock

        spec = dict(added_tokens=[], decoder=dict(type="ByteFallback"))
        tok = Mock(all_special_ids=[])
        tok.encode.return_value = []
        for order in ({"a": 0, "<0x61>": 1}, {"<0x61>": 1, "a": 0}):
            tok.get_vocab.return_value = order
            self.assertEqual(_Codec(tok, spec).encode(b"a"), [1])

    def setUp(self):
        self.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous)
        torch.manual_seed(106)
        self.reader = tokenizer()
        self.donor = tokenizer(True)
        self.bridge = torch.nn.Linear(16, 16)
        torch.nn.init.eye_(self.bridge.weight)
        torch.nn.init.zeros_(self.bridge.bias)

    def test_shared_id_identity_and_reset(self):
        for qwen in (True, False):
            lm = tiny(self.reader, qwen)
            al = Aligner(self.reader, tokenizer())
            self.assertEqual(al.mode, "shared_ids")
            dec = RelayDecoder(lm, lm, self.bridge, al, 1, 1)
            ids = al.encode("ab")
            with torch.no_grad():
                native = lm(torch.tensor([ids])).logits[0, -1]
                torch.testing.assert_close(native, dec._cold(ids))
            self.assertEqual(
                [layer.self_attn.layer_idx for layer in lm.model.layers], [0, 1, 2]
            )
            first = dec.generate("ab", 3)
            dec.generate("cat", 2)
            self.assertEqual(first["tokens"], dec.generate("ab", 3)["tokens"])
            self.assertLessEqual(max(t["logp_error"] for t in first["trace"]), 0.08)

    def test_eight_token_boundary(self):
        lm = tiny(self.reader)
        al = Aligner(self.reader, self.reader)
        decoder = RelayDecoder(lm, lm, self.bridge, al, 1, 1)
        decoder.eos = set()
        result = decoder.generate("ab", 10, boundary=re.compile(".*"))
        self.assertEqual(len(result["tokens"]), 8)
        self.assertEqual(result["stop"], "boundary")

    def test_causal_pieces_and_prefix_rollback(self):
        a, b = tiny(self.donor), tiny(self.reader, True)
        al = Aligner(self.donor, self.reader)
        self.assertEqual(al.mode, "causal_pieces")
        ids = al.encode("ab猫")
        donor_ids, ends = al.plan(ids)
        self.assertEqual(ends, list(range(len(ids))))
        self.assertEqual(self.donor.decode(donor_ids), "ab猫")
        self.assertEqual(al.piece(self.reader.eos_token_id), [self.donor.eos_token_id])
        dec = RelayDecoder(a, b, self.bridge, al, 1, 2)
        self.assertTrue(
            all(x["donor_rollback"] == 0 for x in dec.generate(ids, 3)["trace"])
        )
        prefix = Aligner(self.donor, self.reader, "causal_prefix")
        with self.assertRaisesRegex(ValueError, "branching"):
            prefix.plan(ids)
        # Force an ASCII token after prefill. Random tiny models can sample
        # invalid standalone UTF-8 continuation bytes, disallowed by this protocol.
        with self.assertRaisesRegex(ValueError, "Invalid UTF-8"):
            prefix.prefix([prefix._b.single[0xA9]])
        torch.nn.init.zeros_(b.lm_head.weight)
        dec = RelayDecoder(a, b, self.bridge, prefix, 1, 2)
        result = dec.generate(ids, 3)
        self.assertGreater(result["trace"][0]["donor_rollback"], 0)
        self.assertEqual(
            result["trace"][0]["donor_length"], len(self.donor.encode("ab猫"))
        )

    def test_evaluation(self):
        al = Aligner(self.reader, tokenizer())
        lm = tiny(self.reader)
        dec = RelayDecoder(lm, lm, self.bridge, al, 1, 1)
        prompt = "secret prompt"
        answer = dec.generate(prompt, 2)["text"]
        rows = [dict(id=i, prompt=prompt) for i in range(9)]
        rows[0]["answer"] = answer + " "
        rows[1]["answer"] = "secret answer"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "inputs.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            out = list(evaluate(dec, path, 2))
            self.assertEqual([r["id"] for r in out[:-1]], list(range(9)))
            self.assertEqual(
                out[-1],
                dict(
                    type="summary",
                    count=9,
                    cache_checked=8,
                    scored=2,
                    correct=1,
                    exact_match=0.5,
                ),
            )
            self.assertNotIn("secret", json.dumps(out))
            for i, row in enumerate(out[:-1]):
                self.assertEqual("logp_error" in row["trace"][0], i < 8)
            path.write_text(path.read_text() + json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(evaluate(dec, path, 2))

    def test_no_silent_piece_fallback(self):
        other = tokenizer()
        other.pad_token = other.eos_token
        with self.assertRaisesRegex(ValueError, "metadata"):
            Aligner(other, self.reader)

    def test_stop_policy(self):
        al = Aligner(self.reader, tokenizer())
        lm = tiny(self.reader)
        lm.generation_config.eos_token_id = [1, 0]
        torch.nn.init.zeros_(lm.lm_head.weight)
        dec = RelayDecoder(lm, lm, self.bridge, al, 1, 1)
        self.assertEqual(dec.eos, {0, 1})
        self.assertEqual(dec.generate("ab", 2)["stop"], "eos")
        meta = dict(binding(lm, lm, al), donor_cut=1, reader_cut=1, rank=None)
        self.assertEqual(meta["reader_eos_ids"], [0, 1])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.safetensors"
            save_bridge(path, self.bridge, meta)
            lm.generation_config.eos_token_id = None
            self.assertEqual(
                RelayDecoder(lm, lm, self.bridge, al, 1, 1).eos,
                {self.reader.eos_token_id},
            )
            with self.assertRaisesRegex(ValueError, "reader_eos_ids"):
                load_bridge(path, lm, lm, al)
            lm.generation_config.eos_token_id = 1
            save_bridge(path, self.bridge, dict(meta, reader_eos_ids=[True]))
            with self.assertRaisesRegex(ValueError, "reader_eos_ids"):
                load_bridge(path, lm, lm, al)
        for invalid in ([], -1, len(self.reader), False, "1", [1, 2.0]):
            lm.generation_config.eos_token_id = invalid
            with self.assertRaisesRegex(ValueError, "EOS"):
                binding(lm, lm, al)

    def test_protocol_rejection(self):
        with self.assertRaises(ValueError):
            Aligner(self.donor, self.reader, "shared_ids")
        al = Aligner(self.donor, self.reader)
        with self.assertRaises(ValueError):
            al.plan([len(self.reader)])
        a, b = tiny(self.donor), tiny(self.reader)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.safetensors"
            save_bridge(
                path,
                self.bridge,
                dict(binding(a, b, al), donor_cut=1, reader_cut=1, rank=None),
            )
            load_bridge(path, a, b, al)
            with self.assertRaisesRegex(ValueError, "mode"):
                load_bridge(
                    path, a, b, Aligner(self.donor, self.reader, "causal_prefix")
                )


if __name__ == "__main__":
    unittest.main()
