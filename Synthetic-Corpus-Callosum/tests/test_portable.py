"""End-to-end offline exercise of the public entry points."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from test_relay_inference import tiny, tokenizer
from layer_relay import train, inference


class PortableTest(unittest.TestCase):
    def test_exclusive_writer(self):
        with tempfile.TemporaryDirectory() as root:
            with train.writer(Path(root), 0):
                with self.assertRaisesRegex(RuntimeError, "Another trainer"):
                    with train.writer(Path(root), 0):
                        self.fail()
            with train.writer(Path(root), 0):
                pass

    def test_resume_and_decode(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(41)
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            for i in range(2):
                tok = tokenizer(bool(i))
                tok.save_pretrained(base / str(i))
                tiny(tok, bool(i)).save_pretrained(base / str(i))
            data = base / "rows.jsonl"
            data.write_text('{"text":"abcde"}\n' * 4)
            models = ["--donor", str(base / "0"), "--reader", str(base / "1")]

            def fit(name, steps, *extra):
                args = [
                    "train",
                    *models,
                    "--data",
                    str(data),
                    "--output",
                    str(base / name),
                    "--steps",
                    str(steps),
                    "--donor-cut",
                    "1",
                    "--reader-cut",
                    "1",
                    "--batch",
                    "2",
                    "--microbatch",
                    "2",
                    "--ranks",
                    "full,4,8",
                    "--chunk",
                    "4",
                    "--autotune",
                    *extra,
                ]
                with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                    train.main()

            fit("split", 1)
            latest = base / "split" / "latest.pt"
            legacy = torch.load(latest, weights_only=True)
            self.assertEqual(legacy["recipe"].pop("alignment_profile"), "generic")
            torch.save(legacy, latest)
            fit("split", 2, "--resume")
            fit("joint", 2)
            for rank in ("full", 4, 8):
                a, b = [
                    load_file(base / name / f"r{rank}-2.safetensors")
                    for name in ("split", "joint")
                ]
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]))
            fit("warm", 1, "--parent", str(base / "joint/rfull-2.safetensors"))
            args = [
                "infer",
                *models,
                "--smoke-test",
                "--bridge",
                str(base / "warm/r4-1.safetensors"),
            ]
            with (
                patch("sys.argv", args),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                inference.main()
            self.assertEqual(len(out.getvalue().splitlines()), 8)
            data.write_text('{"text":"changed"}\n' * 6)
            with self.assertRaisesRegex(ValueError, "Resume"):
                fit("split", 3, "--resume")
