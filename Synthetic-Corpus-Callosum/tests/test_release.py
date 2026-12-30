import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "evaluation/base")]
from relay_single_pass_train import SinglePassCorpus
from relay_plan_stream import PlanReader
from relay_stream_publish import next_chunk
from resume_guard import claim


class ReleaseTest(unittest.TestCase):
    def test_cold_alignment(self):
        corpus = SinglePassCorpus.__new__(SinglePassCorpus)
        corpus.plan_reader = PlanReader.__new__(PlanReader)
        corpus.plan_reader.archive = None
        corpus.data = {"x": np.arange(16).reshape(1, 16)}
        plan = SimpleNamespace(pairs=list(range(16)))
        align = Mock(return_value=plan)
        corpus.pair = SimpleNamespace(aln=SimpleNamespace(identical=False, plan=align))
        indices = [("x", 0)]
        self.assertEqual(corpus.calibration_plans(indices), [plan])
        align.assert_called_once_with(list(range(16)))
        with self.assertRaisesRegex(RuntimeError, "select"):
            corpus.plans(indices)

    def test_wait_for_fixed_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source in "ab":
                (root/source).mkdir()
                with (root/source/"ids.bin").open("wb") as f:
                    f.truncate(2048 * (17 if source == "a" else 5000))
            args = (root, {"a":[0,0], "b":[0,0]}, {"a":10,"b":10})
            self.assertIsNone(next_chunk(*args))
            (root/"a"/"READY.json").touch()
            self.assertEqual(next_chunk(*args)[-1], 17)

    def test_resume_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, ck = Path(tmp)/"out", Path(tmp)/"ck"
            ck.write_bytes(b"a")
            with claim(out, [ck], []):
                out.write_text("data")
            claim(out, [ck], []).close()
            ck.write_bytes(b"b")
            with self.assertRaises(ValueError):
                claim(out, [ck], [])
