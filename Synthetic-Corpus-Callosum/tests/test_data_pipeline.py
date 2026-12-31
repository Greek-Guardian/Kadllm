import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from layer_relay import data


class DataTests(unittest.TestCase):
    def test_manifest(self):
        m = data.manifest("six_sources")
        self.assertEqual(sum(s["target"] for s in m["sources"].values()), 2560000)
        self.assertEqual(set(m["selection"]), set(m["hashes"]))
        self.assertEqual(
            sum(int(data.selection(v).sum()) for v in m["selection"].values()), 2439834
        )
        self.assertEqual(
            data.clean_row(" Ｗ or_ld!")["hash"], data.clean_row("world")["hash"]
        )

    def test_answer(self):
        m = data.manifest("response")
        self.assertEqual(
            sum(int(data.selection(v).sum()) for v in m["files"].values()), m["count"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.npy"
            mask = data.response_mask()
            np.save(path, mask)
            data.check(path, m["mask"])
            self.assertEqual(mask.sum(), m["count"])

        def encode(s, add_special_tokens):
            self.assertNotIn("hidden", s)
            return SimpleNamespace(
                ids=[248068, 271, 248069, 271] if s.startswith("<") else [42] * 512
            )

        t = SimpleNamespace(encode=lambda *a, **kw: encode(*a, **kw).ids)
        row = data.trajectory(
            {
                "uid": "x",
                "messages": [
                    {"role": "user", "content": "test"},
                    {
                        "role": "assistant",
                        "content": "ok",
                        "reasoning_content": "hidden",
                    },
                ],
            },
            t,
            t,
        )
        self.assertEqual(row["boundary"], 3)
        self.assertEqual(len(row["ids"]), 512)

    def test_windows(self):
        t = SimpleNamespace(
            t=SimpleNamespace(
                encode=lambda s, **kw: SimpleNamespace(ids=list(s.encode()))
            ),
            bos=None,
            eos=248044,
        )
        self.assertEqual(
            list(data.windows(["a", "", "bc"], t, t, True, 4)), [[97, 248044, 98, 99]]
        )

    def test_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            args = ["local", "--src", str(src), "--out", str(out)]
            for bad in [{"ids": [0, 1], "boundary": x} for x in [-1, 1, True, None]] + [
                {"text": "food", "boundary": 0},
                {"ids": [1], "valid": [0]},
            ]:
                src.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    data.main(args)
            row = {"ids": [0, 1, 2], "boundary": 1}
            src.write_text(json.dumps(dict(row, uid="private")))
            data.main(args)
            self.assertEqual(json.loads((out / "train.jsonl").read_text()), row)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            args = ["local", "--src", str(src), "--out", str(out)]
            src.write_text('{"ids":[false]}')
            with self.assertRaises(ValueError):
                data.main(args)
            self.assertFalse(out.exists())
            src.write_text(
                '{"text":"早安","extra":"x"}\n{"ids":[0,3]}', encoding="utf8"
            )
            data.main(args)
            actual = (out / "train.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(
                list(map(json.loads, actual)), [{"text": "早安"}, {"ids": [0, 3]}]
            )
            with self.assertRaises(FileExistsError):
                data.main(args)
            with self.assertRaises(ValueError):
                data.check(src, "0" * 64)
