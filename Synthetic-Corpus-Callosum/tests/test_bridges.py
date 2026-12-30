"""Public loader tests, including failure modes when LFS is not installed."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import bridges


class LoaderTest(unittest.TestCase):
    def test_factors_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bridges, "ROOT", Path(tmp)):
            path = Path(tmp) / "checkpoints" / "test.safetensors"
            path.parent.mkdir()
            u, v, b = torch.randn(24, 8), torch.randn(8, 32), torch.randn(24)
            save_file({"U": u, "V": v, "bias": b}, str(path), metadata={"source_sha256": "a"*64})
            spec = dict(rank=8, dimensions=[32, 24], source_sha256="a"*64,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            with patch.dict(bridges.BRIDGES, {"test": spec}):
                layer = bridges.load_bridge("test")
                x = torch.randn(2, 7, 32)
                torch.testing.assert_close(layer(x), (x @ v.T) @ u.T + b)
                self.assertFalse(any(p.requires_grad for p in layer.parameters()))
                path.write_bytes(path.read_bytes() + b"!")
                with self.assertRaises(ValueError):
                    bridges.load_bridge("test")
                path.write_text("version https://git-lfs.github.com/spec/v1\n")
                with self.assertRaises(FileNotFoundError):
                    bridges.load_bridge("test")
