"""CPU 验证尾块、非连续有效位置与梯度归一化。GPU 逐位验收另行执行。"""
import unittest
import torch
from tiles import grouped
from objective import chunked


class TestTiles(unittest.TestCase):
    def test_singleton_and_unequal_windows(self):
        import ast
        from pathlib import Path
        tree = ast.parse(Path(__file__).with_name("answer_fast.py").read_text())
        fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "shared")
        scope = {"frozen": lambda row: row["reader"]}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "shared", "exec"), scope)
        batch = [{"reader": [1]}, {"reader": [2, 3]}, {"reader": [4]}]
        self.assertEqual(list(scope["shared"](batch)), [[1], [2, 3], [4]])

    def test_ragged(self):
        torch.manual_seed(1402)
        head = torch.nn.Linear(16, 47, bias=False, dtype=torch.float64).requires_grad_(False)
        for n in (1, 15, 16, 63, 64, 65, 127, 130):
            x = torch.randn(1, 2*n, 16, dtype=torch.float64, requires_grad=True)
            target = torch.randn_like(x)
            idx = torch.arange(1, 2*n, 2)
            denom = torch.tensor(n+11)
            ref = chunked(head, x, target, idx, None, 16, denom)
            for back16 in (True, False):
                loss, grad = grouped(head, x, target, idx, denom, 64, back16)
                torch.testing.assert_close(loss, ref, rtol=0, atol=0)
                torch.testing.assert_close(grad, x.grad, rtol=1e-10, atol=1e-12)
                self.assertEqual(grad[:, ::2].count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
