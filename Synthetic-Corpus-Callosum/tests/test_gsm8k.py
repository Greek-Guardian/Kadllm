"""Table 4 protocol tests without downloads or model weights."""

import tempfile
import unittest
from pathlib import Path

from gsm8k import answer, read


class ProtocolTests(unittest.TestCase):
    def test_final_line(self):
        self.assertEqual(answer("Answer: 8\nFinal answer: $1,234.50."), "1234.50")
        self.assertEqual(answer("### -7\n"), "-7")
        self.assertEqual(answer("The answer is 0"), "0")
        self.assertIsNone(answer("The intermediate answer: 9 apples"))
        self.assertIsNone(answer("7"))

    def test_boundary(self):
        self.assertEqual(answer("Answer: 5\nQuestion: x\nAnswer: 2"), "5")
        self.assertIsNone(answer("Some reasoning\nProblem: x\nAnswer: 4"))

    def test_data_identity(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "test.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                read("test", Path(d))
