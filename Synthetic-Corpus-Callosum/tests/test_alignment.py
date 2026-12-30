"""Regression tests for token splits, merges and multibyte boundaries."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from common_endpoints import intersect_ends


class EndpointTests(unittest.TestCase):
    def test_minimal_common_intervals(self):
        self.assertEqual(
            intersect_ends([b"a", b"b", b"cd", b"e"], [b"ab", b"c", b"d", b"e"]),
            [(1, 0), (2, 2), (3, 3)],
        )

    def test_byte_split_inside_character(self):
        data = "猫".encode()
        self.assertEqual(
            intersect_ends([data[:1], data[1:], b"x"], [data, b"x"]), [(1, 0), (2, 1)]
        )

    def test_reject_different_bytes_of_equal_length(self):
        with self.assertRaises(ValueError):
            intersect_ends([b"x"], [b"y"])


class PieceTests(unittest.TestCase):
    def setUp(self):
        from common_endpoints import Alignment
        from types import SimpleNamespace

        self.al = Alignment.__new__(Alignment)
        self.al.a = SimpleNamespace(
            encode=lambda s, **kw: {"a": [1], "bc": [2, 3], "abc": [4]}[s],
            eos_token_id=8,
        )
        self.al.b = SimpleNamespace(eos_token_id=9)
        self.al.identical = False
        self.al.abytes = {1: b"a", 2: b"b", 3: b"c", 4: b"abc", 5: b"\x80"}
        self.al.bbytes = {11: b"a", 12: b"bc", 13: b"\x80"}

    def test_separate_tokenization_continuous_history(self):
        plan = self.al.piece_plan([11, 12, 9, 11])
        self.assertEqual(plan.ids, [1, 2, 3, 8, 1])
        self.assertEqual(plan.at_b, [0, 2, 3, 4])
        self.assertEqual(plan.parents, [-1, 0, 1, 2, 3])
        self.assertEqual(plan.depths, list(range(5)))
        self.assertEqual(plan.pairs, [])
        self.assertEqual(self.al.piece_plan([11]).ids, plan.ids[:1])
        self.assertEqual(self.al.plan([11, 12]).pairs, [(0, 1)])

    def test_bytes_and_unmapped_token(self):
        self.assertEqual(self.al.piece_ids(13), [5])
        self.assertEqual(self.al.piece_plan([]).ids, [])
        with self.assertRaises(ValueError):
            self.al.piece_ids(99)
        self.al.a.encode = lambda *a, **kw: [3]
        with self.assertRaises(ValueError):
            self.al.piece_ids(11)
