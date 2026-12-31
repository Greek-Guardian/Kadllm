import unittest
from rank_eval import prompts, score, RULES


class RankTests(unittest.TestCase):
    def test_sample(self):
        row = dict(question="How many?", gold="7")
        a = list(prompts("gsm8k", [row, row]))
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0][0].count("Question:"), 3)
        self.assertTrue(a[0][0].endswith("How many?\nSolution:"))
        self.assertEqual(RULES["gsm8k"][0], 256)

    def test_answer_boundary(self):
        for answer, gold in [
            ("60%", "60"),
            ("$1,250.", "1250"),
            ("48g", "48"),
            ("10 miles per hour", "10"),
        ]:
            self.assertTrue(
                score(
                    "gsm8k",
                    f"Answer: 1\nAnswer: {answer}\nQuestion: More\nAnswer: 0",
                    gold,
                )[1]
            )
        for answer in ("15/24", "15 * 2", "15 + 1"):
            self.assertFalse(score("gsm8k", "Answer: " + answer, "15")[1])
        self.assertFalse(score("gsm8k", "obtained 15", "15")[1])
        self.assertTrue(score("gsm8k", "#### 15", "15")[1])
        self.assertTrue(score("squad", "The sea.\nOther", ["sea"])[1])
