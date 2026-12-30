"""Regression checks for unformatted correct answers, false positives, and trivial shortcuts."""

from grounded_reward import score, group_penalties


def run():
    qa = dict(
        task="squad",
        context="Mira left her notebook in the green drawer.",
        gold=["green drawer"],
    )

    def s(t):
        return score(qa, [1, 2, 3, 4], t, 0.0)[0]

    assert (
        s("The notebook was put away.\n#### green drawer")
        > s("The answer is green drawer.")
        > s("The answer is blue desk.")
    )
    assert s("Passage: Mira left her notebook in the green drawer.") <= 0
    assert s("The answer is blue desk.\nPassage: The answer is green drawer.") <= 0
    assert s("#### orange") <= 0 and s("") < 0
    math = dict(task="math500", gold="12", verified_intermediate=[[3, "+", 4, 7]])

    def m(t):
        return score(math, [1, 2, 3, 4], t, 0.0)[0]

    assert m("3+4=7.\n#### 12") > m("3+4=7.\n#### 9") > m("1+1=2.\n#### 9")
    assert m("The answer is 12.") > m("#### 42")
    failed = [(None, (0.0, False, True, 0.0), "#### 7")] * 4
    costs, fallback = group_penalties("math500", failed, 0.3)
    assert fallback and all(abs(c - 0.3) < 1e-6 for c in costs)
    unparsed = [(None, (0.0, False, False, 0.0), "irrelevant")] * 4
    assert group_penalties("squad", unparsed, 0.3) == ([0.3] * 4, True)
    print("reward regression cases passed")


if __name__ == "__main__":
    run()
