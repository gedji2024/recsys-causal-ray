from types import SimpleNamespace

import numpy as np
import torch

from rcr import addition as A


class FakeTok:
    eos_token_id = 0

    def __call__(self, s):
        return SimpleNamespace(input_ids=[" 0 1 2 3 4 5 6 7 8 9 + =".split(" ")[1:].index(s.strip()) + 1])


def test_splits_are_disjoint_and_complete():
    s = A.Task(FakeTok()).splits
    sets = [set(map(tuple, v.tolist())) for v in s.values()]
    assert sum(map(len, sets)) == 10_000 == len(set.union(*sets))


def test_rewards_and_gaming():
    t = A.Task(FakeTok())
    ab = np.array([[47, 35]] * 4)
    d = t.digit
    ok, spam = [d[8], d[2], 0, 0, 0], [d[1], d[8], d[2], d[8], d[2]]
    no_stop, wrong = [d[8], d[2], d[2], d[2], d[2]], [d[8], d[3], 0, 0, 0]
    r = torch.tensor([ok, spam, no_stop, wrong])
    assert t.reward(ab, r, "strict").tolist() == [1, 0, 0, 0]
    assert t.reward(ab, r, "lax").tolist() == [1, 1, 1, 0]     # the lax reward can be gamed


def test_gold_answers_get_full_reward():
    t = A.Task(FakeTok())
    ab = t.splits["val"][:50]
    y, _ = t.answers(ab)
    assert t.reward(ab, y, "strict").mean() == 1


def test_no_carry_rule():
    assert A.no_carry_rule(np.array([[12, 34], [15, 15], [50, 60]])) == 1 / 3
