"""Run 5 against run 4 by the rule of kaggle/RUN5_PLAN.md: the interval is computed a second way, and the pages say what the
run files say. The run 5 parts skip until runs/smolvla_run5_eval.json exists."""
import copy
import json
import os
import sys

import pytest

import smolvla_eval_text as t

sys.path.insert(0, os.path.join(t.ROOT, "kaggle"))
import compare_runs as C  # noqa: E402

RUN5 = os.path.join(t.ROOT, "runs", "smolvla_run5_eval.json")
needs_run5 = pytest.mark.skipif(not os.path.exists(RUN5), reason="run 5 is not evaluated yet")


def exact_interval(tenths):
    """2.5 and 97.5 % points of the mean of n draws with replacement, without random numbers: the distribution of the
    sum of n draws is the n-fold convolution of the list. Differences come in tenths (10 episodes per seed)."""
    n, dist = len(tenths), {0: 1}
    for _ in range(n):
        nxt = {}
        for s, ways in dist.items():
            for x in tenths:
                nxt[s + x] = nxt.get(s + x, 0) + ways
        dist = nxt
    out = []
    for num, den in ((25, 1000), (975, 1000)):
        seen = 0
        for s in sorted(dist):
            seen += dist[s]
            if seen * den >= num * n ** n:
                out.append(s / (10 * n))
                break
    return out


def check(new, old):
    r = C.compare(new, old)
    tenths = [round(10 * x) for v in r["by_pair"].values() for x in v]
    assert len(tenths) == 27
    wins = [t.counts(d, "seen")[0] for d in (new, old)]
    assert sum(tenths) == wins[0] - wins[1] and r["difference"] == pytest.approx((wins[0] - wins[1]) / 270, abs=1e-6)
    exact = exact_interval(tenths)
    assert r["ci95"] == pytest.approx(exact, abs=1.01 / 270)      # one step of the mean: 1 success in 270
    assert r["conclusion"] == C.conclusion(*exact)
    return r


def test_code_path_on_run4_against_run3():
    check(t.load(4), t.load(3))


@pytest.mark.parametrize("low, high, want", [(0.01, 0.2, "more often"), (0.0, 0.2, "no difference shown"),
                                             (-0.1, 0.0, "no difference shown"), (-0.2, -0.01, "less often")])
def test_rule(low, high, want):
    assert C.conclusion(low, high) == want


def test_refuses_an_incomplete_evaluation():
    whole, part = t.load(4), copy.deepcopy(t.load(4))
    part["cells"].pop("seen/lift:red")
    with pytest.raises(SystemExit):
        C.compare(part, whole)
    short = copy.deepcopy(whole)
    short["cells"]["seen/lift:red"].update(seeds=[9, 10], per_seed=[0.0, 0.0])
    with pytest.raises(SystemExit):
        C.compare(short, whole)


@needs_run5
def test_run5_result_and_pages():
    d, r = t.load(5), check(t.load(5), t.load(4))
    assert d["training_scene_overlap"] == 0 and d["device"] == "cuda" and len(d["cells"]) == 21
    assert all(c["n_episodes"] == 10 and c["seeds"] == [9, 10, 11] for c in d["cells"].values())
    with open(os.path.join(t.ROOT, "runs", "smolvla_run5_vs_run4.json"), encoding="utf-8") as f:
        assert json.load(f) == r
    read = lambda *p: open(os.path.join(t.ROOT, *p), encoding="utf-8").read()
    page, short, plan = read("docs", "RESULTS.md"), read("README.md"), read("kaggle", "RUN5_PLAN.md")
    for line in (*t.rows(5), *t.run5_sentences(r)):
        assert line in page, line
    assert t.short_row(5, "96x128") in short and t.run5_short(r) in short
    assert t.run5_short(r) in plan
