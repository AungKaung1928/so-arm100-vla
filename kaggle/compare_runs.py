"""Success on the training pairs, one SmolVLA fine-tune minus another, by the rule written in RUN5_PLAN.md before the evaluation.

    python kaggle/compare_runs.py runs/smolvla_run5_eval.json runs/smolvla_run4_eval.json --out runs/smolvla_run5_vs_run4.json

One difference per (pair, evaluation seed), 9 x 3 = 27; 95 % percentile bootstrap, 10,000 resamples, generator seed 0.
"""
import argparse
import json

import numpy as np


def differences(new, old):
    """Paired differences in success rate; stops unless both files hold the same complete evaluation."""
    cells = [{k: c for k, c in d["cells"].items() if k.startswith("seen/")} for d in (new, old)]
    if len(cells[0]) != 9 or cells[0].keys() != cells[1].keys():
        raise SystemExit("the two files do not hold the same 9 training pairs")
    for c in (*cells[0].values(), *cells[1].values()):
        if (c["seeds"], c["n_episodes"], len(c["per_seed"])) != ([9, 10, 11], 10, 3):
            raise SystemExit(f"{c['task']}: not 10 episodes for each of evaluation seeds 9, 10 and 11")
    return {k: [round(a - b, 6) for a, b in zip(cells[0][k]["per_seed"], cells[1][k]["per_seed"])] for k in sorted(cells[0])}


def conclusion(low, high):
    return "more often" if low > 0 else "less often" if high < 0 else "no difference shown"


def compare(new, old):
    by_pair = differences(new, old)
    d = np.array(list(by_pair.values())).ravel()
    draws = np.random.default_rng(0).integers(0, d.size, (10_000, d.size))
    low, high = (round(float(x), 6) for x in np.percentile(d[draws].mean(axis=1), [2.5, 97.5]))
    return {"difference": round(float(d.mean()), 6), "ci95": [low, high], "conclusion": conclusion(low, high),
            "n": d.size, "resamples": 10_000, "generator_seed": 0, "by_pair": by_pair}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = compare(*(json.load(open(p, encoding="utf-8")) for p in (a.new, a.old)))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    print({k: v for k, v in r.items() if k != "by_pair"})
