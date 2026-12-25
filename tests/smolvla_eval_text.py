"""Table rows and sentences of the many-episode SmolVLA evaluation (runs/smolvla_run<N>_eval.json), shared by
the test and by the one-off script that wrote the section."""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TASKS = ("reach", "push", "lift", "pick_place")
SPLITS = (("seen", "training pairs"), ("paraphrase", "training pairs, reworded instruction"), ("combo", "held-out pairs"))


def load(number):
    with open(os.path.join(ROOT, "runs", f"smolvla_run{number}_eval.json"), encoding="utf-8") as f:
        return json.load(f)


def counts(d, split, task=None):
    """(successes, episodes) over the cells of a split, optionally of one task."""
    cells = [c for k, c in d["cells"].items()
             if k.startswith(f"{split}/") and (task is None or k.split("/")[1].split(":")[0] == task)]
    n = sum(c["n_episodes"] * len(c["seeds"]) for c in cells)
    wins = sum(round(x * c["n_episodes"]) for c in cells for x in c["per_seed"])
    return wins, n


def rows(number):
    d = load(number)
    out = []
    for split, label in SPLITS:
        cols = ["{}/{}".format(*counts(d, split, t)) if counts(d, split, t)[1] else "n/a" for t in TASKS]
        out.append(f"| run {number} | {label} | " + " | ".join(cols) + " | {}/{} |".format(*counts(d, split)))
    return out
