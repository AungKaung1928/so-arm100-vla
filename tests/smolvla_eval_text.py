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


def rate(d, split, task=None):
    wins, n = counts(d, split, task)
    return f"{wins / n:.3f}"


def hours(d):
    return f"{sum(c['wall_s'] for c in d['cells'].values()) / 3600:.1f}"


def short_row(number, images):
    """Row of the short README's table: counts and rate per split."""
    d = load(number)
    cols = ["{}/{} ({})".format(*counts(d, s), rate(d, s)) for s in ("seen", "paraphrase", "combo")]
    return (f"| SmolVLA fine-tune, run {number} ({images} images), new cube layouts, 10 episodes x 3 seeds per pair | "
            + " | ".join(cols) + " |")


def sentences():
    """Sentences of docs/RESULTS.md that repeat numbers of the two files."""
    d3, d4 = load(3), load(4)
    reach = [f"{counts(d, 'seen', 'reach')[0]} of {counts(d, 'seen')[0]}" for d in (d3, d4)]
    other = [sum(counts(d, "seen", t)[0] for t in TASKS[1:]) for d in (d3, d4)]
    n_other = sum(counts(d3, "seen", t)[1] for t in TASKS[1:])
    return [
        f"Success rate on training pairs is {rate(d3, 'seen')} for run 3 and {rate(d4, 'seen')} for run 4, "
        f"with reworded instructions {rate(d3, 'paraphrase')} and {rate(d4, 'paraphrase')}, "
        f"on held-out pairs {rate(d3, 'combo')} and {rate(d4, 'combo')}.",
        f"Most successes are `reach` ({reach[0]} and {reach[1]}); push, lift and pick_place together are "
        f"{other[0]}/{n_other} and {other[1]}/{n_other} on training pairs.",
        f"The evaluation took {hours(d3)} h (run 3) and {hours(d4)} h (run 4) of episode time on one T4, "
        f"{d3['forward_s_p50']:.2f} s and {d4['forward_s_p50']:.2f} s p50 per 50-step action chunk.",
    ]


FINDING = {"more often": "Run 5 succeeds more often than run 4 on new layouts",
           "less often": "Run 5 succeeds less often than run 4 on new layouts",
           "no difference shown": "No difference between run 5 and run 4 is shown on new layouts"}


def run5_short(r):
    """The result in one sentence, the same in README.md, docs/RESULTS.md and RUN5_PLAN.md. r = compare_runs.compare(run 5, run 4)."""
    (w5, n), (w4, _) = counts(load(5), "seen"), counts(load(4), "seen")
    low, high = r["ci95"]
    return (f"{FINDING[r['conclusion']]}: {w5}/{n} against {w4}/{n} on the training pairs, difference {r['difference']:+.3f}, "
            f"95 % interval {low:+.3f} to {high:+.3f}.")


def run5_sentences(r):
    d4, d5 = load(4), load(5)
    other = [sum(counts(d, "seen", t)[0] for t in TASKS[1:]) for d in (d5, d4)]
    n_other = sum(counts(d5, "seen", t)[1] for t in TASKS[1:])
    return [
        run5_short(r),
        "`reach` is {}/{} against {}/{}; ".format(*counts(d5, "seen", "reach"), *counts(d4, "seen", "reach"))
        + f"push, lift and pick_place together are {other[0]}/{n_other} against {other[1]}/{n_other}.",
        "Without a conclusion, as planned: reworded instructions {}/{} against {}/{}, held-out pairs {}/{} against {}/{}.".format(
            *counts(d5, "paraphrase"), *counts(d4, "paraphrase"), *counts(d5, "combo"), *counts(d4, "combo")),
        f"The evaluation took {hours(d5)} h of episode time on one T4, {d5['forward_s_p50']:.2f} s p50 per 50-step action chunk.",
    ]
