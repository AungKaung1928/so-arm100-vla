"""runs/scene_overlap.json: which evaluation seeds reuse the scene of a training demonstration, and the
success rates without them.

    python scripts/scene_overlap.py        # needs data/multitask; about a minute, resets only

An evaluation episode overlaps when its reset has the same arm start and the same cube positions as the
first frame of a recorded demonstration, of any (task, colour) pair. A (pair, seed) block of 20 episodes
with at least one overlap is left out. All 180 demonstrations count, also the 18 kept for validation.
"""
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "runs")
POLICIES = ("minilm", "hash", "minilm_nofilm")
SPLITS = ("seen", "paraphrase", "combo")


def rates(cells, drop):
    """Rates of one split over the seeds not in `drop[pair]`: mean over seeds, then over pairs."""
    kept = {p: [x for s, x in zip(c["seeds"], c["per_seed"]) if s not in drop[p]] for p, c in cells.items()}
    by_task = {}
    for p, x in kept.items():
        by_task.setdefault(p.split(":")[0], []).append(float(np.mean(x)))
    return {"success_rate": float(np.mean([np.mean(x) for x in kept.values()])),
            "success_std_mean": float(np.mean([np.std(x, ddof=1) for x in kept.values()])),
            "by_task": {t: float(np.mean(v)) for t, v in by_task.items()}}


def main():
    from so_arm100_sim import instructions as I
    from so_arm100_sim.env import ArmEnv

    envs = {}

    def reset(pair, seed):
        if pair not in envs:
            envs[pair] = ArmEnv(f"{pair}:distractors", obs_mode="proprio", action_mode="absolute")
        env = envs[pair]
        state = np.asarray(env.reset(seed=seed)["state"], np.float32)
        return state, env.data.qpos.copy()           # qpos: arm and all three cubes

    # scene seed of every demonstration, found by its first recorded state (record_multitask, seed 0)
    pairs = [f"{t}:{c}" for t, c in I.TRAIN_COMBOS]
    with open(os.path.join(ROOT, "data", "multitask", "recording_summary.json")) as f:
        combos = json.load(f)["combos"]
    z = np.load(os.path.join(ROOT, "data", "multitask", "flat.npz"))
    starts = z["states"][z["frame"] == 0]
    demos, i = {}, 0
    for k, pair in enumerate(pairs):
        tries = {k * 10_000 + a: reset(pair, k * 10_000 + a)[0] for a in range(combos[pair]["attempts"])}
        demos[pair] = []
        for _ in range(combos[pair]["kept"]):
            demos[pair].append(next(s for s, st in tries.items() if np.array_equal(st, starts[i])))
            i += 1
    assert i == len(starts)

    n_ep, seeds = 20, range(5)
    overlap = {}
    for pair in pairs + [f"{t}:{c}" for t, c in I.HELDOUT_COMBOS]:
        overlap[pair] = {"same_pair": [0] * len(seeds), "any_pair": [0] * len(seeds)}
        for s in seeds:
            for e in range(s * 10_007, s * 10_007 + n_ep):          # so_arm100_sim.evaluate's episode seeds
                hits = [p for p, d in demos.items() if e in d and np.array_equal(reset(p, e)[1], reset(pair, e)[1])]
                overlap[pair]["same_pair"][s] += pair in hits
                overlap[pair]["any_pair"][s] += bool(hits)
    dropped = {p: [s for s in seeds if o["any_pair"][s]] for p, o in overlap.items()}

    clean = {}
    for policy in POLICIES:
        for split in SPLITS:
            with open(os.path.join(RUNS, f"eval_policy_{policy}_s0_{split}.json")) as f:
                clean.setdefault(policy, {})[split] = rates(json.load(f)["cells"], dropped)
    out = {"episodes_per_seed": n_ep, "eval_seeds": list(seeds), "demo_scene_seeds": demos,
           "overlapping_episodes": overlap, "dropped_seeds": dropped, "clean": clean}
    with open(os.path.join(RUNS, "scene_overlap.json"), "w") as f:
        json.dump(out, f, indent=1)
    for p, o in overlap.items():
        print(f"{p:17s} same pair {o['same_pair']}  any pair {o['any_pair']}")
    for policy, r in clean.items():
        print(policy, {s: f"{v['success_rate']:.3f} +- {v['success_std_mean']:.3f}" for s, v in r.items()}, r["seen"]["by_task"])


if __name__ == "__main__":
    main()
