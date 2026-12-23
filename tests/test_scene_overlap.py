"""Evaluation scenes and demonstration scenes must not meet (runs/scene_overlap.json)."""
import json
import os

import numpy as np
import pytest

E = pytest.importorskip("eval_language")
from so_arm100_sim import instructions as I                  # noqa: E402
from so_arm100_sim.env import ArmEnv                         # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def recorder_scenes(kept_per_pair, max_attempts=3):
    """record_multitask with seed 0: pair k starts at k * 10_000."""
    return {k * 10_000 + a for k in range(len(I.TRAIN_COMBOS)) for a in range(max_attempts * kept_per_pair)}


def eval_scenes(first_seed, episodes, seeds=5):
    return {s * 10_007 + j for s in range(first_seed, first_seed + seeds) for j in range(episodes)}


def test_default_evaluation_seeds_avoid_every_recorder_scene():
    assert recorder_scenes(20) & eval_scenes(0, 20)          # the published run: seeds 0-4 do meet
    assert not recorder_scenes(100) & eval_scenes(E.FIRST_SEED, 100)


def test_published_overlap_is_the_same_reset_state():
    with open(os.path.join(ROOT, "runs", "scene_overlap.json")) as f:
        o = json.load(f)
    demos = {s: p for p, d in o["demo_scene_seeds"].items() for s in d}
    envs = {p: ArmEnv(f"{p}:distractors", obs_mode="proprio") for p in o["overlapping_episodes"]}

    def qpos(pair, seed):
        envs[pair].reset(seed=seed)
        return envs[pair].data.qpos.copy()

    for pair, c in o["overlapping_episodes"].items():
        for s in o["eval_seeds"]:
            shared = [e for e in range(s * 10_007, s * 10_007 + o["episodes_per_seed"]) if e in demos]
            assert c["any_pair"][s] == sum(np.array_equal(qpos(pair, e), qpos(demos[e], e)) for e in shared)
            assert c["same_pair"][s] == sum(demos[e] == pair for e in shared)
