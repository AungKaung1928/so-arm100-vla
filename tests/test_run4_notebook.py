"""Run 4 is the step-matched control for run 3: the two notebooks may differ only in image size and step cap."""
import ast
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def cells(name):
    with open(os.path.join(HERE, "..", "kaggle", name)) as f:
        return ["".join(c["source"]) for c in json.load(f)["cells"]]


def test_run4_differs_from_run3_only_in_size_and_cap():
    r3, r4 = cells("smolvla_run3.ipynb"), cells("smolvla_run4_control.ipynb")
    assert len(r3) == len(r4)
    diff = [(a, b) for a, b in zip(r3, r4) if a != b]
    assert len(diff) == 1
    a, b = (s.splitlines() for s in diff[0])
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    assert changed == [
        ("IMAGE_H, IMAGE_W = 192, 256   # recorded camera size; evaluation must render the same",
         "IMAGE_H, IMAGE_W = 96, 128   # recorded camera size; evaluation must render the same"),
        ("MAX_STEPS = 11625        # cap, to match an earlier run's step count",
         "MAX_STEPS = 8327        # cap, to match an earlier run's step count"),
    ]


def test_run5_differs_from_run4_only_in_layout_count_and_recording_seed():
    """Run 5 = run 4 with 80 instead of 40 layouts per pair, recorded with seed 2 (all new layouts)."""
    r4, r5 = cells("smolvla_run4_control.ipynb"), cells("smolvla_run5_layouts.ipynb")
    assert len(r4) == len(r5)
    changed = [(x, y) for a, b in zip(r4, r5) for x, y in zip(a.splitlines(), b.splitlines()) if x != y]
    assert [y.strip() for _, y in changed] == [
        "2. Records 80 successful scripted-expert episodes for each of the 9 training (task, colour) pairs,",
        "Every pair has its own cube layouts, none of them an evaluation scene (`--distinct-scenes --seed 2`).",
        "EPISODES_PER_PAIR = 80",
        '"--smolvla", "--distinct-scenes", "--seed", "2", "--height", str(IMAGE_H), "--width", str(IMAGE_W),',
    ]


def test_run5_scenes_are_new_and_apart_from_the_evaluation():
    """Recording seed 2, up to 3 attempts per kept episode: no scene of runs 2-4 (seed 1) and none of the
    evaluation seeds 9-11 (kaggle/make_eval_notebook.py), whatever the attempt count turns out to be."""
    from so_arm100_sim.record import scene_seed
    run5 = {scene_seed(2, i, k) for i in range(9) for k in range(3 * 80)}
    earlier = {scene_seed(1, i, k) for i in range(9) for k in range(3 * 40)}
    evaluation = {s * 10_007 + j for s in (9, 10, 11) for j in range(100)}
    assert len(run5) == 9 * 240 and not run5 & earlier and not run5 & evaluation


def test_run5_in_two_sessions_runs_the_same_cells():
    """Record + train = the one-session notebook, plus saving and loading the recording."""
    one, rec, train = (cells(f"smolvla_run5_{n}.ipynb")[1:] for n in ("layouts", "record", "train"))
    settings, gpu_info = one[0].split("\nprint(subprocess.run([\"nvidia-smi\"")      # a CPU machine has no nvidia-smi
    assert gpu_info and "nvidia-smi" not in "".join(rec)
    assert rec[:3] == [settings, one[1], one[3]] and len(rec) == 4     # settings, install, GL
    assert rec[3].startswith(one[4]) and "sim_smolvla" in rec[3][len(one[4]):]
    assert len(train) == len(one) and [i for i in range(len(one)) if train[i] != one[i]] == [4]
    assert "sim_smolvla.zip" in train[4] and "so_arm100_sim.record" not in "".join(train)
    for c in (rec[3], train[4]):
        ast.parse(c)
