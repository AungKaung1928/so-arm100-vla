"""Run 4 is the step-matched control for run 3: the two notebooks may differ only in image size and step cap."""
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
