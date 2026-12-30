"""The Kaggle joint error notebook is generated: it parses, is current, and runs the command and versions used for runs 2-4; its results match RESULTS.md."""
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kaggle"))
import make_diag_notebook as mk  # noqa: E402

CODE = ["".join(c["source"]) for c in mk.build()["cells"] if c["cell_type"] == "code"]


def test_python_cells_parse_and_the_file_is_current():
    for src in CODE:
        if not src.startswith("%%bash"):
            ast.parse(src)
    with open(os.path.join(HERE, "..", "kaggle", "smolvla_diag.ipynb")) as f:
        assert json.load(f) == mk.build()


def test_command_and_versions():
    bash = next(s for s in CODE if s.startswith("%%bash"))
    with open(os.path.join(HERE, "..", "requirements.txt")) as f:
        req = f.read()
    assert f"mujoco=={mk.MUJOCO}" in bash and f"mujoco=={mk.MUJOCO}" in req
    assert f"so-arm100-sim@{mk.SIM_REV}" in bash and f"so-arm100-sim.git@{mk.SIM_REV}" in req
    run = next(s for s in CODE if s.startswith("cmd = "))
    assert '"--episodes", "5", "--closed", "1", "--replan", "50", "10"' in run and "cuda" not in run


def test_run5_joint_error_section():
    """Tables and sentences of run 5's joint error, and the repeat of run 4 on the same Kaggle setup."""
    root = os.path.join(HERE, "..")

    def load(name):
        with open(os.path.join(root, "runs", f"smolvla_{name}.json")) as f:
            return json.load(f)
    with open(os.path.join(root, "docs", "RESULTS.md"), encoding="utf-8") as f:
        section = f.read().split("#### Run 5:", 1)[1]
    r4, again, r5 = load("run4_diag_model"), load("run4_diag_model_kaggle"), load("run5_diag_model")
    e4, ek, e5 = (r["abs_error_deg"] for r in (r4, again, r5))
    pairs = ("reach:red", "push:green", "lift:red", "pick_place:red")
    assert r5["mujoco"] == again["mujoco"] == r4["mujoco"] and all(c["chunks"] == 15 for c in e5.values())
    for p in pairs:
        cells = [e5[f"{p}/{where}"][m] for where in ("training", "new") for m in ("first10", "chunk")]
        assert f"| `{p}` | " + " | ".join(f"{v:.2f}°" for v in cells) + " |" in section
        assert e5[f"{p}/new"]["hold_still"] == e4[f"{p}/new"]["hold_still"]   # same new scenes for both runs
        assert e5[f"{p}/training"]["hold_still"] != e4[f"{p}/training"]["hold_still"]
    for key, (e,) in r5["closed_loop"].items():
        assert f"| `{key}` | {int(e['success'])}/1 | {int(e['grasped'])}/1 | {e['closest_cm']:.1f} cm |" in section
    gain = {m: [e4[f"{p}/new"][m] - e5[f"{p}/new"][m] for p in pairs] for m in ("chunk", "first10")}
    lower = {m: sum(g > 0 for g in v) for m, v in gain.items()}
    assert (f"full-chunk error is lower than run 4's in {lower['chunk']} of 4 cells, by {min(gain['chunk']):.2f}° to "
            f"{max(gain['chunk']):.2f}°;\nits first10 error is lower in {lower['first10']} of 4") in section

    assert e4.keys() == ek.keys() and all(e4[k]["hold_still"] == ek[k]["hold_still"] for k in e4)
    worst = max(abs(e4[k][m] - ek[k][m]) for k in e4 for m in ("first10", "chunk"))
    apart = 0.0
    for key, (e,) in r4["closed_loop"].items():
        (k,) = again["closed_loop"][key]
        assert (e["seed"], e["success"], e["grasped"]) == (k["seed"], k["success"], k["grasped"])
        apart = max(apart, abs(e["closest_cm"] - k["closest_cm"]))
    assert f"chunk errors within {worst:.2f}° of the\nlaptop's" in section
    assert f"distances within {apart:.1f} cm" in section
