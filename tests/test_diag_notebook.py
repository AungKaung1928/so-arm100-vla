"""The Kaggle joint error notebook is generated: it parses, is current, and runs the command and versions used for runs 2-4."""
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
