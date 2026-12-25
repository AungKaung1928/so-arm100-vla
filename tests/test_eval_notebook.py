"""The Kaggle evaluation notebook is generated: it parses, carries the repository's eval script, and
evaluates on the versions and seeds the README states."""
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kaggle"))
import make_eval_notebook as mk  # noqa: E402


def code():
    return ["".join(c["source"]) for c in mk.build()["cells"] if c["cell_type"] == "code"]


def test_python_cells_parse_and_the_file_is_current():
    for src in code():
        if not src.startswith("%%bash"):
            ast.parse(src)
    with open(os.path.join(HERE, "..", "kaggle", "smolvla_eval.ipynb")) as f:
        assert json.load(f) == mk.build()            # regenerate after editing eval_smolvla_ft.py


def test_notebook_writes_the_repository_eval_script():
    ns = {}
    src = next(s for s in code() if s.startswith("SRC = "))
    exec(src.split("\nwith open")[0], ns)
    with open(os.path.join(HERE, "..", "eval_smolvla_ft.py")) as f:
        assert ns["SRC"] == f.read()


def test_versions_and_seeds():
    import eval_language
    bash = next(s for s in code() if s.startswith("%%bash"))
    with open(os.path.join(HERE, "..", "requirements.txt")) as f:
        req = f.read()
    assert f"mujoco=={mk.MUJOCO}" in bash and f"mujoco=={mk.MUJOCO}" in req
    assert "lerobot[smolvla]==0.6.1" in bash and "lerobot[smolvla,dataset]==0.6.1" in req
    assert f"so-arm100-sim@{mk.SIM_REV}" in bash and f"so-arm100-sim.git@{mk.SIM_REV}" in req
    assert mk.FIRST_SEED == eval_language.FIRST_SEED
    run = next(s for s in code() if s.startswith("cmd = "))
    assert f'"--episodes", "{mk.EPISODES}", "--seeds", "{mk.SEEDS}", "--first-seed", "{mk.FIRST_SEED}"' in run
    assert '"--device", "cuda"' in run
