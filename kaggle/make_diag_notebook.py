"""Writes smolvla_diag.ipynb (Kaggle, CPU, Internet on): the joint error of a fine-tune, `diag_contact.py model`.
Run: python kaggle/make_diag_notebook.py

Runs 1-4 were measured on the laptop CPU. The policy starts each chunk from random noise, and the CPU and the GPU
draw different noise from one seed, so this stays on the CPU, with the laptop's package versions.
Attach one training notebook as input. Attaching run 4's repeats a published measurement: a check of the setup.
"""
import json
import os

from make_eval_notebook import CELLS as EVAL_CELLS
from make_notebook import MUJOCO, SIM_REV

VLA_REV = "d9fe03c"   # this repository: diag_contact.py, eval_smolvla_ft.py and the package
HERE = os.path.dirname(os.path.abspath(__file__))
MD = f"""# SmolVLA fine-tune: joint error on training demonstrations and on new cube layouts

Settings: Accelerator = none, Internet = on, Input = the training notebook whose output holds `smolvla_sim.zip`.

What runs: `diag_contact.py model --episodes 5 --closed 1 --replan 50 10` of so-arm100-vla @ `{VLA_REV}`, the command
used for runs 2-4: 15 action chunks per cell, then one closed-loop episode per task and replanning interval.
so-arm100-sim @ `{SIM_REV}`, MuJoCo {MUJOCO}, lerobot 0.6.1."""
GL, UNZIP = (next(c for c in EVAL_CELLS if mark in c[1]) for mark in ("def gl_ok", "smolvla_sim.zip"))
CELLS = [
    ("code", """import glob, os, subprocess, sys, time, zipfile
os.environ["MUJOCO_GL"] = "egl"
os.makedirs("/kaggle/temp", exist_ok=True)
print(sys.version, os.cpu_count(), "CPUs")"""),
    ("code", f"""%%bash
set -e
pip -q install uv
uv venv -q -p 3.12 /kaggle/temp/venv
uv pip -q install -p /kaggle/temp/venv/bin/python "lerobot[smolvla]==0.6.1" "torch==2.11.0" "transformers==5.5.4" \\
  "so-arm100-sim[lerobot] @ git+https://github.com/AungKaung1928/so-arm100-sim@{SIM_REV}" "mujoco=={MUJOCO}"
git clone -q https://github.com/AungKaung1928/so-arm100-vla /kaggle/temp/vla
git -C /kaggle/temp/vla checkout -q {VLA_REV}
uv pip -q install -p /kaggle/temp/venv/bin/python --no-deps /kaggle/temp/vla
/kaggle/temp/venv/bin/python -c "import torch, mujoco, transformers; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__, transformers.__version__)\""""),
    GL,
    UNZIP,
    ("code", """cmd = [PY, "-u", "diag_contact.py", "model", "--ckpt", CKPT, "--recording-log", "/kaggle/temp/run/train/recording_log.json",
       "--episodes", "5", "--closed", "1", "--replan", "50", "10", "--out", "/kaggle/working/smolvla_diag_model.json"]
t0 = time.time()
with open("/kaggle/working/diag.log", "w") as f:   # on disk while it runs
    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd="/kaggle/temp/vla").returncode
print(rc, f"wall {time.time() - t0:.0f} s")
print(open("/kaggle/working/diag.log").read()[-5000:])
assert rc == 0, "failed: read /kaggle/working/diag.log\""""),
]


def build():
    cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)}]
    cells += [{"cell_type": kind, "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(True)}
              for kind, src in CELLS]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    path = os.path.join(HERE, "smolvla_diag.ipynb")
    with open(path, "w") as f:
        json.dump(build(), f, indent=1)
    print(path)
