"""Writes smolvla_eval.ipynb (Kaggle, GPU T4, Internet on): eval_smolvla_ft.py on a fine-tune's checkpoint.
Run: python kaggle/make_eval_notebook.py

The checkpoint comes from the training notebook's saved output: attach that notebook as an input
(Add Input -> Notebooks), the zip is then under /kaggle/input. Output: smolvla_eval.json + eval.log.
The laptop CPU needs about 3 s per 50-step chunk, so the many-episode table is run here.
"""
import json
import os

from make_notebook import MUJOCO, SIM_REV

VLA_REV = "8bae718"   # so_arm100_vla package (splits, image size); eval_smolvla_ft.py itself is written by the notebook
EPISODES, SEEDS, FIRST_SEED = 10, 3, 9   # 30 episodes per (split, pair); seeds 9-11, see eval_language.FIRST_SEED
HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "eval_smolvla_ft.py"), encoding="utf-8") as _f:
    EVAL = _f.read()      # Kaggle has no checkout of this repository

MD = f"""# SmolVLA fine-tune: closed-loop evaluation on a Kaggle T4

Settings: Accelerator = GPU T4 x2 (one GPU is used), Internet = on, Input = the training notebook whose
output holds `smolvla_sim.zip`.

What runs: `eval_smolvla_ft.py --device cuda --episodes {EPISODES} --seeds {SEEDS} --first-seed {FIRST_SEED}`,
splits seen, combo (held-out pairs), paraphrase: {EPISODES * SEEDS} episodes per (split, pair) on cube layouts
that are not recording scenes of the fine-tune (the script checks it against `recording_log.json` and stops otherwise).
so-arm100-sim @ `{SIM_REV}`, MuJoCo {MUJOCO}, lerobot 0.6.1: the versions of the laptop evaluation.
`smolvla_eval.json` is rewritten after every cell, so a stopped session keeps the finished ones."""

CELLS = [
    ("code", """import glob, os, subprocess, sys, time, zipfile
T_START = time.time()
os.environ["MUJOCO_GL"] = "egl"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.makedirs("/kaggle/temp", exist_ok=True)
print(sys.version)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout)"""),
    ("code", f"""%%bash
set -e
pip -q install uv
uv venv -q -p 3.12 /kaggle/temp/venv
uv pip -q install -p /kaggle/temp/venv/bin/python "lerobot[smolvla]==0.6.1" \\
  "so-arm100-sim[lerobot] @ git+https://github.com/AungKaung1928/so-arm100-sim@{SIM_REV}" "mujoco=={MUJOCO}"
uv pip -q install -p /kaggle/temp/venv/bin/python --no-deps \\
  "so-arm100-vla @ git+https://github.com/AungKaung1928/so-arm100-vla@{VLA_REV}"
/kaggle/temp/venv/bin/python -c "import lerobot, so_arm100_sim, so_arm100_vla, torch, mujoco; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__)\""""),
    ("code", f"""SRC = {EVAL!r}
with open("/kaggle/temp/eval_smolvla_ft.py", "w") as f:   # eval_smolvla_ft.py of the repository
    f.write(SRC)"""),
    ("code", """PY = "/kaggle/temp/venv/bin/python"
def gl_ok(backend):
    env = dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    r = subprocess.run([PY, "-c", "from so_arm100_sim import render; print(render.available())"],
                       capture_output=True, text=True, env=env)
    return r.stdout.strip().endswith("True")
if not gl_ok("egl"):
    subprocess.run("apt-get -qq update && apt-get -qq install -y libosmesa6 > /dev/null", shell=True, check=True)
    os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = os.environ["MUJOCO_GL"]
assert gl_ok(os.environ["MUJOCO_GL"]), "no GL backend"
print("GL:", os.environ["MUJOCO_GL"])"""),
    ("code", """zips = sorted(glob.glob("/kaggle/input/**/smolvla_sim.zip", recursive=True))
assert len(zips) == 1, f"attach exactly one training notebook as input: {zips}"
print(zips[0], os.path.getsize(zips[0]) // 2**20, "MB")
zipfile.ZipFile(zips[0]).extractall("/kaggle/temp/run")
CKPT = "/kaggle/temp/run/train/checkpoints/last/pretrained_model"
print(open("/kaggle/temp/run/train/train.log").read()[-300:])"""),
    ("code", f"""cmd = [PY, "-u", "/kaggle/temp/eval_smolvla_ft.py", "--ckpt", CKPT, "--device", "cuda",
       "--episodes", "{EPISODES}", "--seeds", "{SEEDS}", "--first-seed", "{FIRST_SEED}",
       "--splits", "seen", "combo", "paraphrase", "--out", "/kaggle/working/smolvla_eval.json"]
t0 = time.time()
with open("/kaggle/working/eval.log", "w") as f:   # on disk while it runs
    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
print(rc, f"evaluation wall {{time.time() - t0:.0f}} s")
print(open("/kaggle/working/eval.log").read()[-3000:])
assert rc == 0, "evaluation failed: read /kaggle/working/eval.log\""""),
]


def build():
    cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)}]
    for kind, src in CELLS:
        cells.append({"cell_type": kind, "metadata": {}, "execution_count": None,
                      "outputs": [], "source": src.splitlines(True)})
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    path = os.path.join(HERE, "smolvla_eval.ipynb")
    with open(path, "w") as f:
        json.dump(build(), f, indent=1)
    print(path)
