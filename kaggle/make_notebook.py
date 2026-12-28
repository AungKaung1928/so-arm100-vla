"""Writes smolvla_finetune.ipynb (Kaggle, GPU T4, Internet on). Run: python kaggle/make_notebook.py
Run 3 (images 192x256, steps capped at run 2's 11,625):
  python kaggle/make_notebook.py --height 192 --width 256 --max-steps 11625 --out kaggle/smolvla_run3.ipynb

Run 5 (80 new layouts per pair, run 4's image size and step count):
  python kaggle/make_notebook.py --max-steps 8327 --episodes-per-pair 80 --seed 2 --out kaggle/smolvla_run5_layouts.ipynb

The same run in two sessions (recording needs no GPU, and both in one would pass Kaggle's 12 h limit, kaggle/RUN5_PLAN.md):
  add --stage record --out kaggle/smolvla_run5_record.ipynb      # CPU session, saves sim_smolvla.zip
  add --stage train  --out kaggle/smolvla_run5_train.ipynb       # GPU session, input = the output of the first

Kept as a script so the notebook is diffable and testable (tests/test_kaggle_notebook.py).
"""
import json
import os

SIM_REV = "ea9f95c"   # so-arm100-sim commit with `record --smolvla --distinct-scenes`
MUJOCO = "3.13.0"     # the version evaluation runs on (requirements.txt); unpinned, Kaggle took 4.1.0 and contacts differ
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_f32.py"), encoding="utf-8") as _f:
    TRAIN_F32 = _f.read()   # written to disk by the notebook: Kaggle has no checkout of this repository
COMBOS = " ".join(f"{p}:distractors" for p in (
    "reach:red reach:green reach:blue push:green push:blue "
    "lift:red lift:green pick_place:red pick_place:blue").split())
# instructions.TRAIN_COMBOS, all three cubes on the table as in so_arm100_vla/data.py
# and the bench (eval_language.py), so the colour in the instruction decides the target

MD = f"""# SmolVLA-base fine-tune on so-arm100-sim demonstrations (Kaggle T4)

Settings before **Save Version -> Save & Run All (Commit)**: Accelerator = GPU T4 x2 (one GPU is used), Internet = on.
Steps, expected times and the result check: `kaggle/RUNBOOK.md`.

What runs:
1. Python 3.12 venv (lerobot needs >= 3.12) with `lerobot[smolvla,training]==0.6.1` and so-arm100-sim @ `{SIM_REV}`.
2. Records 40 successful scripted-expert episodes for each of the 9 training (task, colour) pairs,
   with all three cubes on the table (distractors), in the smolvla_base layout (`record --smolvla`: cameras top/front/side -> camera1..3, 6-d state).
   Every pair has its own cube layouts, none of them an evaluation scene (`--distinct-scenes --seed 1`).
   Held-out pairs lift:blue, push:red, pick_place:green are never recorded.
3. Timing runs: 20 steps with the frozen VLM in float16, then float32, batch 32 -> 16 -> 8 until it fits; keeps the faster one.
   The trained weights are float32 in both (`kaggle/train_f32.py`).
4. Fine-tune from `lerobot/smolvla_base` for as many steps as fit in `TRAIN_HOURS` and the session.
5. Writes `/kaggle/working/smolvla_sim.zip` (last checkpoint weights + processors, logs). Download it; evaluation runs on the laptop CPU.

The venv, the dataset and the checkpoints live in `/kaggle/temp` (not saved): the saved output folder
`/kaggle/working` is capped at 20 GB and only needs the zip and the logs.

Measured before this notebook (laptop CPU, 4 threads, batch 2): 75-86 s/step, 100M of 450M params trainable.
First T4 run (2026-12-12, everything in bfloat16): batch 32, 13.5 s/step, 676 steps in 2.5 h."""

CELLS = [
    ("code", """import time
T_START = time.time()
TRAIN_HOURS = 8.0       # upper limit; shortened when recording took longer than planned
SESSION_HOURS = 11.0    # training ends by then: Kaggle stops a session at 12 h and keeps nothing
EPISODES_PER_PAIR = 40
IMAGE_H, IMAGE_W = 96, 128   # recorded camera size; evaluation must render the same
MAX_STEPS = None        # cap, to match an earlier run's step count
import os, sys, subprocess
os.environ["MUJOCO_GL"] = "egl"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # T4 x2: one process, one GPU
os.makedirs("/kaggle/temp", exist_ok=True)
print(sys.version)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout)"""),
    ("code", f"""%%bash
set -e
pip -q install uv
uv venv -q -p 3.12 /kaggle/temp/venv
uv pip -q install -p /kaggle/temp/venv/bin/python "lerobot[smolvla,training]==0.6.1" \\
  "so-arm100-sim[lerobot] @ git+https://github.com/AungKaung1928/so-arm100-sim@{SIM_REV}" "mujoco=={MUJOCO}"
/kaggle/temp/venv/bin/python -c "import lerobot, so_arm100_sim, torch; print(torch.__version__, torch.cuda.is_available())\""""),
    ("code", f"""SRC = {TRAIN_F32!r}
with open("/kaggle/temp/train_f32.py", "w") as f:   # kaggle/train_f32.py of the repository
    f.write(SRC)"""),
    ("code", """# GL check: EGL first; fall back to OSMesa (apt is fine on Kaggle, not on the laptop)
PY = "/kaggle/temp/venv/bin/python"
def gl_ok(backend):
    env = dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    r = subprocess.run([PY, "-c", "from so_arm100_sim import render; print(render.available())"],
                       capture_output=True, text=True, env=env)
    return r.stdout.strip().endswith("True")
if not gl_ok("egl"):
    subprocess.run("apt-get -qq update && apt-get -qq install -y libosmesa6 > /dev/null",
                   shell=True, check=True)   # image apt lists may be empty
    os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = os.environ["MUJOCO_GL"]
assert gl_ok(os.environ["MUJOCO_GL"]), "no GL backend"
print("GL:", os.environ["MUJOCO_GL"])"""),
    ("code", f"""import time
DS = "/kaggle/temp/data/sim_smolvla"
t0 = time.time()
subprocess.run([PY, "-m", "so_arm100_sim.record", "--root", DS, "--repo-id", "local/sim_smolvla",
                "--smolvla", "--distinct-scenes", "--seed", "1", "--height", str(IMAGE_H), "--width", str(IMAGE_W),
                "--episodes", str(EPISODES_PER_PAIR), "--tasks", *"{COMBOS}".split()],
               check=True)
print(f"recording wall {{time.time() - t0:.0f}} s")
print(open(DS + "/recording_log.json").read())"""),
    ("code", """import math, re, shutil
def train(steps, batch, out, log, extra=(), vlm="float16"):
    cmd = [PY, "/kaggle/temp/train_f32.py", "--policy.path=lerobot/smolvla_base",
           "--dataset.repo_id=local/sim_smolvla", f"--dataset.root={DS}",
           "--policy.push_to_hub=false", "--policy.device=cuda", "--wandb.enable=false",
           f"--batch_size={batch}", f"--steps={steps}", f"--output_dir={out}", *extra]
    with open(log, "w") as f:   # on disk while it runs: the log survives a killed session
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                            env=dict(os.environ, VLM_DTYPE=vlm)).returncode
    return rc, open(log).read()

def s_per_step(log):
    # one log line per step (--log_freq=1): wall time of a step = update + wait for the batch
    v = [float(u) + float(d) for u, d in re.findall(r"updt_s:([0-9.]+) data_s:([0-9.]+)", log)]
    return sum(v[2:]) / len(v[2:]) if len(v) > 2 else float("nan")   # skip warm-up steps

# Time the frozen VLM in float16 and in float32 (the first run's bfloat16 took 13.5 s/step) and
# keep the one with the most samples per second whose losses are all finite.
best = None
for vlm in ("float16", "float32"):
    for batch in (32, 16, 8):
        shutil.rmtree("/kaggle/temp/timing", ignore_errors=True)
        rc, log = train(20, batch, "/kaggle/temp/timing", f"/kaggle/working/timing_{vlm}.log",
                        ["--log_freq=1", "--save_checkpoint=false"], vlm)
        losses = [float(x) for x in re.findall(r" loss:([0-9.]+|nan|inf)", log)]
        if rc == 0 and losses and all(math.isfinite(x) for x in losses):
            sps = s_per_step(log)
            print(f"VLM {vlm}, batch {batch}: {sps:.3f} s/step, {batch / sps:.1f} samples/s")
            if best is None or batch / sps > best[0]:
                best = (batch / sps, vlm, batch, sps)
            break
        print(f"VLM {vlm}, batch {batch} failed:", log[-400:])
assert best, "every timing run failed: read /kaggle/working/timing_*.log"
_, VLM, BATCH, SPS = best
hours = min(TRAIN_HOURS, SESSION_HOURS - (time.time() - T_START) / 3600)
STEPS = int(hours * 3600 / SPS)
if MAX_STEPS:
    STEPS = min(STEPS, MAX_STEPS)
print(f"Kaggle T4: VLM {VLM}, batch {BATCH}, {SPS:.3f} s/step -> {STEPS} steps in {hours:.1f} h")"""),
    ("code", """OUT = "/kaggle/temp/train"
shutil.rmtree(OUT, ignore_errors=True)
rc, log = train(STEPS, BATCH, OUT, "/kaggle/working/train.log",
                [f"--save_freq={max(STEPS // 5, 100)}", "--log_freq=50"], VLM)
print(rc, log[-1500:])
assert rc == 0, "training failed: read /kaggle/working/train.log\""""),
    ("code", """import zipfile
# Weights + processors only (optimizer state stays on Kaggle). `last` is a symlink: resolve it.
SRC = os.path.realpath(OUT + "/checkpoints/last/pretrained_model")
ZIP = "/kaggle/working/smolvla_sim.zip"
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:   # float weights do not compress
    for root, _, files in os.walk(SRC):
        for name in files:
            path = os.path.join(root, name)
            z.write(path, os.path.join("train/checkpoints/last/pretrained_model", os.path.relpath(path, SRC)))
    z.write(DS + "/recording_log.json", "train/recording_log.json")
    z.write("/kaggle/working/train.log", "train/train.log")
names = zipfile.ZipFile(ZIP).namelist()
assert "train/checkpoints/last/pretrained_model/model.safetensors" in names, names
print(len(names), "files,", os.path.getsize(ZIP) // 2**20, "MB ->", ZIP)"""),
]

MD_RECORD = """# Demonstrations for a SmolVLA fine-tune, recorded in a CPU session

Settings: Accelerator = None, Internet = on. The output `sim_smolvla.zip` is the input of the training notebook.
Why two sessions: `kaggle/RUN5_PLAN.md`."""
MD_TRAIN = """# SmolVLA-base fine-tune on demonstrations recorded in another notebook (Kaggle T4)

Settings: Accelerator = GPU T4 x2 (one GPU is used), Internet = on, Input = the recording notebook whose output holds
`sim_smolvla.zip`. Why two sessions, and the evaluation rule: `kaggle/RUN5_PLAN.md`."""
SAVE_DATA = """
import shutil
print(shutil.make_archive("/kaggle/working/sim_smolvla", "zip", DS))"""
LOAD_DATA = """import glob, json, shutil
DS = "/kaggle/temp/data/sim_smolvla"
zips = glob.glob("/kaggle/input/**/sim_smolvla.zip", recursive=True)
assert len(zips) == 1, f"attach exactly one recording notebook as input: {zips}"
shutil.unpack_archive(zips[0], DS)
with open(DS + "/meta/info.json") as f:
    n = json.load(f)["total_episodes"]
print(n, "episodes")
assert n == 9 * EPISODES_PER_PAIR, "the recording is not complete\""""
GPU_INFO = """
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout)"""      # the program is missing on a CPU machine
RECORD, TRAIN = 4, (2, 5, 6, 7)     # places in CELLS: the recording cell, the cells only training needs


def stage_cells(stage):
    if stage == "all":
        return MD, CELLS
    if stage == "record":
        cells = [(kind, src.replace(GPU_INFO, "")) for kind, src in CELLS]
        cells[RECORD] = ("code", cells[RECORD][1] + SAVE_DATA)
        return MD_RECORD, [c for i, c in enumerate(cells) if i not in TRAIN]
    return MD_TRAIN, [("code", LOAD_DATA) if i == RECORD else c for i, c in enumerate(CELLS)]


def build(height=96, width=128, max_steps=None, episodes=40, seed=1, stage="all"):
    md, stage_code = stage_cells(stage)
    md = (md.replace("Records 40 successful", f"Records {episodes} successful")
            .replace("--distinct-scenes --seed 1", f"--distinct-scenes --seed {seed}"))
    cells = [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)}]
    for i, (kind, src) in enumerate(stage_code):
        if i == 0:
            src = (src.replace("IMAGE_H, IMAGE_W = 96, 128", f"IMAGE_H, IMAGE_W = {height}, {width}")
                      .replace("MAX_STEPS = None", f"MAX_STEPS = {max_steps}")
                      .replace("EPISODES_PER_PAIR = 40", f"EPISODES_PER_PAIR = {episodes}"))
        src = src.replace('"--distinct-scenes", "--seed", "1"', f'"--distinct-scenes", "--seed", "{seed}"')
        cells.append({"cell_type": kind, "metadata": {}, "execution_count": None,
                      "outputs": [], "source": src.splitlines(True)})
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--episodes-per-pair", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1, help="recording seed: scenes seed * 100_000 + pair * 1_000 + attempt")
    ap.add_argument("--stage", choices=["all", "record", "train"], default="all")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "smolvla_finetune.ipynb"))
    a = ap.parse_args()
    path = a.out
    with open(path, "w") as f:
        json.dump(build(a.height, a.width, a.max_steps, a.episodes_per_pair, a.seed, a.stage), f, indent=1)
    print(path)
