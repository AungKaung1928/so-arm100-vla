"""Training facts of the SmolVLA fine-tunes, from the logs Kaggle saved.

    python kaggle/train_summary.py <folder with run1/ run2/ ...> --out runs/smolvla_train_runs.json

Each folder holds `train.log` (output file of the training notebook) and `notebook.log` (its printed log).
"""
import argparse
import json
import os
import re
from datetime import datetime


def summary(folder):
    with open(os.path.join(folder, "train.log")) as f:
        log = f.read()
    with open(os.path.join(folder, "notebook.log")) as f:
        note = f.read()
    stamp = lambda text: datetime.strptime(re.search(r"INFO (\S+ \S+) \S+ " + text, log)[1], "%Y-%m-%d %H:%M:%S")
    loss = [float(x) for x in re.findall(r" loss:([0-9.]+)", log)]        # one line per 50 steps
    last = lambda key: int(re.findall(rf'"{key}": (\d+)', note)[-1])      # the totals close recording_log.json
    timing = re.findall(r"VLM (float\d+), batch \d+: ([0-9.]+) s/step", note)
    return {"date": f"{stamp('Start offline'):%Y-%m-%d}", "steps": int(re.search(r"-> (\d+) steps in", note)[1]),
            "episodes": last("episodes"), "frames": last("frames"),
            "timing_s_per_step": {k: float(v) for k, v in timing},
            "train_h": round((stamp("End of training") - stamp("Start offline")).total_seconds() / 3600, 2),
            "log_lines": len(loss), "loss_step_50": loss[0], "loss_last_line": loss[-1]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = {r: summary(os.path.join(a.folder, r)) for r in sorted(os.listdir(a.folder)) if r.startswith("run")}
    with open(a.out, "w") as f:
        json.dump(d, f, indent=1)
    print(json.dumps(d, indent=1))
