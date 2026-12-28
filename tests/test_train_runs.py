"""The training facts of SmolVLA runs 1-4 in the README and docs/RESULTS.md match runs/smolvla_train_runs.json
(written from the Kaggle logs by kaggle/train_summary.py)."""
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


RUNS = json.loads(read("runs", "smolvla_train_runs.json"))


def test_training_facts_in_the_pages():
    results, readme = " ".join(read("docs", "RESULTS.md").split()), read("README.md")
    r1, r2, r3, r4 = (RUNS[f"run{i}"] for i in (1, 2, 3, 4))
    epochs = lambda r: round(r["steps"] * 32 / r["frames"])                  # batch 32
    hours, minutes = divmod(round(r2["train_h"] * 60), 60)
    for want in (
        f"{r1['steps']} steps at batch 32 on one T4 ({r1['date']}), training loss {r1['loss_step_50']} at step 50 and "
        f"{r1['loss_last_line']} at step {50 * r1['log_lines']}.",
        f"float16 ({r2['timing_s_per_step']['float16']:.2f} s per step, against {r2['timing_s_per_step']['float32']:.2f} s in float32",
        f"({r2['episodes']} episodes, {r2['frames']:,} frames; no cube layout shared",
        f"{r2['steps']:,} steps at batch 32, about {epochs(r2)} epochs, in {hours} h {minutes:02d} m; training loss "
        f"{r2['loss_step_50']} at step 50 and {r2['loss_last_line']} at the end.",
        f"Trained {r3['date']} on one T4", f"Trained {r4['date']} on one T4",
        f"{r3['episodes']} episodes ({r3['frames']:,} frames) as run 2",
        f"{r3['timing_s_per_step']['float16']:.2f} s per step at batch 32, so its 8 h budget gave {r3['steps']:,} steps "
        f"(about {epochs(r3)} epochs), not run 2's {r2['steps']:,}.",
        f"{1 - r3['steps'] / r2['steps']:.0%} fewer steps".replace("%", " %"),
        f"Training loss {r3['loss_step_50']} at step 50 and {r3['loss_last_line']} at the end (run 2: {r2['loss_last_line']} after {r2['steps']:,} steps)",
        f"{r4['steps']:,} steps, everything else identical (same {r4['episodes']} episodes, {r4['frames']:,} frames)",
        f"Training loss {r4['loss_step_50']} at step 50 and {r4['loss_last_line']} at the end, against run 3's "
        f"{r3['loss_step_50']} and {r3['loss_last_line']}",
    ):
        assert want in results, want
    for want in (f"Run 1, {r1['steps']} steps on a Kaggle T4", f"{r2['steps']:,} steps, {r2['train_h']:.0f} h on a T4",
                 f"stopped it at {r3['steps']:,} steps", f"at the same {r4['steps']:,} steps as a control"):
        assert want in readme, want


def test_run5_training_facts_in_the_plan():
    plan = " ".join(read("kaggle", "RUN5_PLAN.md").split())
    r4, r5 = RUNS["run4"], RUNS["run5"]
    epochs = lambda r: round(r["steps"] * 32 / r["frames"])
    assert r5["steps"] == r4["steps"] == 50 * r5["log_lines"] + 27
    for want in (
        f"{r5['episodes']} episodes, {r5['frames']:,} frames",
        f"all {r5['steps']:,} steps, so the comparison with run 4 is at equal steps. {r5['train_h']} h, "
        f"about {epochs(r5)} epochs (run 4: about {epochs(r4)}).",
        f"Training loss {r5['loss_step_50']} at step 50 and {r5['loss_last_line']} at the end; run 4 ended at {r4['loss_last_line']}",
    ):
        assert want in plan, want


def test_summary_reads_a_log(tmp_path):
    spec = importlib.util.spec_from_file_location("train_summary", os.path.join(ROOT, "kaggle", "train_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "train.log").write_text(
        "x INFO 2026-01-01 23:00:00 ot_train.py:597 Start offline training\nstep:50 loss:0.700 a\nstep:100 loss:0.100 b\n"
        "INFO 2026-01-02 01:30:00 ot_train.py:770 End of training\n")
    (tmp_path / "notebook.log").write_text(
        '[1s] "frames": 5,\n[1s] "episodes": 9,\n[1s] "frames": 70,\n[2s] VLM float16, batch 32: 2.5 s/step, 1 samples/s\n'
        "[2s] Kaggle T4: VLM float16, batch 32, 2.5 s/step -> 100 steps in 8.0 h\n")
    assert mod.summary(tmp_path) == {
        "date": "2026-01-01", "steps": 100, "episodes": 9, "frames": 70, "timing_s_per_step": {"float16": 2.5},
        "train_h": 2.5, "log_lines": 2, "loss_step_50": 0.7, "loss_last_line": 0.1}
