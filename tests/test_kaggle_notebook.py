"""The Kaggle notebook is generated; check it builds, parses, and records only training pairs."""
import ast
import importlib.util
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_notebook",
                                              os.path.join(HERE, "..", "kaggle", "make_notebook.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)


def test_python_cells_parse():
    nb = mk.build()
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    py = [c for c in code if not c.startswith("%%bash")]
    assert len(py) >= 4
    for src in py:
        ast.parse(src)


def test_records_exactly_the_training_pairs():
    I = pytest.importorskip("so_arm100_sim.instructions")
    specs = mk.COMBOS.split()
    assert all(s.endswith(":distractors") for s in specs)   # same scenes as data.py and the bench
    combos = [tuple(s.split(":")[:2]) for s in specs]
    assert combos == list(I.TRAIN_COMBOS)
    assert not set(combos) & set(I.HELDOUT_COMBOS)


def _train_cell():
    return next("".join(c["source"]) for c in mk.build()["cells"]
                if "def s_per_step" in "".join(c["source"]))


def test_s_per_step_is_update_plus_data_wait_after_warmup():
    ns = {}
    exec(_train_cell().split("best = None")[0], ns)   # defs only, no training
    log = ("updt_s:80.0 data_s:5.0 x updt_s:9.0 data_s:1.0 y "
           "updt_s:1.0 data_s:0.5 z updt_s:3.0 data_s:1.5")
    assert ns["s_per_step"](log) == pytest.approx(3.0)


def test_s_per_step_reads_a_real_lerobot_log_line():
    lu = pytest.importorskip("lerobot.utils.logging_utils")
    meters = {"update_s": lu.AverageMeter("updt_s", ":.3f"), "dataloading_s": lu.AverageMeter("data_s", ":.3f")}
    tracker = lu.MetricsTracker(8, 100, 10, meters)
    lines = []
    for u, d in ((9.0, 9.0), (9.0, 9.0), (0.7, 0.1), (0.9, 0.3)):
        tracker.update_s, tracker.dataloading_s = u, d
        lines.append(str(tracker))
        tracker.reset_averages()
    ns = {}
    exec(_train_cell().split("best = None")[0], ns)
    assert ns["s_per_step"]("\n".join(lines)) == pytest.approx(1.0)


def test_only_the_zip_and_logs_land_in_the_saved_output_folder():
    code = "".join("".join(c["source"]) for c in mk.build()["cells"] if c["cell_type"] == "code")
    saved = set(re.findall(r"/kaggle/working/[\w./]+", code))
    assert saved == {"/kaggle/working/smolvla_sim.zip", "/kaggle/working/train.log",
                     "/kaggle/working/timing_"}   # venv, data, checkpoints: /kaggle/temp (20 GB cap)


def test_committed_notebook_is_the_generated_one():
    with open(os.path.join(HERE, "..", "kaggle", "smolvla_finetune.ipynb")) as f:
        assert json.load(f) == mk.build()


def test_zip_cell_packs_the_checkpoint_behind_the_last_symlink(tmp_path):
    import zipfile
    out, ds, work = tmp_path / "train", tmp_path / "ds", tmp_path / "working"
    model = out / "checkpoints" / "000020" / "pretrained_model"
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"w" * 10)
    (model / "config.json").write_text("{}")
    (out / "checkpoints" / "000020" / "training_state").mkdir()
    (out / "checkpoints" / "000020" / "training_state" / "optimizer.safetensors").write_bytes(b"o")
    (out / "checkpoints" / "last").symlink_to("000020")          # as lerobot's update_last_checkpoint
    ds.mkdir(); (ds / "recording_log.json").write_text("{}")
    work.mkdir(); (work / "train.log").write_text("step:1")
    src = next("".join(c["source"]) for c in mk.build()["cells"] if "zipfile" in "".join(c["source"]))
    exec(src.replace("/kaggle/working", str(work)), {"os": os, "OUT": str(out), "DS": str(ds)})
    names = set(zipfile.ZipFile(work / "smolvla_sim.zip").namelist())
    assert names == {"train/checkpoints/last/pretrained_model/model.safetensors",
                     "train/checkpoints/last/pretrained_model/config.json",
                     "train/recording_log.json", "train/train.log"}   # no optimizer state


def _run_timing_cell(tmp_path, outcome, started_h_ago=0.0, max_steps=None):
    """The whole timing cell with training replaced. outcome(vlm, batch) -> (loss, s/step) or None = out of memory."""
    import time
    calls = []

    class Sub:
        STDOUT = None

        @staticmethod
        def run(cmd, stdout, stderr, env):
            batch = int(next(a for a in cmd if a.startswith("--batch_size=")).split("=")[1])
            calls.append((env["VLM_DTYPE"], batch))
            res = outcome(*calls[-1])
            if res is None:
                stdout.write("torch.OutOfMemoryError: CUDA out of memory")
                return type("R", (), {"returncode": 1})()
            stdout.write("\n".join(f"step:{i} loss:{res[0]} updt_s:{res[1]:.3f} data_s:0.000" for i in range(20)))
            return type("R", (), {"returncode": 0})()

    ns = {"PY": "/venv/bin/python", "DS": "/ds", "TRAIN_HOURS": 8.0, "SESSION_HOURS": 11.0, "MAX_STEPS": max_steps, "subprocess": Sub,
          "os": os, "time": time, "T_START": time.time() - 3600 * started_h_ago}
    exec(_train_cell().replace("/kaggle/working", str(tmp_path)).replace("/kaggle/temp", str(tmp_path)), ns)
    return calls, ns


def test_timing_cell_falls_back_on_a_failed_batch_and_keeps_the_faster_dtype(tmp_path):
    calls, ns = _run_timing_cell(tmp_path, lambda vlm, b: None if b == 32 else ("0.1", 1.0 if vlm == "float16" else 2.0))
    assert calls == [("float16", 32), ("float16", 16), ("float32", 32), ("float32", 16)]
    assert (ns["VLM"], ns["BATCH"], ns["STEPS"]) == ("float16", 16, 28_800)      # 8 h at 1.0 s per step
    assert "updt_s" in (tmp_path / "timing_float16.log").read_text()


def test_timing_cell_rejects_a_dtype_whose_loss_is_not_finite(tmp_path):
    _, ns = _run_timing_cell(tmp_path, lambda vlm, b: ("nan", 1.0) if vlm == "float16" else ("0.1", 4.0))
    assert (ns["VLM"], ns["BATCH"], ns["STEPS"]) == ("float32", 32, 7200)


def test_slow_recording_shortens_training_to_fit_the_session(tmp_path):
    _, ns = _run_timing_cell(tmp_path, lambda vlm, b: ("0.1", 1.0), started_h_ago=5.0)
    assert 21_500 < ns["STEPS"] <= 21_600                                         # 11 h - 5 h


def test_max_steps_caps_training_at_an_earlier_runs_step_count(tmp_path):
    _, ns = _run_timing_cell(tmp_path, lambda vlm, b: ("0.1", 1.0), max_steps=11_625)
    assert ns["STEPS"] == 11_625                                                  # 8 h would be 28,800


def test_run3_notebook_records_192x256_and_caps_steps():
    cells = mk.build(192, 256, 11_625)["cells"]
    setup = "".join(cells[1]["source"])
    assert "IMAGE_H, IMAGE_W = 192, 256" in setup and "MAX_STEPS = 11625" in setup
    code = "".join("".join(c["source"]) for c in cells)
    assert '"--height", str(IMAGE_H), "--width", str(IMAGE_W)' in code
    assert "IMAGE_H, IMAGE_W = 96, 128" in "".join(mk.build()["cells"][1]["source"])   # run 2 default kept


def test_notebook_writes_the_tracked_training_wrapper(tmp_path):
    src = next("".join(c["source"]) for c in mk.build()["cells"] if "train_f32.py\", \"w\"" in "".join(c["source"]))
    exec(src.replace("/kaggle/temp", str(tmp_path)), {})
    with open(os.path.join(HERE, "..", "kaggle", "train_f32.py"), encoding="utf-8") as f:
        assert (tmp_path / "train_f32.py").read_text(encoding="utf-8") == f.read()


def test_demonstrations_share_no_scene_with_the_evaluation():
    R = pytest.importorskip("so_arm100_sim.record")
    if not hasattr(R, "scene_seed"):
        pytest.skip("so-arm100-sim older than --distinct-scenes")
    code = "".join("".join(c["source"]) for c in mk.build()["cells"])
    assert '"--distinct-scenes", "--seed", "1"' in code
    n = 3 * int(re.search(r"EPISODES_PER_PAIR = (\d+)", code).group(1))            # --max-attempts 3
    train = {R.scene_seed(1, i, k) for i in range(9) for k in range(n)}
    assert len(train) == 9 * n and not train & {s * 10_007 + j for s in range(5) for j in range(100)}


def test_gl_cell_falls_back_to_osmesa_with_fresh_apt_lists(monkeypatch):
    """EGL fails, OSMesa works: the cell must refresh apt lists before installing."""
    shell = []

    class Sub:
        @staticmethod
        def run(cmd, **kw):
            if kw.get("shell"):
                shell.append(cmd)
                return None
            ok = kw["env"]["MUJOCO_GL"] == "osmesa"
            return type("R", (), {"stdout": f"{ok}\n"})()

    src = next("".join(c["source"]) for c in mk.build()["cells"] if "GL check" in "".join(c["source"]))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    exec(src, {"os": os, "subprocess": Sub})
    assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
    assert len(shell) == 1 and shell[0].index("apt-get -qq update") < shell[0].index("install -y libosmesa6")


def test_install_cell_pins_the_tested_lerobot_and_real_extras():
    """The notebook installs the lerobot version these tests run against, with extras it has."""
    import importlib.metadata as md
    src = "".join(next(c["source"] for c in mk.build()["cells"] if "uv pip" in "".join(c["source"])))
    extras, version = re.search(r'"lerobot\[([\w,-]+)\]==([\d.]+)"', src).groups()
    assert version == md.version("lerobot")
    assert set(extras.split(",")) <= set(md.metadata("lerobot").get_all("Provides-Extra"))


def test_trained_weights_become_float32_and_frozen_ones_take_the_requested_dtype():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot.policies.smolvla.modeling_smolvla")
    sp = importlib.util.spec_from_file_location("train_f32", os.path.join(HERE, "..", "kaggle", "train_f32.py"))
    try:
        sp.loader.exec_module(t := importlib.util.module_from_spec(sp))
    except ImportError as e:                                     # lerobot without its training extra
        pytest.skip(str(e))
    policy = torch.nn.Module()
    policy.model = torch.nn.Module()
    policy.model.vlm_with_expert = v = torch.nn.Module()
    v.vlm, v.lm_expert = (torch.nn.Linear(2, 2).to(torch.bfloat16) for _ in range(2))
    v.vlm.requires_grad_(False)
    t.set_dtypes(policy, torch.float16)
    assert v.vlm.weight.dtype == torch.float16 and v.lm_expert.weight.dtype == torch.float32
    # the reason: an AdamW-sized step vanishes in bfloat16 and not in float32
    w = torch.tensor(0.02)
    assert w.to(torch.bfloat16) + 3e-5 == w.to(torch.bfloat16) and w + 3e-5 != w
    # a learning-rate-sized step (1e-4) is lost only from 0.03125 up, as RESULTS.md and train_f32.py say
    for x, lost in [(0.02, False), (0.03, False), (0.04, True), (0.1, True)]:
        x = torch.tensor(x, dtype=torch.bfloat16)
        assert (x + 1e-4 == x).item() is lost


def test_install_cell_pins_the_mujoco_evaluation_runs_on():
    """The first T4 run recorded under MuJoCo 4.1.0 and was evaluated under 3.13.0: contacts differ."""
    src = "".join(next(c["source"] for c in mk.build()["cells"] if "uv pip" in "".join(c["source"])))
    req = open(os.path.join(HERE, "..", "requirements.txt")).read()
    assert re.search(r'"(mujoco==[\d.]+)"', src).group(1) == re.search(r"^mujoco==[\d.]+", req, re.M).group(0)


def test_requirements_install_the_simulator_commit_the_notebook_records_with():
    """preflight.py runs the notebook's record command on the installed simulator: an older pin has no --distinct-scenes."""
    for path in ("requirements.txt", "pyproject.toml", os.path.join(".github", "workflows", "ci.yml")):
        pins = re.findall(r"so-arm100-sim\.git@([0-9a-f]{40})", open(os.path.join(HERE, "..", path)).read())
        assert pins and all(p.startswith(mk.SIM_REV) for p in pins), path


def test_preflight_flags_changed_sim_lines_but_not_additions(tmp_path):
    import subprocess
    spec = importlib.util.spec_from_file_location("preflight", os.path.join(HERE, "..", "kaggle", "preflight.py"))
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "so_arm100_sim").mkdir()
    f = tmp_path / "so_arm100_sim" / "record.py"
    f.write_text("SIZE = 96\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "pin")
    rev = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert pf.sim_edits_since(str(tmp_path), rev) == []
    f.write_text("SIZE = 96\nEXTRA = 1\n")                   # addition only: the pinned code still runs as before
    assert pf.sim_edits_since(str(tmp_path), rev) == []
    f.write_text("SIZE = 128\nEXTRA = 1\n")                  # an existing line changed
    assert pf.sim_edits_since(str(tmp_path), rev) == ["so_arm100_sim/record.py"]
    assert pf.sim_edits_since(str(tmp_path / "nope"), rev) is None
