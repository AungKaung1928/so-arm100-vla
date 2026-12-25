"""eval_smolvla_ft input/output wiring with a stub policy (no checkpoint, no download)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
E = pytest.importorskip("eval_smolvla_ft")
SX = E.SX


class FakeEnv:
    def render(self, cam, h, w):
        return np.full((h, w, 3), {"top": 10, "front": 20, "side": 30}[cam], np.uint8)


class StubPolicy:
    def __init__(self):
        self._queues = {"action": []}
        self.seen = None

    def reset(self):
        pass

    def select_action(self, batch):
        self.seen = batch
        return torch.tensor([[90.0, -90.0, 0.0, 45.0, 0.0, 100.0]])


def test_observation_layout_and_units():
    obs = {"state": np.concatenate([[np.pi / 2, 0, 0, 0, 0, SX.JAW_RANGE[0]], np.zeros(9)])}
    b = E.observation(FakeEnv(), obs, "lift the red cube")
    h, w = E.IMAGE["height"], E.IMAGE["width"]
    assert b["observation.state"].shape == (1, 6)
    assert b["observation.state"][0, 0].item() == pytest.approx(90.0, abs=1e-3)
    assert b["observation.state"][0, 5].item() == pytest.approx(0.0, abs=1e-3)
    assert b["observation.images.camera1"].shape == (1, 3, h, w)
    assert b["observation.images.camera1"].max().item() == pytest.approx(10 / 255)   # top
    assert b["observation.images.camera3"].max().item() == pytest.approx(30 / 255)   # side
    assert b["task"] == ["lift the red cube"]


def test_action_goes_back_to_radians():
    p = StubPolicy()
    r = E.FineTunedRunner(FakeEnv(), p, lambda x: x, lambda a: a, ["reach the red cube"])
    r.reset()
    q = r.act({"state": np.zeros(15)})
    np.testing.assert_allclose(q[:5], np.radians([90.0, -90.0, 0.0, 45.0, 0.0]), atol=1e-6)
    assert q[5] == pytest.approx(SX.JAW_RANGE[1])
    assert len(r.times) == 1 and "observation.images.camera2" in p.seen


def test_main_closed_loop_with_stub_policy(tmp_path, monkeypatch):
    """main() end to end on the real env (3 cameras rendered per step) with the stub in place of
    the checkpoint: wiring and JSON only, no success rate is meaningful here."""
    import json
    import sys

    from so_arm100_sim import render
    if not render.available():
        pytest.skip("no offscreen GL context")
    p = StubPolicy()
    monkeypatch.setattr(E, "load", lambda ckpt, device: (p, lambda x: x, lambda a: a))
    monkeypatch.setattr(E.I, "HELDOUT_COMBOS", [("lift", "blue")])   # one cell keeps it short
    out = tmp_path / "ft.json"
    monkeypatch.setattr(sys, "argv", ["eval_smolvla_ft.py", "--ckpt", "stub", "--episodes", "1",
                                      "--splits", "combo", "--out", str(out)])
    E.main()
    r = json.loads(out.read_text())
    assert list(r["cells"]) == ["combo/lift:blue"]
    assert all(0.0 <= c["success_rate"] <= 1.0 for c in r["cells"].values())
    assert r["n_forward"] == 150                 # one forward per control step of a lift episode
    assert sorted(p.seen) == ["observation.images.camera1", "observation.images.camera2",
                              "observation.images.camera3", "observation.state", "task"]


def test_reset_clears_the_policy_between_episodes():
    """SmolVLA keeps a queue of pending actions; an episode that starts without
    policy.reset() would first execute the tail of the previous episode's chunk."""
    class Counting(StubPolicy):
        resets = 0

        def reset(self):
            Counting.resets += 1

    r = E.FineTunedRunner(FakeEnv(), Counting(), lambda x: x, lambda a: a, ["pick up the red cube"])
    r.reset()
    r.reset()
    assert Counting.resets == 2


def test_main_passes_episodes_and_seeds_through(tmp_path, monkeypatch):
    """evaluate() replaced by a recorder: every split's cells, with the requested
    episode count and seed list, and the same numbers in the JSON."""
    import json
    import sys

    calls = []

    def fake_evaluate(factory, task, n_episodes, seeds, env_kwargs):
        calls.append((task, n_episodes, seeds))
        return {"success_rate": 0.0}

    monkeypatch.setattr(E, "load", lambda ckpt, device: (StubPolicy(), lambda x: x, lambda a: a))
    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    out = tmp_path / "ft.json"
    monkeypatch.setattr(sys, "argv", ["eval_smolvla_ft.py", "--ckpt", "stub", "--episodes", "3",
                                      "--seeds", "2", "--out", str(out)])
    E.main()
    r = json.loads(out.read_text())
    n_cells = 2 * len(E.I.TRAIN_COMBOS) + len(E.I.HELDOUT_COMBOS)
    assert len(calls) == n_cells == len(r["cells"])
    assert all(n == 3 and s == (0, 1) for _, n, s in calls)
    assert r["episodes"] == 3 and r["seeds"] == 2
    assert r["first_seed"] == 0 and r["device"] == "cpu" and r["training_scene_overlap"] is None


def _ckpt(tmp_path, attempts):
    """A checkpoint folder laid out like the Kaggle zip, with a recording log of 2 tasks."""
    import json
    ckpt = tmp_path / "train" / "checkpoints" / "last" / "pretrained_model"
    ckpt.mkdir(parents=True)
    (tmp_path / "train" / "recording_log.json").write_text(json.dumps(
        {"seed": 1, "distinct_scenes": True, "tasks": {"a": {"attempts": attempts}, "b": {"attempts": 2}}}))
    return str(ckpt)


def test_training_scenes_are_read_from_the_recording_log(tmp_path):
    assert E.training_scenes(_ckpt(tmp_path, 3)) == {100_000, 100_001, 100_002, 101_000, 101_001}
    assert E.training_scenes(str(tmp_path / "nothing")) is None


def test_main_refuses_an_evaluation_scene_that_was_recorded(tmp_path, monkeypatch):
    """Seed 10 starts at scene 100_070: free with 40 recording attempts, a training scene with 71."""
    import json
    import sys

    monkeypatch.setattr(E, "load", lambda ckpt, device: (StubPolicy(), lambda x: x, lambda a: a))
    monkeypatch.setattr(E, "evaluate", lambda *a, **k: {"success_rate": 0.0})
    out = tmp_path / "ft.json"
    argv = ["eval_smolvla_ft.py", "--episodes", "2", "--seeds", "2", "--first-seed", "9", "--splits", "combo",
            "--out", str(out), "--ckpt"]
    monkeypatch.setattr(sys, "argv", argv + [_ckpt(tmp_path / "ok", 40)])
    E.main()
    r = json.loads(out.read_text())
    assert r["training_scene_overlap"] == 0 and r["first_seed"] == 9
    monkeypatch.setattr(sys, "argv", argv + [_ckpt(tmp_path / "bad", 71)])
    with pytest.raises(SystemExit, match="1 evaluation scenes"):
        E.main()
