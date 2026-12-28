"""train() on synthetic frames: what the seed decides, what the statistics and the validation loss are made of."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
T = pytest.importorskip("train")
from so_arm100_vla.data import ChunkDataset, Stats, episode_split  # noqa: E402


def _flat(n_eps=12, frames=5):
    r = np.random.default_rng(0)
    episode = np.repeat(np.arange(n_eps), frames)
    return {"states": (r.normal(size=(len(episode), 15)) + episode[:, None]).astype(np.float32),
            "actions": (r.normal(size=(len(episode), 6)) * (1 + episode[:, None])).astype(np.float32),
            "episode": episode, "frame": np.tile(np.arange(frames), n_eps),
            "tasks": np.array(["pick up the red cube"] * len(episode)),
            "images": r.integers(0, 255, (len(episode), 16, 24, 3), dtype=np.uint8)}


@pytest.fixture
def run(monkeypatch, tmp_path):
    flat = _flat()
    monkeypatch.setattr(T, "load_flat", lambda root, repo_id: flat)

    def go(seed=0, epochs=2):
        return T.train("-", "-", "hash", k=3, d=32, n_kp=4, layers=1, epochs=epochs, batch_size=16, seed=seed,
                       out=str(tmp_path / "p.pt"), log=lambda *_: None, threads=1)
    return go, flat


def test_the_seed_decides_the_split_and_the_first_weights(run):
    go, flat = run
    models = []
    for seed in (0, 1):
        model, stats, _, _ = go(seed, epochs=0)
        models.append(model)
        # the statistics come from this seed's training episodes, validation episodes left out
        tr = np.isin(flat["episode"], episode_split(flat["episode"], seed=seed)[0])
        want = Stats.fit(flat["states"][tr], flat["actions"][tr])
        assert np.array_equal(stats.state_mean, want.state_mean) and np.array_equal(stats.action_std, want.action_std)
    assert not np.array_equal(*(episode_split(flat["episode"], seed=s)[0] for s in (0, 1)))
    assert not torch.equal(models[0].queries, models[1].queries)


def test_validation_loss_is_measured_on_the_held_out_episodes(run):
    go, flat = run
    model, stats, encoder, trace = go()
    va = ChunkDataset(flat, episode_split(flat["episode"], seed=0)[1], 3, encoder, stats)
    assert trace[-1]["val_l1"] == pytest.approx(T.evaluate_loss(model, va, 16), rel=1e-6)


def test_learning_rate_falls_to_zero_over_the_run(run, monkeypatch):
    made = []

    class Spy(torch.optim.AdamW):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    run[0]()
    assert made[0].param_groups[0]["initial_lr"] == 3e-4
    assert made[0].param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
