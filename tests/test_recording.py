"""record_multitask with a stub simulator: which scenes and sentences are used, and what is kept."""
import pytest

from so_arm100_sim import datasets
from so_arm100_sim import instructions as I
from so_arm100_vla import data as D


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    kept, tried = [], []

    class Recorder:
        def __init__(self, *a, **kw):
            self.n_episodes = self.n_frames = 0

        def add_episode(self, frames):
            kept.append(frames[0])
            self.n_episodes += 1
            self.n_frames += len(frames)

        def finalize(self):
            pass

    class Env:
        def __init__(self, spec, **kw):
            self.spec = spec

        def close(self):
            pass

    def episode(env, expert, instruction, seed):
        tried.append((env.spec, instruction, seed))
        return [(env.spec, instruction, seed)], len(tried) % 3 != 0        # every third attempt fails

    monkeypatch.setattr(datasets, "LeRobotRecorder", Recorder)
    monkeypatch.setattr(D, "ArmEnv", Env)
    monkeypatch.setattr(D, "ScriptedExpert", lambda env: None)
    monkeypatch.setattr(D, "record_episode", episode)
    summary = D.record_multitask(str(tmp_path), "test/stub", episodes_per_combo=6, log=lambda *_: None)
    return summary, kept, tried


def test_only_successful_episodes_are_kept(recorded):
    summary, kept, tried = recorded
    assert kept == [t for i, t in enumerate(tried, 1) if i % 3 != 0]
    assert len(tried) > len(kept) == summary["episodes"] == 6 * len(I.TRAIN_COMBOS)


def test_every_attempt_has_its_own_scene(recorded):
    _, _, tried = recorded
    assert len({seed for _, _, seed in tried}) == len(tried)


def test_sentences_come_from_the_training_templates(recorded):
    _, _, tried = recorded
    for spec, sentence, _ in tried:
        task, color, _ = spec.split(":")
        assert sentence in I.instructions(task, color, "train")
        assert sentence not in I.instructions(task, color, "heldout")
