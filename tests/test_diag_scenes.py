"""diag_contact.py must measure 'training' error on the scenes the recorder really used."""
import json

from diag_contact import training_first_seed


def test_no_log_means_run_1_scenes_from_zero():
    assert training_first_seed(None, "lift:red") == 0


def test_distinct_scenes_follow_the_recorder_task_order(tmp_path):
    log = tmp_path / "recording_log.json"
    log.write_text(json.dumps({"seed": 1, "distinct_scenes": True,
                               "tasks": {"reach:red:distractors": {}, "push:green:distractors": {},
                                         "lift:red:distractors": {}}}))
    assert training_first_seed(str(log), "reach:red") == 100_000
    assert training_first_seed(str(log), "lift:red") == 102_000


def test_shared_scenes_start_every_task_at_the_same_seed(tmp_path):
    log = tmp_path / "recording_log.json"
    log.write_text(json.dumps({"seed": 2, "distinct_scenes": False,
                               "tasks": {"reach:red:distractors": {}, "lift:red:distractors": {}}}))
    assert training_first_seed(str(log), "lift:red") == 200_000
