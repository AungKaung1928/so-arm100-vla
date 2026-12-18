"""Why does the SmolVLA fine-tune reach but not push, lift or pick_place? Four checks.

    python diag_contact.py data                       # simulator only, one thread
    python diag_contact.py version                    # run under one MuJoCo, then under another
    python diag_contact.py weights --base <dir of lerobot/smolvla_base>
    python diag_contact.py model --ckpt runs/kaggle_t4/train/checkpoints/last/pretrained_model

data   replays the training demonstrations (same seeds as `so_arm100_sim.record --seed 0`):
       frame count and action statistics against the checkpoint's normalizer, success of the
       stored SO-100-unit actions after the conversion back to radians, and success when a
       constant joint offset is added to each 50-step chunk (how exact must a chunk be?).
version  saves the demonstrations' actions under the installed MuJoCo, or replays a saved set
       under it: does an exact policy survive the version change?
weights  share of the weights that differ from the base checkpoint, by role and number format.
model  predicted chunk minus the expert's next 50 actions, on demonstrations from training and
       on new scenes, in degrees; then short closed-loop runs with replanning every N actions.
"""
import argparse
import json
import os

import numpy as np

from so_arm100_sim import instructions as I
from so_arm100_sim import smolvla_export as SX
from so_arm100_sim.env import ArmEnv
from so_arm100_sim.expert import ScriptedExpert
from so_arm100_vla.data import IMAGE, use_recorded_size
from so_arm100_vla.policy import write_json

PAIRS = [f"{t}:{c}:distractors" for t, c in I.TRAIN_COMBOS]
CHUNK = 50
NEW_SCENES = 900_000      # first seed of the scenes no demonstration used


def make_env(spec, image=False):
    return ArmEnv(spec, obs_mode="proprio", action_mode="absolute", seed=0,
                  image=dict(IMAGE) if image else None)


def demo(env, seed):
    """Expert episode as `record` runs it: (states, actions, success)."""
    obs, ex = env.reset(seed=seed), ScriptedExpert(env)
    ex.reset()
    states, actions = [], []
    while True:
        a = ex.act()
        states.append(obs["state"][:6])
        actions.append(a)
        obs, _, done, info = env.step(a)
        if done:
            return np.array(states), np.array(actions), bool(info["success_ever"])


def training_first_seed(recording_log, pair):
    """First scene seed the recorder used for `pair` (so-arm100-sim record.scene_seed).
    No log = run 1's recording: every task started at scene 0."""
    if not recording_log:
        return 0
    with open(recording_log) as f:
        rec = json.load(f)
    index = list(rec["tasks"]).index(pair + ":distractors") if rec.get("distinct_scenes") else 0
    return rec["seed"] * 100_000 + index * 1_000


def demos(env, n, first_seed=0):
    """The first n successful episodes: [(seed, states, actions)]."""
    out, seed = [], first_seed
    while len(out) < n:
        s, a, ok = demo(env, seed)
        if ok:
            out.append((seed, s, a))
        seed += 1
    return out


def replay(env, seed, actions):
    env.reset(seed=seed)
    for a in actions:
        _, _, done, info = env.step(a)
        if done:
            break
    return bool(info["success_ever"])


def check_data(a):
    from safetensors.numpy import load_file
    stats = load_file(os.path.join(a.ckpt, "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    frames, offs, cells = [], (0.0, 0.5, 1.0, 2.0, 3.0, 5.0), {}
    for spec in PAIRS:
        env, rng = make_env(spec), np.random.default_rng(0)
        eps = demos(env, a.episodes)
        frames += [SX.to_so100_units(x[2]) for x in eps]
        row = {}
        for sd in offs:
            wins = 0
            for seed, _, act in eps:
                u = SX.to_so100_units(act).astype(np.float64)
                for k in range(0, len(u), CHUNK):
                    u[k:k + CHUNK, :5] += rng.normal(0.0, sd, 5)     # body joints, degrees
                wins += replay(env, seed, SX.from_so100_units(u))
            row[str(sd)] = wins / len(eps)
        cells[spec] = row
        env.close()
        print(f"{spec:32s}", "  ".join(f"{k} deg {v:.2f}" for k, v in row.items()), flush=True)
    u = np.concatenate(frames)
    out = {"episodes_per_pair": a.episodes, "frames": len(u),
           "frames_in_checkpoint_stats": int(stats["action.count"][0]),
           "action_mean_diff_max": float(np.abs(u.mean(0) - stats["action.mean"]).max()),
           "action_std_diff_max": float(np.abs(u.std(0) - stats["action.std"]).max()),
           "replay_success_by_chunk_offset_sd_deg": cells}
    print({k: v for k, v in out.items() if k != "replay_success_by_chunk_offset_sd_deg"})
    write_json(a.out or "runs/smolvla_diag_data.json", out)


def check_version(a):
    """Save the demonstrations' actions under this MuJoCo, or replay a saved set under this one."""
    import mujoco
    if not os.path.exists(a.actions):
        saved = {}
        for spec in PAIRS:
            env = make_env(spec)
            for seed, _, act in demos(env, a.episodes):
                saved[f"{spec}/{seed}"] = act
            env.close()
        np.savez(a.actions, mujoco=mujoco.__version__, **saved)
        return print(f"saved {len(saved)} episodes from MuJoCo {mujoco.__version__}")
    z, wins = np.load(a.actions), {}
    envs = {spec: make_env(spec) for spec in PAIRS}
    for k in z.files:
        if k != "mujoco":
            spec, seed = k.split("/")
            wins.setdefault(spec, []).append(replay(envs[spec], int(seed), z[k]))
    out = {"recorded_mujoco": str(z["mujoco"]), "replay_mujoco": mujoco.__version__,
           "replay_success": {k: float(np.mean(v)) for k, v in wins.items()}, "episodes_per_pair": a.episodes}
    print(out)
    write_json(a.out or "runs/smolvla_diag_mujoco.json", out)


def check_weights(a):
    import torch
    from safetensors import safe_open
    tot = {}
    with safe_open(os.path.join(a.base, "model.safetensors"), "pt") as b, \
            safe_open(os.path.join(a.ckpt, "model.safetensors"), "pt") as f:
        assert set(b.keys()) == set(f.keys())
        for k in b.keys():
            x, y = b.get_tensor(k), f.get_tensor(k)
            role = "expert" if "lm_expert" in k else "vlm_frozen" if "vlm_with_expert" in k else "projections"
            t = tot.setdefault(f"{role}/{str(x.dtype)[6:]}->{str(y.dtype)[6:]}", [0, 0, 0])
            t[0] += x.numel()
            t[1] += int((x.float() != y.float()).sum())
            t[2] += int((x.to(torch.bfloat16) != y.to(torch.bfloat16)).sum())   # same resolution for all
    out = {"ckpt": a.ckpt, "weights": {k: {"count": n, "changed": round(c / n, 4),
                                            "changed_at_bfloat16": round(h / n, 4)} for k, (n, c, h) in tot.items()}}
    print(out)
    write_json(a.out or "runs/smolvla_diag_weights.json", out)


def check_model(a):
    import mujoco
    import torch
    from eval_smolvla_ft import FineTunedRunner, load, observation
    from so_arm100_vla import splits as S
    torch.manual_seed(0)
    policy, pre, post = load(a.ckpt)
    print("images", use_recorded_size(a.ckpt), flush=True)   # render at the recorded size
    tasks = ("reach:red", "push:green", "lift:red", "pick_place:red")
    err, closed = {}, {}
    for pair in tasks:
        env = make_env(pair + ":distractors", image=True)
        sents = S.sentences_for("seen", *pair.split(":"))
        for where, first in (("training", training_first_seed(a.recording_log, pair)), ("new", NEW_SCENES)):
            rows = []
            for seed, _, act in demos(env, a.episodes, first):
                for t in sorted({0, len(act) // 3, 2 * len(act) // 3}):
                    obs = env.reset(seed=seed)
                    for x in act[:t]:
                        obs = env.step(x)[0]
                    with torch.no_grad():
                        c = post(policy.predict_action_chunk(pre(observation(env, obs, sents[0]))))
                    c = np.asarray(c).reshape(CHUNK, -1)[:, :6]
                    u = SX.to_so100_units(act[t:t + CHUNK])
                    d = np.abs(c[:len(u), :5] - u[:, :5])              # body joints, degrees
                    hold = np.abs(SX.to_so100_units(obs["state"][:6])[:5] - u[:, :5])
                    rows.append((d[:10].mean(), d.mean(), d.max(0).mean(), hold.mean()))
            err[f"{pair}/{where}"] = dict(zip(("first10", "chunk", "joint_peak", "hold_still"),
                                              (round(float(x), 2) for x in np.mean(rows, 0))), chunks=len(rows))
            print(pair, where, err[f"{pair}/{where}"], flush=True)
        for n in a.replan:
            policy.config.n_action_steps = n
            run, res = FineTunedRunner(env, policy, pre, post, sents), []
            for seed, _, _ in demos(env, a.closed):
                obs = env.reset(seed=seed)
                policy.reset()
                run.reset()
                near = 9.0
                while True:
                    obs, _, done, info = env.step(run.act(obs))
                    near = min(near, float(np.linalg.norm(info["ee_pos"] - info["cube_pos"])))
                    if done:
                        break
                res.append({"seed": seed, "success": bool(info["success_ever"]),
                            "grasped": bool(env._grasped_ever), "closest_cm": round(100 * near, 1)})
            closed[f"{pair}/replan{n}"] = res
            print(pair, "replan", n, res, flush=True)
        env.close()
    write_json(a.out or "runs/smolvla_diag_model.json",
               {"ckpt": a.ckpt, "mujoco": mujoco.__version__, "abs_error_deg": err, "closed_loop": closed})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["data", "version", "weights", "model"])
    ap.add_argument("--ckpt", default="runs/kaggle_t4/train/checkpoints/last/pretrained_model")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--base", help="weights: the checkpoint the fine-tune started from")
    ap.add_argument("--actions", default="out/demo_actions.npz", help="version: written if missing, else replayed")
    ap.add_argument("--closed", type=int, default=1, help="model: closed-loop episodes per setting")
    ap.add_argument("--replan", type=int, nargs="*", default=[50, 10])
    ap.add_argument("--recording-log", help="model: recording_log.json of the training data (run 2: own scenes per task)")
    ap.add_argument("--out")
    a = ap.parse_args()
    {"data": check_data, "version": check_version, "weights": check_weights,
     "model": check_model}[a.check](a)
