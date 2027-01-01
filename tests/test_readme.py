"""Every README number that has a tracked runs/*.json is recomputed from that file.

The edge tables (OpenVINO, INT8, camera and step sweeps) have no tracked JSON and are not covered.
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# README.md is the short page; the full write-up it links lives in docs/RESULTS.md.
README = "".join(open(os.path.join(ROOT, f), encoding="utf-8").read() for f in ("README.md", "docs/RESULTS.md"))
SPLITS = ("seen", "paraphrase", "combo")
ROWS = {"minilm": "`LangPolicy`, MiniLM encoder, FiLM", "hash": "`LangPolicy`, hashed bag-of-words encoder",
        "minilm_nofilm": "`LangPolicy`, MiniLM, no FiLM"}


def run(name):
    with open(os.path.join(ROOT, "runs", name + ".json")) as f:
        return json.load(f)


def clean(tag, split):
    """Rates without the evaluation seeds whose scenes were in the training data."""
    return run("scene_overlap")["clean"][tag][split]


def cell(r):
    return f"{r['success_rate']:.3f} ± {r['success_std_mean']:.3f}"


@pytest.mark.parametrize("tag", ROWS)
def test_at_a_glance_row(tag):
    cells = " | ".join(cell(clean(tag, s)) for s in SPLITS)
    assert f"| {ROWS[tag]} | {cells} |" in README


@pytest.mark.parametrize("split", SPLITS)
def test_minilm_results_row_and_per_task(split):
    r = run(f"eval_policy_minilm_s0_{split}")
    line = next(l for l in README.splitlines()
                if l.startswith(f"| `LangPolicy`, MiniLM | success, `{split}` |"))
    c = clean("minilm", split)
    assert f"| {cell(c)} |" in line
    assert (r["n_episodes"], r["seeds"]) == (20, [0, 1, 2, 3, 4])
    if split != "combo":
        want = ", ".join(f"{t} {c['by_task'][t]:.2f}" for t in ("reach", "push", "lift", "pick_place"))
        assert want in line


def test_smolvla_zero_shot_line():
    r = run("smolvla_zero_shot")
    wins = sum(round(c["success_rate"] * c["n_episodes"]) for c in r["cells"].values())
    total = sum(c["n_episodes"] for c in r["cells"].values())
    assert f"{wins} of {total} episodes" in README
    assert (f"| {r['forward_s_p50']:.2f} s (p90 {r['forward_s_p90']:.2f} s, n = {r['n_forward']}) |"
            in README)


def test_expert_reference_values():
    r = {t: run("bench_expert_success")["cells"][f"{t}/nominal"] for t in ("reach", "push", "lift", "pick_place")}
    assert all((c["task"], c["n_episodes"], len(c["seeds"])) == (f"{t}:red", 100, 5) for t, c in r.items())
    v = {t: f"{c['success_rate']:.2f} ± {c['success_std']:.2f}" for t, c in r.items()}
    row = next(l for l in README.splitlines() if l.startswith("| scripted expert"))
    assert "| " + ", ".join(f"{v[t]} {t}" for t in v) + " |" in row
    text = " ".join(README.split())
    assert (f"succeeds at {v['reach']} on `reach`, {v['push']} on `push`, {v['lift']} on `lift` and "
            f"{v['pick_place']} on `pick_place`") in text


def test_lora_gate_line():
    r = run("lora_gate")
    line = next(l for l in README.splitlines() if l.startswith("| LoRA gate"))
    share = 100 * r["params_trainable"] / r["params_total"]
    for want in (f"**{r['step_s_best']:.2f} s, best of {len(r['step_s'])} → {r['verdict']}**",
                 f"GO under {r['gate_s']:.0f} s/step", f"{r['params_total'] / 1e6:.1f}M stand-in",
                 f"{r['params_trainable'] / 1e6:.2f}M trainable ({share:.2f}%)",
                 f"batch 1, seq {r['seq']}, {r['threads']} threads"):
        assert want in line, want


def test_edge_notes_quote_only_timings_the_readme_states():
    notes = open(os.path.join(ROOT, "edge", "NOTES.md"), encoding="utf-8").read()
    quoted = set(re.findall(r"(?<![\d,])(?:\d,)?\d{3} ms", notes))
    assert "733 ms" in quoted and "3,770 ms" in quoted
    missing = {q for q in quoted if not re.search(rf"(?<![\d,]){q[:-3]}(?!\d)", README)}
    assert not missing, missing


def test_edge_parity_row():
    """The PyTorch - OpenVINO difference, from the run file edge/parity_time.py writes only when it is under the limit."""
    r = json.load(open(os.path.join(ROOT, "runs", "edge_parity.json")))
    worst, moved = max(r["max_abs_diff"]), max(r["max_change_from_input_0"])
    assert len(r["max_abs_diff"]) == 3 and all(0 <= d <= r["limit"] == 1e-4 for d in r["max_abs_diff"])
    number = f"{worst:.1e}".replace("e-0", "e-")
    assert f"| {number} (3 inputs; the chunks of inputs 2 and 3 differ from the first by up to {moved:.2f})" in README
    assert f"{r['threads']} threads, inputs seeded" in README
    assert f"outputs equal to {number} " in open(os.path.join(ROOT, "edge", "NOTES.md"), encoding="utf-8").read()


def test_floor_line():
    r = run("eval_floor_hold")["splits"]
    episodes = sum(len(s["cells"]) * s["n_episodes"] * len(s["seeds"]) for s in r.values()
                   if s["split"] != "paraphrase")        # same pairs as seen: counted once
    assert all(s["success_rate"] == 0.0 for s in r.values())
    assert f"0 of {episodes:,} episodes; `runs/eval_floor_hold.json`" in README


@pytest.mark.parametrize("tag,name", [("minilm", "MiniLM, FiLM"), ("hash", "hashed bag-of-words"),
                                      ("minilm_nofilm", "MiniLM, no FiLM")])
def test_language_probe_row(tag, name):
    p = run(f"probe_language_{tag}_s0")
    keys = ("l1_recorded", "l1_wrong_colour", "l1_wrong_task", "l1_other_image")
    cells = " | ".join(f"{p[s][k]:.4f}" for s in ("val", "train") for k in keys)
    assert f"| {name} | {cells} |" in README
    # recorded sentences reproduce the training log's final val L1
    assert abs(p["val"]["l1_recorded"] - run(f"policy_{tag}_s0")["trace"][-1]["val_l1"]) < 1e-4
    # the README's interval claim: held-out colour/image intervals contain 0, task excludes it
    v = p["val"]
    assert v["ci95_change_wrong_colour"][0] < 0 < v["ci95_change_wrong_colour"][1]
    assert v["ci95_change_other_image"][0] < 0 < v["ci95_change_other_image"][1]
    assert v["ci95_change_wrong_task"][0] > 0
    assert "includes zero for the wrong\ncolour and the other image in all three policies, and excludes it for the wrong task" in README


def test_cpp_step_table():
    r = run("act_cpp")
    rounds = r["step_ms_rounds"]

    def span(key, fmt="{:.2f}"):
        v = [x[key] for x in rounds]
        return f"{fmt.format(min(v))}-{fmt.format(max(v))}"

    assert r["rounds"] == len(rounds) == 5 and r["n_time"] == 1000 and r["threads"] == 1
    assert f"| PyTorch 2.11 eager | {span('torch_p50')} ms |" in README
    assert f"| Python + ONNX Runtime | {span('python_ort_p50')} ms |" in README
    assert f"| C++ + ONNX Runtime | {span('cpp_p50')} ms |" in README
    assert f"over {r['n_parity']} chunks: {r["max_abs_cpp_vs_torch"]:.1e}" in README
    assert r["max_abs_cpp_vs_torch"] <= r["tol"]
    ratio = [x["torch_p50"] / x["python_ort_p50"] for x in rounds]
    assert f"ONNX Runtime is {min(ratio):.1f}-{max(ratio):.1f}x per round" in README
    gap = [x["python_ort_p50"] - x["cpp_p50"] for x in rounds]
    assert f"saves\n{min(gap):.2f}-{max(gap):.2f} ms" in README
    assert f"between\n{span('cpp_p99')} ms in C++" in README


def test_cpp_int8_table():
    r = run("act_cpp_int8")
    for x in r["rows"]:
        name = f"{x['calib_frames']}, {'all INT8' if x['variant'] == 'all INT8' else 'output layer fp32'}"
        assert (f"| {name} | {x['max_abs_rad']:.3f} / {x['mean_abs_rad']:.3f} rad | "
                f"{x['cpp_step_ms_p50']:.2f} ms |") in README
    assert f"fp32 took {r['fp32_cpp_step_ms_p50']:.2f} ms in the same run" in README
    lo, hi = r["calib_norm_action_range"]["32"]
    assert f"(32 frames: {lo:.2f} to {hi:.2f} normalised; the evaluated chunks reach\n{r['eval_norm_action_range'][1]:.2f})" in README
    assert hi < r["eval_norm_action_range"][1]          # the clipping the text explains
    best = min(x["cpp_step_ms_p50"] for x in r["rows"])
    assert f"saves at most {r['fp32_cpp_step_ms_p50'] - best:.2f} ms" in README
    assert f"by up to {max(x['max_abs_rad'] for x in r['rows']):.2f} rad" in README


def test_closed_loop_paragraph():
    runs = {"reach:red": "act_closed_loop", "reach:blue": "act_closed_loop_reach_blue"}
    eps, maxd = [], 0.0
    for task, name in runs.items():
        r, c = run(name), run(name + "_control")
        assert r["task"] == c["task"] == task and r["episodes"] == c["episodes"] == 8
        assert c["max_action_diff"] == 0.0                     # "differs by exactly 0 on both"
        eps += r["per_episode"]
        maxd = max(maxd, r["max_action_diff"])
    red, blue = run("act_closed_loop"), run("act_closed_loop_reach_blue")
    assert f"same\noutcome in {red['same_outcome']} of 8, {red['success_torch']} successes each" in README
    assert red["success_torch"] == red["success_onnx"]
    assert (f"{blue['same_outcome']} of 8, {blue['success_torch']} successes against "
            f"{blue['success_onnx']}") in README
    first = [e["first_step_over_1e-3"] for e in eps if e["first_step_over_1e-3"] is not None]
    assert f"in {len(first)} of {len(eps)} episodes" in README
    assert f"after {min(first)}-{max(first)} steps, by up to {maxd:.2f} rad" in README


def test_demo_caption_is_the_closed_loop_json():
    cl = json.load(open(os.path.join(ROOT, "runs", "act_closed_loop.json")))
    assert cl["ckpt"] == "runs/policy_hash_s0.pt" and cl["task"] == "reach:red"
    assert f"It solved {cl['success_torch']} of {cl['episodes']} such episodes" in README
    assert os.path.getsize(os.path.join(ROOT, "docs", "media", "demo.gif")) < 3_000_000


def test_smolvla_and_l1_rows():
    z = run("smolvla_zero_shot")
    succ = [c["success_rate"] for c in z["cells"].values()]
    n = sum(c["n_episodes"] * len(c["seeds"]) for c in z["cells"].values())
    ratio = z["forward_s_p50"] / 0.05                        # 20 Hz control period
    assert f"{z['forward_s_p50']:.2f} s (p90 {z['forward_s_p90']:.2f} s, n = {z['n_forward']})" in README
    assert f"0 of {n}" in README and not any(succ)
    assert f"{ratio:.0f}x the 50 ms control period" in README and "64x" not in README
    last = run("policy_minilm_s0")["trace"][-1]
    assert f"| {last['train_l1']:.3f} / {last['val_l1']:.3f} |" in README


def test_minilm_cosines():
    c = run("minilm_cosines")
    para = [v for _, v in c["paraphrases"]]
    assert f"| {min(para):.2f}–{max(para):.2f} / **{c['other_task'][1]:.2f}** / {c['other_colour'][1]:.2f} |" in README
    assert f"is {c['extra_paraphrase'][1]:.2f} from its paraphrase\n\"{c['extra_paraphrase'][0].rsplit(' ', 2)[0]}" in README
    hoist = dict(c["paraphrases"])["hoist the green block"]
    take = dict(c["paraphrases"])["take the green cube and hold it up"]
    assert f'only {hoist:.2f} from its own paraphrase "hoist the green block" and {take:.2f} from' in README


def test_policy_size():
    n = run("policy_minilm_s0")["params"]
    assert f"{n / 1e6:.1f}M param" in README and f"{n:,}" in README
    assert "about 1M" not in README and " 1M-param" not in README


def test_eval_wall_time_names_its_process_count():
    """1.7 h was measured with --jobs 8 (docs/RESULTS.md command); a bare 1.7 h misleads a one-process run."""
    for line in (l for l in README.splitlines() if re.search(r"1\.7 h(?!our)", l)):
        assert "jobs 8" in line, line


def test_diagram_matches_policy_config():
    cfg = run("policy_minilm_s0")["cfg"]
    for want in (f"{cfg['n_kp']} keypoints", f"{cfg['d']}-wide transformer", f"{cfg['train_episodes']} training episodes",
                 f"chunk of {cfg['k']} joint targets"):
        assert want in README, want


@pytest.mark.parametrize("tag", ("minilm", "hash", "minilm_nofilm"))
def test_verify_sh_train_command_reproduces_tracked_cfg(tag):
    # train.py defaults (lr, batch, k, d, layers) stay implicit in the command, so they must equal the run's cfg
    import shlex
    cfg = run(f"policy_{tag}_s0")["cfg"]
    lines = open(os.path.join(ROOT, "verify.sh"), encoding="utf-8").read().splitlines()
    want = ["--encoder", cfg["encoder"], "--epochs", str(cfg["epochs"]), "--seed", str(cfg["seed"])]
    cmds = [shlex.split(l)[3:] for l in lines if l.strip().startswith("nice -n 10 python train.py")]
    hit = [c for c in cmds if all(c[c.index(k) + 1] == v for k, v in zip(want[::2], want[1::2]) if k in c)
           and all(k in c for k in want[::2]) and ("--no-film" in c) == (not cfg["film"])]
    assert len(hit) == 1, (want, cmds)
    src = open(os.path.join(ROOT, "train.py"), encoding="utf-8").read()
    for flag, key in (("--lr", "lr"), ("--batch-size", "batch_size"), ("--k", "k"), ("--d", "d"), ("--layers", "layers")):
        m = re.search(rf'add_argument\("{flag}", type=(\w+), default=([^)]+)\)', src)
        assert m and {"int": int, "float": float}[m.group(1)](m.group(2)) == cfg[key], (flag, m and m.group(2), cfg[key])


def test_smolvla_finetune_smoke_counts():
    def tally(name, split):
        out = {}
        for key, c in run(name)["cells"].items():
            assert key.startswith(split + "/") and c["n_episodes"] * len(c["seeds"]) == 1   # "one episode per pair"
            won, n = out.get(c["task"].split(":")[0], (0, 0))
            out[c["task"].split(":")[0]] = (won + round(c["success_rate"]), n + 1)
        return out

    tasks = ("reach", "push", "lift", "pick_place")
    seen, combo = tally("smolvla_ft_smoke_seen", "seen"), tally("smolvla_ft_smoke", "combo")
    for label, t, name in (("training", seen, "smolvla_ft_smoke_seen"), ("held-out", combo, "smolvla_ft_smoke")):
        cells = " | ".join("{}/{}".format(*t[k]) if k in t else "n/a" for k in tasks)
        assert f"| {label} | {cells} | `runs/{name}.json` |" in README
    other = [sum(seen[k][i] for k in tasks[1:]) for i in (0, 1)]
    held = [sum(v[i] for v in combo.values()) for i in (0, 1)]
    assert (f"{seen['reach'][0]} of {seen['reach'][1]} `reach` pairs, {other[0]} of {other[1]} other training pairs "
            f"and {held[0]} of {held[1]} held-out pairs") in README


def test_clean_rates_match_the_per_seed_runs():
    """runs/scene_overlap.json: the rates without the overlapping seeds, recomputed from the eval files."""
    from scripts.scene_overlap import rates
    o = run("scene_overlap")
    assert o["dropped_seeds"] == {p: [s for s, n in enumerate(c["any_pair"]) if n]
                                  for p, c in o["overlapping_episodes"].items()}
    for tag in ROWS:
        for split in SPLITS:
            cells = run(f"eval_policy_{tag}_s0_{split}")["cells"]
            got, want = rates(cells, o["dropped_seeds"]), o["clean"][tag][split]
            assert got["by_task"] == pytest.approx(want["by_task"])
            for k in ("success_rate", "success_std_mean"):
                assert got[k] == pytest.approx(want[k])


def test_seen_without_reach_stands_next_to_combo():
    """No held-out pair is a reach, so the pages also give `seen` without it, from the evaluation files."""
    o = run("scene_overlap")
    pages = [" ".join(open(os.path.join(ROOT, p)).read().split()) for p in ("README.md", "docs/RESULTS.md")]
    seen, combo = [], []
    for tag in ("minilm", "hash", "minilm_nofilm"):
        for split, out in (("seen", seen), ("combo", combo)):
            kept = {p: [x for s, x in enumerate(c["per_seed"]) if s not in o["dropped_seeds"][p]]
                    for p, c in run(f"eval_policy_{tag}_s0_{split}")["cells"].items()}
            assert split == "seen" or not any(p.startswith("reach") for p in kept)
            kept = [v for p, v in kept.items() if not p.startswith("reach")]
            out.append((sum(sum(v) / len(v) for v in kept) / len(kept), round(20 * sum(map(sum, kept))), 20 * sum(map(len, kept))))
    (a, b, c), (x, y, z) = [[f"{r[0]:.3f}" for r in rows] for rows in (seen, combo)]
    assert f"`seen` is {a}, {b} and {c} for the three `LangPolicy` rows, against {x}, {y} and {z} on `combo`" in pages[0]
    assert (f"`seen` is {a} for this policy ({seen[0][1]} of {seen[0][2]} episodes) against {x} on `combo` ({combo[0][1]} of {combo[0][2]}), "
            f"{b} against {y} for the hashed encoder and {c} against {z} without FiLM") in pages[1]
    assert f"without reach, seen is {a}," in pages[1]
    import smolvla_eval_text as t
    n = {k: [[t.counts(t.load(r), k, task) for task in t.TASKS[1:]] for r in (3, 4, 5)] for k in ("seen", "combo")}
    (s3, s4, s5), (c3, c4, c5) = [[sum(c[0] for c in r) for r in n[k]] for k in ("seen", "combo")]
    totals = [{sum(c[1] for c in r) for r in n[k]} for k in ("seen", "combo")]
    assert totals == [{180}, {90}]
    assert f"it is {s3}, {s4} and {s5} of 180 episodes, against {c3}, {c4} and {c5} of 90." in pages[0]
    assert f"Compare the held-out pairs ({c3}/90 and {c4}/90) with these" in pages[1]


def test_scene_overlap_section():
    o = run("scene_overlap")
    cells = o["overlapping_episodes"]
    for s in o["eval_seeds"]:
        n = max(c["any_pair"][s] for c in cells.values())
        own = [f"`{p}`" for p, c in cells.items() if c["same_pair"][s]]
        assert len(own) <= 1
        assert f"| {s} | {n} of 20 | {own[0] if own else 'none'} |" in README
    kept = {}                                          # the kept seeds depend on the target colour only
    for p, drop in o["dropped_seeds"].items():
        kept.setdefault(p.split(":")[1], set()).add(tuple(s for s in o["eval_seeds"] if s not in drop))
    assert kept == {"red": {(1, 2, 3, 4)}, "green": {(0, 2, 4)}, "blue": {(0, 1, 3, 4)}}
    text = README.replace("\n", " ")
    assert "red pairs keep seeds 1-4, green pairs 0, 2 and 4, blue pairs 0, 1, 3 and 4" in text
    first, others, moved = [], [], []
    for tag, name in (("minilm", "MiniLM"), ("hash", "hashed"), ("minilm_nofilm", "MiniLM, no FiLM")):
        old = [run(f"eval_policy_{tag}_s0_{s}") for s in SPLITS]
        assert f"| {name} | " + " | ".join(f"{r['success_rate']:.3f}" for r in old) + " |" in README
        moved += [abs(r["success_rate"] - clean(tag, s)["success_rate"]) for r, s in zip(old, SPLITS)]
        red = old[0]["cells"]["reach:red"]["per_seed"]
        first.append(red[0])
        others.append(sum(red[1:]) / 4)
    assert f"The averages move by {max(moved):.3f} at most" in README
    assert (min(first), max(first)) == (0.6, 0.65)
    assert 0.225 <= min(others) + 1e-9 and max(others) <= 0.30 + 1e-9
    for split in SPLITS:                               # "the mean ± sd ranges of all three rows overlap"
        r = [clean(t, split) for t in ROWS]
        assert (max(x["success_rate"] - x["success_std_mean"] for x in r)
                <= min(x["success_rate"] + x["success_std_mean"] for x in r))


def test_contact_failure_tables():
    err = run("smolvla_diag_model")["abs_error_deg"]
    tol = run("smolvla_diag_data")["replay_success_by_chunk_offset_sd_deg"]
    for pair in ("reach:red", "push:green", "lift:red", "pick_place:red"):
        a, b = err[pair + "/training"], err[pair + "/new"]
        assert a["chunks"] == b["chunks"] == 6
        for got, shown in zip((a["chunk"], b["chunk"], a["hold_still"]),
                              next(l for l in README.splitlines() if l.startswith(f"| `{pair}` |") and "°" in l)
                              .replace("°", "").split("|")[2:5]):
            assert abs(got - float(shown)) <= 0.0501, (pair, got, shown)
        t = tol[pair + ":distractors"]
        cells = " | ".join(f"{t[k]:.2f}" for k in ("0.0", "0.5", "1.0", "2.0", "5.0"))
        assert f"| `{pair}` | {cells} |" in README
    v = run("smolvla_diag_mujoco")
    assert (v["recorded_mujoco"], v["replay_mujoco"]) == ("4.1.0", "3.13.0")
    want = {"reach": {1.0}, "push": {0.85}, "lift": {0.6, 0.65}, "pick_place": {0.6}}
    for t, w in want.items():
        assert {x for k, x in v["replay_success"].items() if k.startswith(t + ":")} == w
    assert not any(e["success"] or e["grasped"] for k, r in run("smolvla_diag_model")["closed_loop"].items()
                   if not k.startswith("reach") for e in r)


def test_weight_change_table():
    w = run("smolvla_diag_weights")["weights"]
    for name, key in (("action expert, bfloat16", "expert/bfloat16->bfloat16"),
                      ("action expert, float32 (the layers LeRobot rebuilds)", "expert/float32->float32"),
                      ("input and output projections, float32", "projections/float32->float32")):
        assert (f"| {name} | {w[key]['count'] / 1e6:.1f}M | {100 * w[key]['changed']:.1f} % | "
                f"{100 * w[key]['changed_at_bfloat16']:.1f} % |") in README
    assert w["vlm_frozen/bfloat16->bfloat16"]["changed"] == 0.0


def test_run2_tables():
    """Run 2 (float32 expert, own layouts): every number in its README/RESULTS text comes from runs/*.json."""
    w = run("smolvla_run2_diag_weights")["weights"]
    for name, key in (("run 2: action expert, trained in float32", "expert/bfloat16->float32"),
                      ("run 2: action expert, float32 (the layers LeRobot rebuilds)", "expert/float32->float32"),
                      ("run 2: input and output projections, float32", "projections/float32->float32")):
        assert (f"| {name} | {w[key]['count'] / 1e6:.1f}M | {100 * w[key]['changed']:.1f} % | "
                f"{100 * w[key]['changed_at_bfloat16']:.1f} % |") in README
    assert w["vlm_frozen/bfloat16->float16"]["changed"] < 0.001

    m = run("smolvla_run2_diag_model")
    e1, e2 = run("smolvla_diag_model")["abs_error_deg"], m["abs_error_deg"]
    pairs = ("reach:red", "push:green", "lift:red", "pick_place:red")
    for p in pairs:
        assert e2[p + "/training"]["chunks"] == e2[p + "/new"]["chunks"] == 15
        section = README.split("#### Run 2:", 1)[1].split("#### Run 3:", 1)[0]
        line = next(l for l in section.splitlines() if l.startswith(f"| `{p}` |") and "°" in l)
        shown = [float(x) for x in line.replace("°", "").split("|")[2:5]]
        for got, want in zip(shown, (e1[p + "/training"]["chunk"], e2[p + "/training"]["chunk"], e2[p + "/new"]["chunk"])):
            assert abs(got - want) <= 0.0501, (p, got, want)
    train = [e2[p + "/training"]["chunk"] for p in pairs]
    new = [e2[p + "/new"]["chunk"] for p in pairs]
    assert f"cut that error to {min(train):.1f}-{max(train):.1f}°" in README
    lo, hi = map(float, re.search(r"the error is ([\d.]+)-([\d.]+)°", README).groups())
    assert abs(lo - min(new)) <= 0.0501 and abs(hi - max(new)) <= 0.0501, (lo, hi, new)
    assert f"it is still {min(train):.1f}-{max(train):.1f}°" in README
    gain = [e1[p + "/training"]["chunk"] / e2[p + "/training"]["chunk"] for p in pairs]
    gap = [e2[p + "/new"]["chunk"] / e2[p + "/training"]["chunk"] for p in pairs]
    assert f"demonstrations {min(gain):.1f}-{max(gain):.1f}x" in README.replace("\n", " ")
    assert f"it is {min(gap):.1f}-{max(gap):.1f}x the training-layout error" in README.replace("\n", " ")
    closed = [e for r in m["closed_loop"].values() for e in r]
    assert len(closed) == 8 and not any(e["success"] or e["grasped"] for e in closed)
    cm = [e["closest_cm"] for e in closed]
    assert f"within {min(cm):.1f}-{max(cm):.1f} cm" in README.replace("\n", " ")

    s = run("smolvla_run2_smoke")
    tally = {}
    for key, c in s["cells"].items():
        assert c["n_episodes"] * len(c["seeds"]) == 1
        split, task = key.split("/")[0], c["task"].split(":")[0]
        won, n = tally.get((split, task), (0, 0))
        tally[(split, task)] = (won + round(c["success_rate"]), n + 1)
    tasks = ("reach", "push", "lift", "pick_place")
    for label, split in (("training pairs, new layouts", "seen"), ("held-out pairs", "combo")):
        cells = " | ".join("{}/{}".format(*tally[(split, k)]) if (split, k) in tally else "n/a" for k in tasks)
        assert f"| {label} | {cells} |" in README
    reach = tally[("seen", "reach")]
    other = [sum(tally[("seen", k)][i] for k in tasks[1:]) for i in (0, 1)]
    held = [sum(v[i] for (sp, _), v in tally.items() if sp == "combo") for i in (0, 1)]
    assert (f"solved {reach[0]} of {reach[1]} `reach` pairs, {other[0]} of {other[1]} other training pairs "
            f"and {held[0]} of {held[1]} held-out pairs") in README


def test_run3_training():
    """Run 3 (192x256 images): weight table from runs/*.json; the step shortfall stated against run 2's count."""
    w = run("smolvla_run3_diag_weights")["weights"]
    for name, key in (("run 3: action expert, trained in float32", "expert/bfloat16->float32"),
                      ("run 3: action expert, float32 (the layers LeRobot rebuilds)", "expert/float32->float32"),
                      ("run 3: input and output projections, float32", "projections/float32->float32")):
        assert (f"| {name} | {w[key]['count'] / 1e6:.1f}M | {100 * w[key]['changed']:.1f} % | "
                f"{100 * w[key]['changed_at_bfloat16']:.1f} % |") in README
    assert w["vlm_frozen/bfloat16->float16"]["changed"] < 0.001
    text = README.replace("\n", " ")
    assert "gave 8,327 steps" in text and "not run 2's 11,625" in text
    assert f"image size and {round(100 * (1 - 8327 / 11625))} % fewer steps" in text
    assert "Kaggle notebook GPU (one NVIDIA Tesla T4, 16 GB)" in text


@pytest.mark.parametrize("number", (3, 4))
def test_run3_run4_evaluation_tables(number):
    """Published evaluation rows must match the saved diagnostics and smoke cells."""
    section = README.split(f"#### Run {number}:", 1)[1].split("#### ", 1)[0]
    model = run(f"smolvla_run{number}_diag_model")
    assert model["mujoco"] == "3.13.0"
    for pair in ("reach:red", "push:green", "lift:red", "pick_place:red"):
        errors = model["abs_error_deg"]
        values = [errors[f"{pair}/{layout}"][metric]
                  for layout in ("training", "new") for metric in ("first10", "chunk")]
        assert all(errors[f"{pair}/{layout}"]["chunks"] == 15 for layout in ("training", "new"))
        assert f"| `{pair}` | " + " | ".join(f"{v:.2f}°" for v in values) + " |" in section

    smoke = run(f"smolvla_run{number}_smoke")
    total_wins = total_n = 0
    for split, label in (("seen", "training pairs, new layouts"), ("combo", "held-out pairs")):
        counts = []
        for task in ("reach", "push", "lift", "pick_place"):
            cells = [c for key, c in smoke["cells"].items() if key.startswith(f"{split}/{task}:")]
            assert all(c["n_episodes"] == 1 and c["seeds"] == [0] for c in cells)
            wins = sum(round(c["success_rate"]) for c in cells)
            total_wins += wins
            total_n += len(cells)
            counts.append(f"{wins}/{len(cells)}" if cells else "n/a")
        assert f"| {label} | " + " | ".join(counts) + " |" in section
    assert (total_wins, total_n) == ({3: 4, 4: 2}[number], 12)
    short = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert f"run {number}: {total_wins}/{total_n}" in short
    for key, episodes in model["closed_loop"].items():
        assert len(episodes) == 1
        e = episodes[0]
        assert f"| `{key}` | {int(e['success'])}/1 | {int(e['grasped'])}/1 | {e['closest_cm']:.1f} cm |" in section
    assert "one episode per pair" in section and "4 threads" in section
    assert "Not evaluated yet" not in section and "wait for the same CPU eval" not in section


def test_short_readme_headline_numbers():
    """The short page repeats a few results in its own words: tie those sentences to the run files too."""
    short = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    cpp = [x["cpp_p50"] for x in run("act_cpp")["step_ms_rounds"]]
    assert f"The policy step runs in {min(cpp):.2f}-{max(cpp):.2f} ms p50" in short
    old = [run(f"eval_policy_minilm_s0_{s}") for s in SPLITS]
    assert all(r["n_episodes"] == 20 for r in old) and "20 episodes per evaluation seed" in short
    assert ("with all 5 seeds the MiniLM row was {:.3f}, {:.3f} and {:.3f}".format(*(r["success_rate"] for r in old))
            in short)
    z = run("smolvla_zero_shot")
    per_task = {c["n_episodes"] * len(c["seeds"]) for c in z["cells"].values()}
    assert len(per_task) == 1
    assert (f"| 0 of {sum(c['n_episodes'] for c in z['cells'].values())} episodes ({per_task.pop()} per task); "
            f"{z['forward_s_p50']:.2f} s per action chunk on CPU |") in short
    err = [v["chunk"] for k, v in run("smolvla_diag_model")["abs_error_deg"].items() if k.endswith("/training")]
    assert f"its joint error is {min(err):.0f}-{max(err):.0f}° on its own demonstrations" in short


def test_results_page_restatements():
    """docs/RESULTS.md says its main numbers several times (table, key points, prose).
    The tests above find each number once in README + RESULTS; these tie the other places."""
    page = open(os.path.join(ROOT, "docs", "RESULTS.md"), encoding="utf-8").read()
    want = []
    rate = {t: [clean(t, s) for s in SPLITS] for t in ROWS}
    three = lambda t, sep: sep.join(f"{r['success_rate']:.3f}" for r in rate[t])
    last = run("policy_minilm_s0")["trace"][-1]
    episodes = run("policy_minilm_s0")["cfg"]["train_episodes"]
    m = rate["minilm"]
    want += ["Seen {:.3f}, paraphrase {:.3f}, combo {:.3f}".format(*(r["success_rate"] for r in m)),
             f"L1 is {last['val_l1']:.3f} on held-out demonstration episodes against {last['train_l1']:.3f} on "
             f"training ones from {episodes} episodes",
             f"MiniLM {three('minilm', ' / ')}, hashed {three('hash', ' / ')} and no-FiLM {three('minilm_nofilm', ' / ')}",
             f"episodes is {last['val_l1']:.3f} against {last['train_l1']:.3f} on the training ones",
             f"from {episodes} training episodes"]
    for split, r in zip(SPLITS, m):
        tasks = " | ".join(f"{r['by_task'][t]:.2f}" if t in r["by_task"] else "—"
                           for t in ("reach", "push", "lift", "pick_place"))
        want.append(f"| {split} | {r['success_rate']:.3f} | {r['success_std_mean']:.3f} | {tasks} |")
    for tag, name in (("minilm", "MiniLM"), ("hash", "hashed"), ("minilm_nofilm", "MiniLM, no FiLM")):
        want.append(f"| {name} | " + " | ".join(cell(r) for r in rate[tag]) + " |")

    z = run("smolvla_zero_shot")
    p50, ratio = f"{z['forward_s_p50']:.2f}", f"{z['forward_s_p50'] / 0.05:.0f}"
    total = sum(c["n_episodes"] for c in z["cells"].values())
    timing = f"{p50} s (p90 {z['forward_s_p90']:.2f} s, n = {z['n_forward']})"
    assert page.count(timing) == 2                          # results table and the zero-shot section
    assert page.count(f"{ratio}x the 50 ms control period") == 3
    want += [f"zero-shot scores 0 of {total} and costs {p50} s per chunk",
             f"costs\n{p50} s on 8 CPU threads, which is {ratio}x",
             f"\n0 of {total} episodes, as expected"]

    g = run("lora_gate")
    best = f"{g['step_s_best']:.2f}"
    want += [f"The LoRA gate passed at {best} s/step",
             f"stand-in of {g['params_total'] / 1e6:.1f}M parameters,\n{g['params_trainable'] / 1e6:.2f}M trainable "
             f"({100 * g['params_trainable'] / g['params_total']:.2f}%), **{best} s per step on {g['threads']} threads, "
             f"best of {len(g['step_s'])} -> {g['verdict']}**",
             f"under {g['gate_s']:.0f} s/step, else NO-GO"]

    c = run("minilm_cosines")
    want += [f'sits {c["other_task"][1]:.2f} from "push the red cube to the target" and {c["other_colour"][1]:.2f}',
             f'**{c["other_task"][1]:.2f} from "push the red cube to the target"** and {c["other_colour"][1]:.2f} from']

    replay = run("smolvla_diag_mujoco")["replay_success"]
    span = lambda task: sorted({v for k, v in replay.items() if k.startswith(task + ":")})
    one = lambda task: "-".join(f"{v:.2f}" for v in span(task))
    want.append(f"succeed on {one('reach')} of `reach` episodes, {one('push')}\nof `push`, {one('lift')} of `lift` "
                f"and {one('pick_place')} of `pick_place`")

    e3, e4 = (run(f"smolvla_run{n}_diag_model")["abs_error_deg"] for n in (3, 4))
    pairs = ("reach:red", "push:green", "lift:red", "pick_place:red")
    lower = lambda layout, metric: sum(e3[f"{p}/{layout}"][metric] < e4[f"{p}/{layout}"][metric] for p in pairs)
    say = lambda n: "all 4" if n == 4 else f"{n} of 4"
    want += [f"lower first10 error in {say(lower('training', 'first10'))} training cells and "
             f"{say(lower('new', 'first10'))} new-layout cells",
             f"Full-chunk error is lower in {say(lower('training', 'chunk'))} training cells and "
             f"{say(lower('new', 'chunk'))} new-layout cells",
             f"({e3['push:green/new']['chunk']:.2f}° versus {e4['push:green/new']['chunk']:.2f}°)"]
    probes = [run(f"probe_language_{t}_s0") for t in ROWS]
    cost = lambda part, key: [100 * (p[part][key] / p[part]["l1_recorded"] - 1) for p in probes]
    span = lambda v, fmt: f"{min(v):{fmt}}-{max(v):{fmt}} %"
    held, train = probes[0]["val"]["episodes"], probes[0]["train"]["episodes"]
    want += [f"On the {held} held-out episodes the wrong colour costs {span(cost('val', 'l1_wrong_colour'), '.1f')} "
             f"and the wrong task {span(cost('val', 'l1_wrong_task'), '.0f')}; on the\n{train} training episodes "
             f"the wrong colour costs {span(cost('train', 'l1_wrong_colour'), '.0f')}",
             f"it costs\n{span(cost('val', 'l1_other_image'), '.0f')} on held-out episodes and "
             f"{span(cost('train', 'l1_other_image'), '.0f')} on training ones"]
    for w in want:
        assert w in page, w


def test_results_page_setup_numbers():
    """Counts, seeds, versions and ranges that docs/RESULTS.md states around its tables."""
    page = open(os.path.join(ROOT, "docs", "RESULTS.md"), encoding="utf-8").read()
    half_up = lambda v: f"{int(v * 100 + 0.5 + 1e-9) / 100:.2f}"       # 0.225 is printed as 0.23
    want = []

    z = run("smolvla_zero_shot")
    total = sum(c["n_episodes"] for c in z["cells"].values())
    want += [f"| {z['episodes']} episodes per task, 0 of {total} |", f"| task | success ({z['episodes']} episodes each) |"]

    o = run("scene_overlap")
    seeds, demos = o["eval_seeds"], sum(len(v) for v in o["demo_scene_seeds"].values())
    want += [f"\n{demos} demonstrations with every evaluation reset", f"so the {demos} demonstrations cover"]

    def kept(colour):
        drops = {tuple(v) for k, v in o["dropped_seeds"].items() if k.endswith(":" + colour)}
        assert len(drops) == 1, (colour, drops)
        gone = drops.pop()
        keep = [s for s in seeds if s not in gone]
        if keep == list(range(keep[0], keep[-1] + 1)):
            return f"{keep[0]}-{keep[-1]}"
        return ", ".join(map(str, keep[:-1])) + f" and {keep[-1]}"
    want.append(f"red pairs keep seeds {kept('red')}, green pairs {kept('green')}, blue\npairs {kept('blue')}.")
    free = [s for i, s in enumerate(seeds) if not any(v["any_pair"][i] for v in o["overlapping_episodes"].values())]
    assert len(free) == 1
    want.append(f"Only seed {free[0]} has no overlap of any kind, one seed of {o['episodes_per_seed']} episodes.")

    red = [run(f"eval_policy_{t}_s0_seen")["cells"]["reach:red"]["per_seed"] for t in ROWS]
    first, rest = [p[0] for p in red], [sum(p[1:]) / len(p[1:]) for p in red]
    want.append(f"{min(first):.2f}-{max(first):.2f} on `seen` at seed {seeds[0]}, against a mean of "
                f"{half_up(min(rest))}-{half_up(max(rest))} over\nseeds {seeds[1]}-{seeds[-1]}.")
    src = open(os.path.join(ROOT, "eval_language.py"), encoding="utf-8").read()
    want.append(f"now starts at evaluation seed {re.search(r'^FIRST_SEED = ([0-9]+)$', src, re.M).group(1)},")

    chunks = lambda name: {v["chunks"] for v in run(name)["abs_error_deg"].values()}
    assert chunks("smolvla_diag_model") == {6} and "five body joints, 6 chunks per\ncell from 2 episodes" in page
    later = [chunks(f"smolvla_run{n}_diag_model") for n in (2, 3, 4, 5)]
    assert later == [{15}] * 4 and page.count("15 chunks per cell from 5 episodes") == 4

    same = run("smolvla_diag_weights")["weights"]["expert/bfloat16->bfloat16"]["changed"]
    want.append(f"**{100 * (1 - same):.0f} % of the action expert ended where it started.**")

    d, mj = run("smolvla_diag_data"), run("smolvla_diag_mujoco")
    by_sd = d["replay_success_by_chunk_offset_sd_deg"]
    exact = [v["0.0"] for v in by_sd.values()]
    header = "| pair | 0° | 0.5° | 1° | 2° | 5° |"
    assert all(f"{float(c[:-1]):.1f}" in v for c in header.split(" | ")[1:] for v in by_sd.values() for c in [c.strip(" |")])
    want += [header, f"random offset per 50-step chunk, {d['episodes_per_pair']} episodes per pair, success by offset sd:",
             f"(replay through the SO-100 conversion keeps {min(exact):.2f}-{max(exact):.2f})",
             f"Re-recording `push:green` under {mj['recorded_mujoco']} gives",
             f"Kaggle log; {mj['replay_mujoco']}, which the evaluation used,"]

    a = run("act_cpp")
    assert a["onnxruntime"] == a["ort_version_cpp"]
    want.append(f"C++ ONNX Runtime {a['onnxruntime']}, all on {a['threads']} thread,\nalternating over {a['rounds']} rounds "
                f"of {a['n_time']:,} steps (`runs/act_cpp.json`")

    red, blue = run("act_closed_loop"), run("act_closed_loop_reach_blue")
    control = [run("act_closed_loop_control"), run("act_closed_loop_reach_blue_control")]
    n = red["episodes"]
    assert blue["episodes"] == n and all(c["episodes"] == n for c in control)
    both = red["per_episode"] + blue["per_episode"]
    over = [e["first_step_over_1e-3"] for e in both if e["first_step_over_1e-3"] is not None]
    assert red["success_torch"] == red["success_onnx"]
    assert {c["max_action_diff"] for c in control} == {0.0} and "differs by exactly 0 on both\ntasks" in page
    want += [f"own copy of the same seeded episode, {n} episodes per task,",
             f"outcome in {red['same_outcome']} of {n}, {red['success_torch']} successes each.",
             f"{blue['same_outcome']} of {n}, {blue['success_torch']} successes against {blue['success_onnx']};",
             f"in {len(over)} of {len(both)} episodes the executed actions differ by more than 1e-3\nrad after "
             f"{min(over)}-{max(over)} steps, by up to {max(e['max_action_diff'] for e in both):.2f} rad.",
             f"not on matching trajectories; {len(both)} episodes cannot tell"]
    for w in want:
        assert w in page, w


def test_smolvla_many_episode_evaluation():
    """The 30-episodes-per-pair rows and sentences are read from the two Kaggle evaluation files."""
    import smolvla_eval_text as t
    short = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for number, images in ((3, "192x256"), (4, "96x128")):
        d = t.load(number)
        assert d["training_scene_overlap"] == 0 and d["device"] == "cuda"
        assert (d["episodes"], d["seeds"], d["first_seed"]) == (10, 3, 9)
        assert len(d["cells"]) == 21
        assert all(c["n_episodes"] == 10 and c["seeds"] == [9, 10, 11] for c in d["cells"].values())
        for row in t.rows(number):
            assert row in README
        assert t.short_row(number, images) in short
    for sentence in t.sentences():
        assert sentence in README
    assert "30 episodes per pair" in short and "Kaggle T4" in short and "one training run each" in short
