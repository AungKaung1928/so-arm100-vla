# so-arm100-vla

[![ci](https://github.com/AungKaung1928/so-arm100-vla/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/so-arm100-vla/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](.github/workflows/ci.yml)

Language-conditioned multitask policy for simulated SO-ARM100 tabletop tasks, trained from scratch on scripted demonstrations and tested on instructions and (task, colour) pairs it never saw. The policy step runs in 0.35-0.44 ms p50 through the ONNX Runtime C++ API (one thread), and a ROS 2 node wraps it (tested in CI).

<img src="docs/media/demo.gif" width="640" alt="Two reach:red episodes of the hash-encoder policy, front camera: left reaches the red cube at step 54, right never does in 100 steps">

The hash-encoder policy on `reach:red`, real time: one episode it solves, one it does not. It solved 4 of 8 such episodes, all on scenes from the `reach:red` demonstrations (`runs/act_closed_loop.json`); rebuild with `scripts/make_demo.py`.

Success rate per split, nominal physics, 20 episodes per evaluation seed and (task, colour) cell, 3 or 4 seeds per cell, mean ± sd over seeds, one training seed per row. Measured 2026-09-24. **Correction, 2026-12-23:** some evaluation scenes had the cube layout of a training demonstration. Those seeds are left out here; with all 5 seeds the MiniLM row was 0.110, 0.097 and 0.027 ([which scenes](docs/RESULTS.md#evaluation-scenes-that-were-in-the-training-data)).

| policy | `seen` (training templates, training pairs) | `paraphrase` (held-out templates) | `combo` (held-out pairs) |
|---|---|---|---|
| `LangPolicy`, MiniLM encoder, FiLM | 0.102 ± 0.081 | 0.098 ± 0.060 | 0.036 ± 0.051 |
| `LangPolicy`, hashed bag-of-words encoder | 0.083 ± 0.040 | 0.065 ± 0.046 | 0.029 ± 0.018 |
| `LangPolicy`, MiniLM, no FiLM | 0.127 ± 0.059 | 0.099 ± 0.035 | 0.029 ± 0.026 |
| SmolVLA fine-tune, run 3 (192x256 images), new cube layouts, 10 episodes x 3 seeds per pair | 33/270 (0.122) | 28/270 (0.104) | 1/90 (0.011) |
| SmolVLA fine-tune, run 4 (96x128 images), new cube layouts, 10 episodes x 3 seeds per pair | 35/270 (0.130) | 23/270 (0.085) | 3/90 (0.033) |
| SmolVLA fine-tune, run 5 (96x128 images), new cube layouts, 10 episodes x 3 seeds per pair | 33/270 (0.122) | 20/270 (0.074) | 1/90 (0.011) |
| SmolVLA-base, zero-shot, inference only | 0 of 40 episodes (10 per task); 3.16 s per action chunk on CPU | not run | not run |
| scripted expert, so-arm100-sim bench: red cube, no distractors, 100 episodes x 5 seeds per task (corrected 2026-12-31: this row held development readings, push 0.8–0.9) | 1.00 ± 0.00 reach, 0.76 ± 0.07 push, 0.93 ± 0.02 lift, 0.93 ± 0.01 pick_place | n/a | n/a |

`seen` and `combo` are not the same mix of tasks: no held-out pair is a `reach`, and `reach` is the easiest task. Without `reach`, `seen` is 0.044, 0.015 and 0.026 for the three `LangPolicy` rows, against 0.036, 0.029 and 0.029 on `combo`; for SmolVLA runs 3, 4 and 5 it is 7, 7 and 11 of 180 episodes, against 1, 3 and 1 of 90. So most of the gap between the two columns is the task mix, and with so few successes the table does not show that new pairs are harder. Also, the policies do not see the same pictures: `LangPolicy` gets one camera (front), the SmolVLA fine-tunes get three (top, front, side), and zero-shot SmolVLA-base gets the front picture in all three of its camera inputs. So a difference between the rows is not a difference between the models alone.

```mermaid
flowchart LR
    I["instruction<br/>e.g. 'pick up the red cube'<br/>5 training + 3 held-out templates per task"] --> E
    subgraph E["text encoder, 384-d"]
        direction TB
        M["MiniLM all-MiniLM-L6-v2<br/>22M params, frozen"]
        H["hashed words + bigrams<br/>no parameters, no semantics"]
    end
    C["front camera 96x128<br/>small CNN → FiLM → 32 keypoints"]
    P["proprio, 6 joints"]
    E -- "FiLM on CNN features<br/>(--no-film: token only)" --> C
    E --> T
    C --> T
    P --> T
    T["3 tokens → 128-wide transformer<br/>0.8M params, L1 loss<br/>162 training episodes"] --> A["chunk of 10 joint targets<br/>ChunkEnsembler → arm at 20 Hz"]
```

Success rates are low: 0.8M parameters trained on 162 episodes. That is the baseline the SmolVLA fine-tune ([`kaggle/RUNBOOK.md`](kaggle/RUNBOOK.md)) has to beat. Run 1, 676 steps on a Kaggle T4: in a smoke check of one episode per pair it solved 3 of 3 `reach` pairs, 0 of 6 other training pairs and 0 of 3 held-out pairs, all on one cube layout that was in its training data; its joint error is 6-11° on its own demonstrations, and the contact tasks need about 1° or less ([why it fails](docs/RESULTS.md#why-the-contact-tasks-fail)). Run 2 (float32 action expert, 40 own cube layouts per pair, 11,625 steps, 9 h on a T4) cut that error to 3.6-6.3°, but on cube layouts it never saw the error is 4.9-11.9° and the same smoke check solved 1 of 3 `reach` pairs, 0 of 6 other training pairs and 0 of 3 held-out pairs ([run 2](docs/RESULTS.md#run-2-float32-expert-own-layouts-11625-steps)). Run 3 changes the camera images from 96x128 to 192x256; the 8 h limit on Kaggle stopped it at 8,327 steps, so it also trained less than run 2 ([run 3](docs/RESULTS.md#run-3-192x256-images-8327-steps)); run 4 uses 96x128 at the same 8,327 steps as a control ([run 4](docs/RESULTS.md#run-4-96x128-images-8327-steps-control-for-run-3)). On new layouts, smoke counts are run 3: 4/12 and run 4: 2/12, one episode per pair. Larger images modestly reduce joint error in the sampled cells; neither closed-loop diagnostic grasps the cube (0/8 each). With 30 episodes per pair on new layouts (10 episodes x evaluation seeds 9-11, run on a Kaggle T4, no evaluation scene among the recorded ones), runs 3 and 4 score about the same as the small policy and as each other: their rows are in the table above, one training run each ([table per task](docs/RESULTS.md#run-4-96x128-images-8327-steps-control-for-run-3)). Nearly all of their successes are `reach`. Run 5 trains on 80 instead of 40 cube layouts per pair at the same 8,327 steps. No difference between run 5 and run 4 is shown on new layouts: 33/270 against 35/270 on the training pairs, difference -0.007, 95 % interval -0.059 to +0.044. One training run each, so it does not say what more layouts do in general ([run 5](docs/RESULTS.md#run-5-80-cube-layouts-per-pair-8327-steps)).

## Quick start

Linux, Python ≥ 3.12, CPU only. The simulator ([so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim)) installs as a pinned dependency.

```bash
git clone <this repo URL>
cd so-arm100-vla
python3 -m venv .venv && . .venv/bin/activate                                  # first time only
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu   # first time only
pip install -r requirements.txt && pip install -e .                            # first time only
./verify.sh   # tests, then reruns the cheap checks against runs/*.json ("match"); about 6 min on a laptop CPU
              # it also prints the record / train / eval commands
```

A fresh clone has no recorded demonstrations (`data/multitask`) and no trained checkpoints (`runs/*.pt`): both are git-ignored. The tests and the hold-still floor run without them; `verify.sh` skips the language probe and the C++ check until they exist. `scripts/make_demo.py`, `probe_language.py` and `eval_language.py` need them, so record and train first (hash encoder: no download):

```bash
python record_data.py --root data/multitask --episodes 20                 # about 12 min on one core
python train.py --root data/multitask --encoder hash --epochs 30 --seed 0  # about four minutes; writes runs/policy_hash_s0.pt
```

Only the SmolVLA fine-tunes used a GPU: runs 1-5 trained on a free Kaggle notebook GPU (one NVIDIA Tesla T4, 16 GB), and the 30-episodes-per-pair evaluations of runs 3-5 ran on one too. Their demonstrations were also recorded on Kaggle: in the training notebook for runs 1-4, in a separate CPU session for run 5 ([`kaggle/RUNBOOK.md`](kaggle/RUNBOOK.md)). Everything else here, the smoke checks of runs 1-4 included, ran on a laptop CPU.

Recording 20 episodes per (task, colour) takes about 12 minutes on one core (2 per combination took 71 s, 2026-11-23); one evaluation of 20 × 5 episodes per cell takes about 1.7 h with `--jobs 8` (8 processes; far longer on one). Full commands, Docker and the C++ / ROS 2 builds: [docs/RESULTS.md](docs/RESULTS.md#reproducing).

## Limits

Simulation only, fixed cameras, three cubes of three colours, templated language, scripted expert. The SmolVLA row is zero-shot from a different embodiment and says nothing about SmolVLA itself. Nothing here has run on a physical arm.

## License

MIT. The bench and its vendored Menagerie model carry their own licences.
