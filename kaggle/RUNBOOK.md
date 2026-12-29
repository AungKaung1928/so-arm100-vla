# Kaggle run: SmolVLA fine-tune

One Kaggle session produces `smolvla_sim.zip`; the checks after the download run on the laptop, the
30-episodes-per-pair evaluations of runs 3-5 on Kaggle ([below](#evaluation-on-kaggle-kagglesmolvla_evalipynb)).

## Before the click (laptop, under a minute, one core)

```
python kaggle/preflight.py      # Python >= 3.12 with lerobot 0.6.1 and so-arm100-sim
```

It records 1 episode for 2 pairs with the notebook's own record command, parses the notebook's
`lerobot-train` arguments with lerobot 0.6.1, and loads one batch (action chunk 50 x 6).
It does not load the model: GPU memory at batch 32 and s/step are first measured on Kaggle.
It uses the installed so-arm100-sim and refuses if that changes any line of the commit the notebook
installs (`SIM_REV` in `make_notebook.py`).

## What changed since the first run (2026-12-12)

| First run | Now | Why |
|---|---|---|
| trained weights in bfloat16 | float32 (`train_f32.py`) | 45 % of the expert's bfloat16 weights ended equal to the base checkpoint |
| frozen VLM in bfloat16, 13.5 s/step | float16 or float32, whichever the timing runs find faster | a T4 has no bfloat16 hardware; the speed-up is not measured yet |
| MuJoCo unpinned (4.1.0) | 3.13.0, as in the evaluation | contacts differ |
| the same cube layouts for all 9 pairs | own layouts per pair, apart from the evaluation scenes | about 20 layouts in 180 episodes |
| 20 episodes per pair, 2.5 h | 40 per pair, up to 8 h | about 2 epochs was short |

Evidence: `docs/RESULTS.md`, "Why the contact tasks fail".

## Clicks

0. No Kaggle account yet: register at kaggle.com, then verify a phone number in the account
   settings. Without it the GPU and Internet options in step 2 stay greyed out. Once per account.
1. kaggle.com, signed in. **Create -> New Notebook**, then **File -> Import Notebook** and upload
   `kaggle/smolvla_finetune.ipynb`.
2. Right panel, **Session options**: Accelerator **GPU T4 x2** (one GPU is used), Internet **on**.
   Both need the phone-verified account.
3. **Save Version -> Save & Run All (Commit)**. The run continues with the browser closed.
   Do not use the interactive "Run All": an idle interactive session is stopped and its files are lost.
4. When the version shows **Complete**: open it, **Output** tab, download `smolvla_sim.zip`,
   `train.log` and the two `timing_*.log` files.

## Expected time

| Step | Estimate | Basis |
|---|---|---|
| Install (venv, lerobot, torch) | 5-10 min | first run |
| Record 360 episodes (9 pairs x 40) | about 2 h | first run: 180 episodes in 62 min |
| Timing runs, 2 x 20 steps | 10-20 min | includes the model download; up to 3 batch sizes each |
| Fine-tune | up to 8 h | `TRAIN_HOURS`, cut so that training ends 11 h after the start |
| Zip | 1-3 min | about 1.1 GB, stored without compression |

Total about 10-11 h of the 12 h session limit and of the 30 h weekly GPU quota.

## If it fails

| Sign | Cause | Do |
|---|---|---|
| Cell 2 stops at `pip`/`uv` | Internet off | turn Internet on, run again |
| `nvidia-smi` prints nothing | no GPU selected | set the accelerator, run again |
| `every timing run failed` | not a memory problem if batch 8 fails too | read the `timing_*.log` files in the Output tab |
| `training failed` | see the last lines printed | `train.log` in the Output tab has the full log |

`train.log` is written while training runs, so it survives a stopped session.
The venv, dataset and checkpoints are in `/kaggle/temp` and are not saved: only the zip and the logs are.

## Check the result (laptop)

```
mkdir -p runs/kaggle_run2 && unzip smolvla_sim.zip -d runs/kaggle_run2      # runs/* is git-ignored
grep -c "updt_s" runs/kaggle_run2/train/train.log                          # log lines, one per 50 steps
tail -3 runs/kaggle_run2/train/train.log                                   # last step = planned steps, loss
python eval_smolvla_ft.py --ckpt runs/kaggle_run2/train/checkpoints/last/pretrained_model \
    --episodes 1 --splits combo --out runs/smolvla_run2_smoke.json         # smallest first
```

Evaluation is CPU inference at about 3.16 s per 50-step chunk on 8 threads (measured, README), so the smoke is
1 episode on the held-out pairs; the full table (`--episodes 10`, all splits) takes hours
at that rate: run it thread-capped and in the background. Label training numbers "Kaggle T4" and evaluation numbers
with the laptop CPU and thread count.

A fine-tune counts as working when the loss in `train.log` falls and the seen-pair success is
above the zero-shot 0.00; the held-out `combo` split is the number that answers the project's
question (does the colour word bind to a task it was never paired with).

## Run 3 (images 192x256)

One change against run 2: demonstrations recorded at 192x256 instead of 96x128 (at 96x128 the cube is about
6x3 px in the front camera), steps capped at run 2's 11,625. Notebook: `kaggle/smolvla_run3.ipynb`
(`python kaggle/make_notebook.py --height 192 --width 256 --max-steps 11625 --out kaggle/smolvla_run3.ipynb`).
What happened (2026-12-18): the timing run measured 3.46 s per step at 192x256, so the 8 h budget allowed 8,327
steps and the cap never applied. Run 3 therefore also trained 28 % fewer steps than run 2; a step-matched comparison
needs a 96x128 run stopped at 8,327 steps (run 4 below), or a 192x256 run split over two sessions.
Unzip to `runs/kaggle_run3` and check it as above. `eval_smolvla_ft.py` and `diag_contact.py` read the image size
from `train/recording_log.json` in the zip, so they render at 192x256 without a flag (they print it).
Compare with run 2 through the same `diag_contact.py model` cells: if the cube was too small to see, the joint error
falls on both the policy's own demonstrations and the unseen layouts; if not, the next run tests more layouts per pair.

## Run 4 (step-matched control for run 3)

Run 2's recipe and 96x128 images, stopped at run 3's 8,327 steps, so run 3 and run 4 differ only in image size
(same data seed, same 360 episodes, same learning-rate schedule length). Notebook: `kaggle/smolvla_run4_control.ipynb`
(`python kaggle/make_notebook.py --height 96 --width 128 --max-steps 8327 --out kaggle/smolvla_run4_control.ipynb`).
Unzip to `runs/kaggle_run4` and run the same `diag_contact.py model` cells. Run 3 against run 4 = the image-size
effect at equal steps; run 4 against run 2 = the effect of 8,327 against 11,625 steps at 96x128.

## Run 5 (80 layouts per pair)

**Run it as two sessions, record then train: [RUN5_PLAN.md](RUN5_PLAN.md)**, which also holds the evaluation rule. The one-session
notebook below would end near the 12 h limit.

Run 4's recipe (96x128 images, 8,327 steps) with 80 instead of 40 demonstrations per pair, recorded with seed 2, so
all 720 cube layouts are new: none is a layout of runs 2-4 and none is an evaluation scene (`tests/test_run4_notebook.py`).
Notebook: `kaggle/smolvla_run5_layouts.ipynb`
(`python kaggle/make_notebook.py --max-steps 8327 --episodes-per-pair 80 --seed 2 --out kaggle/smolvla_run5_layouts.ipynb`).
Run 5 against run 4 = twice the layouts at equal steps (each layout is seen half as often). Recording takes about twice
run 4's 2.2 h; if the log shows fewer steps, the
comparison is confounded and says so. Evaluate with `kaggle/smolvla_eval.ipynb` (30 episodes per pair, seeds 9-11).

## Evaluation on Kaggle (`kaggle/smolvla_eval.ipynb`)

`python kaggle/make_eval_notebook.py` writes it. Attach the training notebook as an input; it runs
`eval_smolvla_ft.py --device cuda --episodes 10 --seeds 3 --first-seed 9` over the seen, held-out and paraphrase
splits and saves `smolvla_eval.json` and `eval.log`. The script stops if an evaluation scene is a recording scene.
