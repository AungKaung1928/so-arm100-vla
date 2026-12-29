# Run 5: does twice the number of cube layouts help SmolVLA?

Written 2026-12-28, before the recording, the training and the evaluation.

## Question

Run 4 was trained on 40 demonstrations for each of 9 (task, colour) pairs. Run 5 has 80, all on new cube layouts, with the
same image size (96 x 128), the same 8,327 steps and the same recipe. Does it succeed more often on layouts neither run has seen?

## Two sessions instead of one

`smolvla_run5_layouts.ipynb` does everything in one session. Run 4's log shows that this does not fit: recording 360 episodes took
7,952 s and training 8,327 steps took 7.3 h. The 20-step timing test predicted 5.9 h, so the step limit in the notebook would not
have caught it. With 720 episodes the session would end near the 12 h limit, where Kaggle keeps nothing. So:

1. `smolvla_run5_record.ipynb`, CPU session: records the 720 episodes and saves `sim_smolvla.zip`.
2. `smolvla_run5_train.ipynb`, one T4: trains from that file.
3. `smolvla_eval.ipynb`, T4: the evaluation of runs 3 and 4, unchanged.

The commands inside are those of the one-session notebook (`tests/test_run4_notebook.py`). One difference to run 4 stays: its
demonstrations were recorded on the processor of a GPU machine, run 5's on that of a CPU machine.

## Evaluation and decision rule

30 episodes per pair: 10 for each of evaluation seeds 9, 10 and 11, the same layouts as run 4 (`runs/smolvla_run4_eval.json`).

- **Main number:** success on the 9 training pairs with the training instructions, run 5 minus run 4. Run 4 has 35 of 270.
- **Interval:** the result file keeps one rate per (pair, evaluation seed), so there are 27 differences. 95 % percentile
  bootstrap over these 27, 10,000 resamples, generator seed 0.

| 95 % interval of the difference | Conclusion |
|---|---|
| lower end above 0 | run 5 succeeds more often than run 4 |
| contains 0 | no difference shown |
| upper end below 0 | run 5 succeeds less often than run 4 |

- Held-out pairs and reworded instructions are reported, without a conclusion.
- If the training log ends before step 8,327, the comparison is not made at equal steps, and the result says so first.

The result is published whatever it is.

## What it cannot show

- That more layouts help in general: one training run per checkpoint. In this project the training seed alone has moved
  success of a small policy by several tenths. The interval covers the evaluation episodes, not another training run.
- Whether the layouts or the number of different frames matter. Both double, and each frame is seen half as often.
- Anything on a real arm.

## Status

- 2026-12-28, recording finished: 720 episodes, 39,444 frames, 5.2 h on a CPU machine.
- Training finished on one T4 (2026-12-28 14:31 to 21:22 UTC): all 8,327 steps, so the comparison with run 4 is at equal steps. 6.84 h, about 7 epochs
  (run 4: about 14). Training loss 0.694 at step 50 and 0.067 at the end; run 4 ended at 0.035
  (`runs/smolvla_train_runs.json`). Run 5 saw each frame about half as often, so the higher loss alone does not say which run is better.
- Evaluation finished on one T4 (2026-12-29). No difference between run 5 and run 4 is shown on new layouts: 33/270 against 35/270 on the training pairs, difference -0.007, 95 % interval -0.059 to +0.044. Table: [docs/RESULTS.md](../docs/RESULTS.md#run-5-80-cube-layouts-per-pair-8327-steps).
