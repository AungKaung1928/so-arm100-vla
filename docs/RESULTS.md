# so-arm100-vla: full write-up

Results, the SmolVLA and Kaggle work, edge deployment and limits behind the short [README](../README.md). `tests/test_readme.py` recomputes the result numbers here that have a tracked `runs/*.json`. Most edge timings and the INT8 numbers have no run file, so no test checks them.

### Results

| method | metric | value | condition |
|---|---|---|---|
| `LangPolicy`, MiniLM | success, `seen` | 0.102 ± 0.081 | per task: reach 0.22, push 0.04, lift 0.08, pick_place 0.01 |
| `LangPolicy`, MiniLM | success, `paraphrase` | 0.098 ± 0.060 | reach 0.23, push 0.03, lift 0.03, pick_place 0.03 |
| `LangPolicy`, MiniLM | success, `combo` | 0.036 ± 0.051 | held-out pairs `lift:blue`, `push:red`, `pick_place:green` |
| `LangPolicy`, MiniLM | final-epoch L1, training / held-out episodes | 0.057 / 0.128 | 162 training episodes, about 20 per (task, colour) pair |
| encoder ablation | success spread across the three rows | the mean ± sd ranges of all three rows overlap | base policy at 3–13%, no headroom |
| MiniLM cosine, "lift the green cube" vs | held-out paraphrases / other task / other colour | 0.38–0.84 / **0.63** / 0.82 | "hoist the green block" 0.38, "take the green cube and hold it up" 0.84; "push the red cube to the target"; "lift the blue cube" (`runs/minilm_cosines.json`) |
| SmolVLA-base, zero-shot | success | 0.00 / 0.00 / 0.00 / 0.00 | 10 episodes per task, 0 of 40 |
| SmolVLA-base | 50-step chunk inference p50 | 3.16 s (p90 3.30 s, n = 130) | 8 CPU threads; 63x the 50 ms control period |
| LoRA gate, SmolVLM-256M LM shape | s/step, batch 1, seq 256, 8 threads | **0.51 s, best of 2 → GO** | rule fixed beforehand: GO under 5 s/step; 176.7M stand-in, 0.55M trainable (0.31%) |
| evaluation | wall per policy | about 1.7 h | 20 × 5, `--jobs 8`; the written protocol of 100 × 5 would have been over 8 h |
| Docker image | tests inside | 21 passed, 2 skipped | 3.13 GB, built 2026-09-23; not rebuilt since the fix of 2026-12-29 ([Reproducing](#reproducing)) |

### Key points

- **The policy barely works, and the data is why.** Seen 0.102, paraphrase 0.098, combo 0.036, with reach at about a fifth and push, lift and pick_place at 1–8% (no combo pair is a reach; without reach, seen is 0.044, so new pairs are not shown to be harder); the final-epoch L1 is 0.128 on held-out demonstration episodes against 0.057 on training ones from 162 episodes, so it fits what it saw before language even enters, and the next experiment is more demonstrations per pair.
- **The encoder ablation has no power.** MiniLM 0.102 / 0.098 / 0.036, hashed 0.083 / 0.065 / 0.029 and no-FiLM 0.127 / 0.099 / 0.029 have overlapping mean ± sd ranges, so the ordering is noise at this success level and the test only becomes informative once the base policy is fixed.
- **MiniLM is driven by surface words, not by the colour.** "lift the green cube" sits 0.63 from "push the red cube to the target" and 0.82 from "lift the blue cube", but only 0.38 from its own paraphrase "hoist the green block" and 0.84 from "take the green cube and hold it up", which shares its words; that is why `paraphrase` is hard and `combo` asks the policy to read colour out of two nearly parallel vectors.
- **SmolVLA-base zero-shot scores 0 of 40 and costs 3.16 s per chunk.** One 50-step action chunk on 8 CPU threads is 63x the 50 ms control period, so a 450M-parameter VLA is not a real-time controller on CPU whatever its success after fine-tuning; the line is a calibration against a different embodiment, not evidence about SmolVLA.
- **The LoRA gate passed at 0.51 s/step but no fine-tune was run.** 2,000 steps would be about 0.3 h, yet the gate timed the language-model half only (no vision tower, no flow-matching head), every policy here is one training seed, and the protocol was cut from 100 to 20 episodes per seed to fit 1.7 h per evaluation (`--jobs 8`).


**Status: measured 2026-09-24.** The trained policy is weak (10% on seen
instructions, 4% on held-out combinations) and the encoder ablation is
inside its own noise. The numbers that have a run file are produced by the named
command and copied from its JSON in `runs/`; the edge tables say which numbers have none.

It **is**: a 128-wide transformer over three tokens (a frozen sentence
embedding, 32 image keypoints from a small CNN, the arm's proprioception)
that emits chunks of ten joint targets, trained with an L1 loss on a few
thousand frames of expert demonstrations for four tasks and three colours.
The instruction decides which cube and which task; all three cubes are
always on the table.

It is **not** a vision-language-action foundation model, and it does **not**
fine-tune one. SmolVLA-base appears below as a zero-shot reference run
through the same protocol, inference only. A LoRA fine-tune of a
SmolVLM-sized network is gated on a measured compute check and is not
attempted unless the gate passes -- and even then it is future work, not a
result here.

Why build the small version at all: the interesting property of a VLA is
that one policy follows language across tasks and objects and generalises
to phrasings and combinations it was not trained on. That property can be
tested at 0.8M parameters on a laptop CPU with a real held-out protocol. What
cannot be tested here is scale, and this repository does not pretend to.



Sentences and (task, colour) combinations come from the bench's
`instructions` module, so "unseen" means the same thing here, in the
imitation project, and in the recorder that never writes the held-out side.

| split | templates | (task, colour) pairs | what success on it shows |
|---|---|---|---|
| `seen` | training | training (9 of 12) | the policy executes what it was shown |
| `paraphrase` | **held out** | training | the instruction is read through the encoder, not matched as a string |
| `combo` | training | **held out** (3 of 12) | colour and task compose; every task and every colour was seen, never together |

Held-out pairs: `lift:blue`, `push:red`, `pick_place:green`. Five training
and three held-out templates per task, e.g. training "pick up the {c} cube",
held-out "hoist the {c} block".

### Results, 20 episodes x 5 seeds per (task, colour) cell, nominal physics

`python eval_language.py --ckpt runs/policy_minilm_s0.pt --episodes 20 --seeds 5 --first-seed 0 --jobs 8`

The protocol was written as 100 episodes per seed. At about 1.7 hours per
policy for 20 on this CPU, 100 would have been over eight hours per policy
and 25 for the ablation, so every policy here ran 20 x 5; the spread over
seeds below is what that costs.

| split | success | +- over seeds | reach | push | lift | pick_place |
|---|---|---|---|---|---|---|
| seen | 0.102 | 0.081 | 0.22 | 0.04 | 0.08 | 0.01 |
| paraphrase | 0.098 | 0.060 | 0.23 | 0.03 | 0.03 | 0.03 |
| combo | 0.036 | 0.051 | — | 0.04 | 0.04 | 0.03 |

Seeds whose scenes were in the training data are left out ([which ones](#evaluation-scenes-that-were-in-the-training-data)). `seen` and `combo` are different mixes of tasks: no `combo` pair is a `reach`. Without `reach`, `seen` is 0.044 for this policy (19 of 440 episodes) against 0.036 on `combo` (8 of 220), 0.015 against 0.029 for the hashed encoder and 0.026 against 0.029 without FiLM. So these runs do not show that new pairs are harder than trained ones (added 2027-01-01).

**What this says: the policy barely works.** Reach succeeds about a
fifth of the time; push, lift and pick-place sit between 1 and 8%, which
is close to the floor (`eval_floor.py`, a policy that holds its start pose, same
protocol: 0 of 1,200 episodes; `runs/eval_floor_hold.json`), so every success counted
here is the policy's. This is the measured result, not a placeholder. The
training record says why: the final-epoch L1 on held-out demonstration
episodes is 0.128 against 0.057 on the training ones (`runs/policy_minilm_s0.json`),
from 162 training episodes, about 20 per (task, colour) pair. The policy
fits the demonstrations it saw and does not generalise from them, before
language even enters. The next experiment is more demonstrations per pair,
not a different encoder.

Does it read the colour at all? `probe_language.py` re-scores demonstration frames with the
policy's own masked L1 after swapping the colour word for another cube's, the sentence for
another task on the same colour, or the camera image (no simulator, one thread, about 20 s per policy). With the
recorded sentences it reproduces each training log's final val L1.

| policy | val L1, recorded | wrong colour | wrong task | other image | train L1, recorded | wrong colour | wrong task | other image |
|---|---|---|---|---|---|---|---|---|
| MiniLM, FiLM | 0.1275 | 0.1286 | 0.1419 | 0.1319 | 0.0572 | 0.0681 | 0.1112 | 0.1292 |
| hashed bag-of-words | 0.1279 | 0.1305 | 0.1479 | 0.1321 | 0.0581 | 0.0675 | 0.1290 | 0.1264 |
| MiniLM, no FiLM | 0.1306 | 0.1325 | 0.1542 | 0.1354 | 0.0557 | 0.0645 | 0.1164 | 0.1284 |

On the 18 held-out episodes the wrong colour costs 0.8-2.1 % and the wrong task 11-18 %; on the
162 training episodes the wrong colour costs 16-19 %. The policies use the colour word only on
episodes they memorised. (This page took the low `combo` rate as the same effect; without `reach`, `seen` is as low.) The image
(the camera frame of another episode, other cube positions) tells the same story: it costs
3-4 % on held-out episodes and 118-130 % on training ones. Off the training episodes, the
policies run mostly on joint state and the task word. With 18 held-out episodes the 95 %
bootstrap interval over episodes (`ci95_change_*` in the JSON) includes zero for the wrong
colour and the other image in all three policies, and excludes it for the wrong task. Offline
L1 is not success rate: the closed-loop wrong-instruction run (`eval_language.py --swap-colour`) is
written and tested but not yet run.

Reference line: the scripted expert that produced the data succeeds at
1.00 ± 0.00 on `reach`, 0.76 ± 0.07 on `push`, 0.93 ± 0.02 on `lift` and 0.93 ± 0.01 on
`pick_place`, measured in so-arm100-sim with the red cube and no distractors, 100 episodes x 5
seeds (`runs/bench_expert_success.json`, copied from that repository; until 2026-12-31 this
paragraph gave development readings, `push` 0.8-0.9). It is a reference, not an
upper bound: on `lift`, same conditions, the PPO policy in so-arm100-rl scores higher (0.998,
`runs/gap_nominal.json` there).



Two encoders produce the same 384-d embedding shape:

- **MiniLM** (`all-MiniLM-L6-v2`, 22M parameters, frozen). A sentence model
  that puts "hoist the blue block" near "lift the blue cube".
- **Hashed bag of words + bigrams.** No parameters, no semantics. "hoist"
  and "lift" land in unrelated buckets.

If the hashed policy scores as well as MiniLM on `paraphrase`, the split was
not testing language understanding. If MiniLM wins there and ties on
`seen`, the difference is the encoder's contribution and nothing else,
because the policy, data and seeds are identical.

| encoder | seen | paraphrase | combo |
|---|---|---|---|
| MiniLM | 0.102 ± 0.081 | 0.098 ± 0.060 | 0.036 ± 0.051 |
| hashed | 0.083 ± 0.040 | 0.065 ± 0.046 | 0.029 ± 0.018 |
| MiniLM, no FiLM | 0.127 ± 0.059 | 0.099 ± 0.035 | 0.029 ± 0.026 |

Success rate, mean ± standard deviation over the 3 or 4 clean evaluation seeds, one
training seed per encoder (the protocol said three; one training run is
about four minutes, but each evaluation is 1.7 hours with `--jobs 8`, and three would have
tripled that). `--no-film` removes the language modulation of the vision
features, leaving language as a token only.

#### Evaluation scenes that were in the training data

**Correction, 2026-12-23.** The demonstrations of pair number k were recorded on scene seeds
`k * 10_000` and up; evaluation seed s uses `s * 10_007` and up. The two ranges meet, so some
evaluation episodes start from the exact scene of a demonstration. Until this date the page named
only seed 0 with `reach:red`. `scripts/scene_overlap.py` compares the first recorded state of all
180 demonstrations with every evaluation reset (`runs/scene_overlap.json`):

| evaluation seed | scenes also used by a demonstration | same pair, so the episode is the demonstration's own scene |
|---|---|---|
| 0 | 20 of 20 | `reach:red` |
| 1 | 13 of 20 | `reach:green` |
| 2 | 6 of 20 | `reach:blue` |
| 3 | 2 of 20 | `push:green` |
| 4 | 0 of 20 | none |

A scene has the same arm start and cube layout in every task with the same target colour, so
`lift:red` at seed 0 also starts from a layout the policy was trained on. The tables on this page leave
out every (pair, seed) block with such an episode: red pairs keep seeds 1-4, green pairs 0, 2 and 4, blue
pairs 0, 1, 3 and 4. With another target colour the same seed puts the cubes on the same spots with the colours
exchanged; those episodes stay in. Only seed 4 has no overlap of any kind, one seed of 20 episodes.

| encoder | seen, all 5 seeds | paraphrase, all 5 seeds | combo, all 5 seeds |
|---|---|---|---|
| MiniLM | 0.110 | 0.097 | 0.027 |
| hashed | 0.092 | 0.073 | 0.027 |
| MiniLM, no FiLM | 0.137 | 0.110 | 0.033 |

The effect is clear on `reach:red`: 0.60-0.65 on `seen` at seed 0, against a mean of 0.23-0.30 over
seeds 1-4. The averages move by 0.011 at most, less than the spread over seeds. Nothing was
rerun or retrained. `eval_language.py` now starts at evaluation seed 9, above every scene the recorder can use.

**The ablation does not separate the encoders.** The mean ± sd ranges
of the three rows overlap, and the ordering (no FiLM highest on `seen`) is noise at
this success level: with the base policy at 3-13%, there is no headroom for
the encoder to show a difference. The test is valid; the policy under it is
too weak for it to have power. It becomes informative once the base policy
is fixed by more data, and not before.

One measured fact about MiniLM on these templates, before any policy is
trained (cosine similarities, `test_text.py` records the behaviour rather
than asserting it away): "lift the green cube" is 0.59 from its paraphrase
"raise the green block into the air" and 0.38 from "hoist the green block",
but **0.63 from "push the red cube to the target"** and 0.82 from "lift the
blue cube". The encoder is driven by shared surface words; the colour word
moves the embedding very little. So the `paraphrase` split is hard for a
reason that sits in the encoder, and the `combo` split asks the policy to
read colour out of a small difference between two nearly parallel vectors.
Whether FiLM on the vision features is enough to do that is exactly what the
ablation measures.



### SmolVLA-base, zero-shot, same simulator

`python smolvla_reference.py --run --episodes 10`

`lerobot/smolvla_base` was pretrained on community SO-100/101 data: real arms,
real cameras, motor units. Here it receives a rendered 96x128 frame
letterboxed to its 512x512 input, six joint angles in radians zero-padded to
its state width, and the instruction. Nothing is adapted, and the expected
result is low. This is a **calibration line**, not a comparison of
capability: it says what a well-known model does under this protocol with
no adaptation, next to a small policy that was trained for it.

| task | success (10 episodes each) | chunk inference p50, CPU |
|---|---|---|
| reach / push / lift / pick_place | 0.00 / 0.00 / 0.00 / 0.00 | 3.16 s (p90 3.30 s, n = 130) |

0 of 40 episodes, as expected. The line is still useful for two things: it
shows the observation mapping runs end to end against the real checkpoint,
and it prices the model on this machine. One 50-step action chunk costs
3.16 s on 8 CPU threads, which is 63x the 50 ms control period at 20 Hz;
even with chunking the arm would wait 3 s every 2.5 s of motion. On CPU a
450M-parameter VLA is not a real-time controller, whatever its success
rate after fine-tuning.

Caveats that make this a reference and not a result: different embodiment
normalisation statistics, different camera placement, radians against motor
units, 20 Hz control against 30 fps data, and one rendered view copied
into all three of its camera slots. `--dry-run` validates the
observation mapping against a stub with the same feature keys and runs in
the tests without the download.

### The LoRA gate

`OMP_NUM_THREADS=8 nice -n 10 python lora_gate.py`

Before proposing a fine-tune, measure whether one step of it is affordable.
The gate builds a decoder with SmolVLM-256M's language-model shape (hidden
576, 30 layers, 9 heads, MLP 1536), attaches rank-8 LoRA to the query and
value projections (a from-scratch `LoRALinear`, unit tested: identity at
init, exact merge/unmerge), and times one forward-backward-optimizer step at
batch 1, sequence 256, on 8 threads. **Rule, fixed before measuring: GO
under 5 s/step, else NO-GO.** At 5 s/step, 2,000 steps is 2.8 hours, which is
the most a chunked, attended CPU run here can carry.

Measured 2026-09-22 (`runs/lora_gate.json`): stand-in of 176.7M parameters,
0.55M trainable (0.31%), **0.51 s per step on 8 threads, best of 2 -> GO**.
2,000 steps would be about 0.3 h. The gate measures compute feasibility of
the language-model half only: the real SmolVLA action expert adds a vision
tower and a flow-matching head that were not timed, and a GO here says a
fine-tune is affordable to *try*, not that it would help. A NO-GO would have
dropped the fine-tune from the project; it did not lower the bar.
The gate's shape is not the model the Kaggle notebook fine-tunes. SmolVLA-base
is built on SmolVLM2-500M (text model hidden 960, 15 heads with 5 key/value heads,
MLP 2560, 16 of its 32 layers kept) and its default recipe trains the action expert
only, with no LoRA (`vlm_model_name`, `num_vlm_layers: 16`, `train_expert_only: true`
in the `lerobot/smolvla_base` config.json). The gate was measured before SmolVLA was
chosen; it is kept as the CPU-feasibility record, not as a timing for that run.

### Fine-tune on a Kaggle T4 (trained once, smoke check only)

676 steps at batch 32 on one T4 (2026-12-12), training loss 0.583 at step 50 and
0.197 at step 650. Evaluated on a laptop CPU, 4 threads, one episode per pair:

| pairs | `reach` | `push` | `lift` | `pick_place` | file |
|---|---|---|---|---|---|
| training | 3/3 | 0/2 | 0/2 | 0/2 | `runs/smolvla_ft_smoke_seen.json` |
| held-out | n/a | 0/1 | 0/1 | 0/1 | `runs/smolvla_ft_smoke.json` |

One episode per pair is a smoke check, not a success rate. The contact tasks fail on
the training pairs too, so the held-out failures say nothing about language yet. Every
episode above is scene seed 0: one cube layout, and one that was in the training data.
The recorder uses the same scene seeds for all 9 pairs, so the 180 demonstrations cover
only about 20 to 26 cube layouts.

#### Why the contact tasks fail

Measured 2026-12-16 with `diag_contact.py` (laptop CPU; `runs/smolvla_diag_*.json`).

**The policy is too coarse, on its own training demonstrations as well.** Mean absolute
error of a predicted 50-step chunk against the expert, five body joints, 6 chunks per
cell from 2 episodes:

| task | training demos | new scenes | holding still, training demos |
|---|---|---|---|
| `reach:red` | 5.7° | 7.3° | 8.8° |
| `push:green` | 11.1° | 8.4° | 16.9° |
| `lift:red` | 8.7° | 12.5° | 12.4° |
| `pick_place:red` | 7.6° | 11.0° | 13.2° |

**45 % of the action expert ended where it started.** LeRobot 0.6.1 loads it in bfloat16 and AdamW
updates it in place. A step of about the learning rate (1e-4) is below half the bfloat16
spacing of a weight of 0.03125 or more (half spacing 1.2e-4), so it can round to nothing; at 0.02
(half spacing 6.1e-5) only smaller steps are lost. Weights that differ from
`smolvla_base` after the run (`runs/smolvla_diag_weights.json`), also with both sides
rounded to bfloat16 so that the rows compare at one resolution:

| weights | count | changed | changed, rounded to bfloat16 |
|---|---|---|---|
| action expert, bfloat16 | 96.6M | 54.5 % | 54.5 % |
| action expert, float32 (the layers LeRobot rebuilds) | 1.6M | 100.0 % | 95.0 % |
| input and output projections, float32 | 1.6M | 97.3 % | 93.1 % |

How much of the joint error this explains is not measured; the next run trains in float32
(`kaggle/train_f32.py`). Three steps of it on the laptop CPU (batch 2, 4 threads) changed
100 % of the expert at 13-14 s per step; plain `lerobot-train` took 99-109 s. The T4 speed is not
measured.

**The contact tasks need about 1° or less.** Expert actions replayed with one constant
random offset per 50-step chunk, 20 episodes per pair, success by offset sd:

| pair | 0° | 0.5° | 1° | 2° | 5° |
|---|---|---|---|---|---|
| `reach:red` | 1.00 | 0.90 | 0.80 | 0.70 | 0.30 |
| `push:green` | 1.00 | 0.55 | 0.30 | 0.25 | 0.00 |
| `lift:red` | 0.95 | 0.60 | 0.30 | 0.20 | 0.05 |
| `pick_place:red` | 0.95 | 0.75 | 0.50 | 0.40 | 0.15 |

**Training and evaluation ran on different MuJoCo versions.** The notebook did not pin
it. Re-recording `push:green` under 4.1.0 gives the 26 attempts and 1,488 frames of the
Kaggle log; 3.13.0, which the evaluation used, gives 30 and 1,263. Expert actions
recorded under 4.1.0 and replayed under 3.13.0 succeed on 1.00 of `reach` episodes, 0.85
of `push`, 0.60-0.65 of `lift` and 0.60 of `pick_place`. The notebook now pins 3.13.0.
This is not the main cause: in 4.1.0 the policy also failed `push`, `lift` and
`pick_place` (one episode each, replanning every 50 or every 10 steps, no grasp).

Ruled out: action units (replay through the SO-100 conversion keeps 0.95-1.00) and the
learning-rate warmup (LeRobot rescales it to the run length; the log peaks at 9.7e-5).
Not separated yet: the bfloat16 weights, too few steps (676, about 2 epochs) and too few
layouts. The next run changes all three, so it can show that the fix works, not which part did.

#### Run 2: float32 expert, own layouts, 11,625 steps

Trained 2026-12-16/17 on one T4 (`kaggle/train_f32.py`): action expert in float32, frozen VLM in
float16 (2.48 s per step, against 8.90 s in float32, from two 20-step timing runs), MuJoCo 3.13.0,
40 demonstrations per training pair recorded with `--distinct-scenes --seed 1` (360 episodes,
19,318 frames; no cube layout shared between pairs or with evaluation). 11,625 steps at batch 32,
about 19 epochs, in 9 h 00 m; training loss 0.747 at step 50 and 0.026 at the end. Evaluated on the
laptop CPU, 4 threads.

**The bfloat16 problem is gone** (`runs/smolvla_run2_diag_weights.json`, same columns as above):

| weights | count | changed | changed, rounded to bfloat16 |
|---|---|---|---|
| run 2: action expert, trained in float32 | 96.6M | 100.0 % | 99.2 % |
| run 2: action expert, float32 (the layers LeRobot rebuilds) | 1.6M | 100.0 % | 98.8 % |
| run 2: input and output projections, float32 | 1.6M | 97.3 % | 96.4 % |

**It fits its own demonstrations better and does not carry that to new cube layouts.** Same
measurement as the joint-error table above, 15 chunks per cell from 5 episodes
(`runs/smolvla_run2_diag_model.json`):

| task | run 1, training demos | run 2, training demos | run 2, new layouts |
|---|---|---|---|
| `reach:red` | 5.7° | 3.6° | 4.9° |
| `push:green` | 11.1° | 4.2° | 11.0° |
| `lift:red` | 8.7° | 3.7° | 10.5° |
| `pick_place:red` | 7.6° | 6.3° | 11.9° |

**Smoke check on cube layouts it never saw, one episode per pair** (`runs/smolvla_run2_smoke.json`):

| pairs | `reach` | `push` | `lift` | `pick_place` |
|---|---|---|---|---|
| training pairs, new layouts | 1/3 | 0/2 | 0/2 | 0/2 |
| held-out pairs | n/a | 0/1 | 0/1 | 0/1 |

Closed loop on one new layout per task, replanning every 50 or every 10 steps: no success and no
grasp; the gripper got within 1.8-6.0 cm of the cube.

What this says: run 1's 3 of 3 `reach` was on a layout from its training data; on new layouts run 2
reaches 1 of 3. The three changes together cut the error on its own demonstrations 1.2-2.6x, but
it is still 3.6-6.3°, above the ~1° the contact tasks tolerate, and on new layouts it is 1.4-2.8x
the training-layout error. With 40 layouts per pair the policy fits those layouts; it has not
learned to find the cube. Not separated: the 96x128 camera images (SmolVLA pads and resizes them to
512x512), 40 layouts per pair, and the 50-step open-loop chunk. A third run tests one of these, not
all three again.

#### Run 3: 192x256 images, 8,327 steps

Trained 2026-12-18 on one T4 (`kaggle/smolvla_run3.ipynb`), same recipe, data seed and 360 episodes
(19,318 frames) as run 2, with one planned change: the cameras record 192x256 instead of 96x128 (at
96x128 the cube is about 6x3 px in the front camera). The notebook sizes the step count from a timing
run: 3.46 s per step at batch 32, so its 8 h budget gave 8,327 steps (about 14 epochs), not run 2's
11,625. Run 3 therefore differs from run 2 in two things, image size and 28 % fewer steps. Training
loss 0.722 at step 50 and 0.036 at the end (run 2: 0.026 after 11,625 steps).

The expert trained fully again (`runs/smolvla_run3_diag_weights.json`):

| weights | count | changed | changed, rounded to bfloat16 |
|---|---|---|---|
| run 3: action expert, trained in float32 | 96.6M | 100.0 % | 99.0 % |
| run 3: action expert, float32 (the layers LeRobot rebuilds) | 1.6M | 100.0 % | 98.6 % |
| run 3: input and output projections, float32 | 1.6M | 97.3 % | 96.2 % |

Evaluated 2026-12-20 on the Core Ultra laptop CPU, 4 threads, MuJoCo 3.13.0.
Joint mean absolute error, 15 chunks per cell from 5 episodes
(`runs/smolvla_run3_diag_model.json`). First10 scores the first 10 actions; chunk scores all 50.

| task | training demos, first10 | training demos, chunk | new layouts, first10 | new layouts, chunk |
|---|---|---|---|---|
| `reach:red` | 3.82° | 3.82° | 4.21° | 4.32° |
| `push:green` | 3.08° | 4.15° | 6.99° | 11.24° |
| `lift:red` | 2.45° | 3.70° | 4.85° | 9.00° |
| `pick_place:red` | 3.78° | 6.38° | 6.42° | 11.43° |

Smoke check, one episode per pair, evaluation seed 0, new layouts
(`runs/smolvla_run3_smoke.json`). Counts only; too few episodes to estimate success rates.

| pairs | `reach` | `push` | `lift` | `pick_place` |
|---|---|---|---|---|
| training pairs, new layouts | 3/3 | 0/2 | 1/2 | 0/2 |
| held-out pairs | n/a | 0/1 | 0/1 | 0/1 |

Closed-loop diagnostic, one new layout per task, one episode per replanning interval
(same diagnostic JSON; separate from the smoke check):

| task / replan interval (steps) | success | grasped | closest gripper distance |
|---|---|---|---|
| `reach:red/replan50` | 1/1 | 0/1 | 3.8 cm |
| `reach:red/replan10` | 1/1 | 0/1 | 4.4 cm |
| `push:green/replan50` | 0/1 | 0/1 | 4.3 cm |
| `push:green/replan10` | 0/1 | 0/1 | 2.8 cm |
| `lift:red/replan50` | 0/1 | 0/1 | 2.2 cm |
| `lift:red/replan10` | 0/1 | 0/1 | 3.2 cm |
| `pick_place:red/replan50` | 0/1 | 0/1 | 5.9 cm |
| `pick_place:red/replan10` | 0/1 | 0/1 | 6.0 cm |

#### Run 4: 96x128 images, 8,327 steps (control for run 3)

Trained 2026-12-19 on one T4 (`kaggle/smolvla_run4_control.ipynb`): run 2's 96x128 images with run 3's
8,327 steps, everything else identical (same 360 episodes, 19,318 frames). Run 3 vs run 4 isolates
image size at equal steps; run 4 vs run 2 isolates the step count. Training loss 0.717 at step 50
and 0.035 at the end, against run 3's 0.722 and 0.036: at equal steps, the 4x larger images do not
materially change the training loss.

Evaluated 2026-12-20 on the Core Ultra laptop CPU, 4 threads, MuJoCo 3.13.0.
Joint mean absolute error, 15 chunks per cell from 5 episodes
(`runs/smolvla_run4_diag_model.json`). First10 scores the first 10 actions; chunk scores all 50.

| task | training demos, first10 | training demos, chunk | new layouts, first10 | new layouts, chunk |
|---|---|---|---|---|
| `reach:red` | 4.44° | 4.46° | 4.75° | 5.06° |
| `push:green` | 3.34° | 4.61° | 7.22° | 11.07° |
| `lift:red` | 2.71° | 4.30° | 5.54° | 10.28° |
| `pick_place:red` | 3.63° | 6.45° | 6.84° | 11.70° |

Smoke check, one episode per pair, evaluation seed 0, new layouts
(`runs/smolvla_run4_smoke.json`). Counts only; too few episodes to estimate success rates.

| pairs | `reach` | `push` | `lift` | `pick_place` |
|---|---|---|---|---|
| training pairs, new layouts | 2/3 | 0/2 | 0/2 | 0/2 |
| held-out pairs | n/a | 0/1 | 0/1 | 0/1 |

Closed-loop diagnostic, one new layout per task, one episode per replanning interval
(same diagnostic JSON; separate from the smoke check):

| task / replan interval (steps) | success | grasped | closest gripper distance |
|---|---|---|---|
| `reach:red/replan50` | 0/1 | 0/1 | 3.4 cm |
| `reach:red/replan10` | 0/1 | 0/1 | 3.8 cm |
| `push:green/replan50` | 0/1 | 0/1 | 3.2 cm |
| `push:green/replan10` | 0/1 | 0/1 | 2.5 cm |
| `lift:red/replan50` | 0/1 | 0/1 | 3.5 cm |
| `lift:red/replan10` | 0/1 | 0/1 | 3.4 cm |
| `pick_place:red/replan50` | 0/1 | 0/1 | 4.6 cm |
| `pick_place:red/replan10` | 0/1 | 0/1 | 5.7 cm |

At equal steps, run 3 has lower first10 error in 3 of 4 training cells and all 4 new-layout cells.
Full-chunk error is lower in all 4 training cells and 3 of 4 new-layout cells; push on new layouts
is slightly worse (11.24° versus 11.07°). Larger images help modestly in these sampled cells,
but contact error remains above the roughly 1° tolerance. Smoke counts are 4/12 versus 2/12,
with only one episode per pair. Neither closed-loop diagnostic grasps the cube in any of its
8 episodes. More smoke episodes are needed before claiming an outcome improvement.

**Runs 3 and 4 on new layouts, 30 episodes per pair** (`runs/smolvla_run3_eval.json`,
`runs/smolvla_run4_eval.json`). Run on Kaggle, one T4 per checkpoint, 2026-12-25
(`kaggle/smolvla_eval.ipynb`, `eval_smolvla_ft.py --device cuda --episodes 10 --seeds 3 --first-seed 9`):
10 episodes for each of evaluation seeds 9, 10 and 11 per pair. The script compares every evaluation
scene with the scenes in the fine-tune's recording log and stops if one matches: 0 of them match, so
every layout here is new to both checkpoints. One training run per checkpoint.

| checkpoint | pairs | `reach` | `push` | `lift` | `pick_place` | all |
|---|---|---|---|---|---|---|
| run 3 | training pairs | 26/90 | 1/60 | 6/60 | 0/60 | 33/270 |
| run 3 | training pairs, reworded instruction | 19/90 | 1/60 | 5/60 | 3/60 | 28/270 |
| run 3 | held-out pairs | n/a | 1/30 | 0/30 | 0/30 | 1/90 |
| run 4 | training pairs | 28/90 | 2/60 | 4/60 | 1/60 | 35/270 |
| run 4 | training pairs, reworded instruction | 14/90 | 2/60 | 5/60 | 2/60 | 23/270 |
| run 4 | held-out pairs | n/a | 1/30 | 2/30 | 0/30 | 3/90 |

Success rate on training pairs is 0.122 for run 3 and 0.130 for run 4, with reworded instructions 0.104 and 0.085, on held-out pairs 0.011 and 0.033.
Most successes are `reach` (26 of 33 and 28 of 35); push, lift and pick_place together are 7/180 and 7/180 on training pairs. Compare the held-out pairs (1/90 and 3/90) with these, because none of them is a `reach`.
The two image sizes are not separable: the differences between run 3 and run 4 are a few episodes
in each row. Both fine-tunes land in the range of the 0.8M-parameter policy trained from scratch
(0.102 / 0.098 / 0.036 at the top of this page, measured with 20 episodes per seed on other
evaluation seeds and with one camera instead of three, so the comparison is rough). The smoke counts of 4/12 and 2/12 above were
one-episode noise. The evaluation took 9.0 h (run 3) and 9.5 h (run 4) of episode time on one T4, 0.96 s and 1.00 s p50 per 50-step action chunk.
Not tested: more training seeds, more steps. More layouts per pair: run 5, next.

#### Run 5: 80 cube layouts per pair, 8,327 steps

Run 4's image size, step count and recipe, with 720 demonstrations on new cube layouts instead of 360. Question, evaluation and
decision rule were written before the recording ([`kaggle/RUN5_PLAN.md`](../kaggle/RUN5_PLAN.md)). Evaluated on Kaggle, 2026-12-29, with the
same evaluation seeds and episode counts as run 4 (`runs/smolvla_run5_eval.json`); no evaluation layout was in the training data.

| checkpoint | pairs | `reach` | `push` | `lift` | `pick_place` | all |
|---|---|---|---|---|---|---|
| run 5 | training pairs | 22/90 | 0/60 | 6/60 | 5/60 | 33/270 |
| run 5 | training pairs, reworded instruction | 14/90 | 2/60 | 2/60 | 2/60 | 20/270 |
| run 5 | held-out pairs | n/a | 0/30 | 0/30 | 1/30 | 1/90 |

No difference between run 5 and run 4 is shown on new layouts: 33/270 against 35/270 on the training pairs, difference -0.007, 95 % interval -0.059 to +0.044.
`reach` is 22/90 against 28/90; push, lift and pick_place together are 11/180 against 7/180.
Without a conclusion, as planned: reworded instructions 20/270 against 23/270, held-out pairs 1/90 against 3/90.
Interval: 27 differences, one per training pair and evaluation seed, 95 % percentile bootstrap (`kaggle/compare_runs.py`,
`runs/smolvla_run5_vs_run4.json`). One training run per checkpoint: the interval covers the evaluation episodes, not another training, so this says nothing about more layouts in general.
The evaluation took 9.3 h of episode time on one T4, 0.98 s p50 per 50-step action chunk.

Joint mean absolute error, 15 chunks per cell from 5 episodes (`runs/smolvla_run5_diag_model.json`, added 2026-12-31).
A description only: it was not part of the decision rule and does not change the result above.

| task | training demos, first10 | training demos, chunk | new layouts, first10 | new layouts, chunk |
|---|---|---|---|---|
| `reach:red` | 3.97° | 4.04° | 4.13° | 4.44° |
| `push:green` | 3.58° | 4.43° | 6.67° | 10.03° |
| `lift:red` | 3.03° | 4.93° | 6.01° | 9.51° |
| `pick_place:red` | 4.10° | 5.32° | 6.02° | 10.36° |

On the new layouts, the same scenes for both runs, run 5's full-chunk error is lower than run 4's in 4 of 4 cells, by 0.62° to 1.34°;
its first10 error is lower in 3 of 4. Five episodes per cell and one training run per checkpoint, so no interval is given.
The training demos are each run's own recordings, so those two columns do not compare the runs.

Closed-loop diagnostic, one new layout per task, one episode per replanning interval:

| task / replan interval (steps) | success | grasped | closest gripper distance |
|---|---|---|---|
| `reach:red/replan50` | 0/1 | 0/1 | 3.8 cm |
| `reach:red/replan10` | 0/1 | 0/1 | 6.6 cm |
| `push:green/replan50` | 0/1 | 0/1 | 7.6 cm |
| `push:green/replan10` | 0/1 | 0/1 | 8.6 cm |
| `lift:red/replan50` | 0/1 | 0/1 | 7.3 cm |
| `lift:red/replan10` | 0/1 | 0/1 | 8.0 cm |
| `pick_place:red/replan50` | 0/1 | 0/1 | 5.3 cm |
| `pick_place:red/replan10` | 0/1 | 0/1 | 4.9 cm |

Measured in a Kaggle CPU session (`kaggle/smolvla_diag.ipynb`); runs 1-4 were measured on the laptop CPU. Run 4 repeated there
(`runs/smolvla_run4_diag_model_kaggle.json`) gives the same holding-still errors, first10 and chunk errors within 0.03° of the
laptop's, and closest gripper distances within 0.7 cm: that is the size of the machine difference.

`kaggle/smolvla_finetune.ipynb` (generated by `kaggle/make_notebook.py`)
records 20 demonstrations per training pair in the smolvla_base layout
(`so_arm100_sim.record --smolvla`) and fine-tunes `lerobot/smolvla_base`
with `lerobot-train`, sizing the step count from a measured 20-step timing
run. Checked before the T4 run: the full path ran 2 steps on the laptop CPU (batch 2,
4 threads, 75-86 s/step, 100M of 450M parameters trainable), and
`eval_smolvla_ft.py`'s loader and runner ran one `reach:red:distractors` episode
on a 2-step checkpoint (2026-11-21: 100 steps, 2 chunk computes, 2.38 s p50 per
50-step chunk on CPU; success 0.00, expected after 2 steps).
`kaggle/preflight.py` reruns the notebook's record command (1 episode, 2 pairs),
parses its `lerobot-train` arguments with lerobot 0.6.1 and loads one batch, in
under a minute on one core; `kaggle/RUNBOOK.md` has the run steps and the result
check. Two caveats on the zero-shot line above: that run fed
radians and skipped LeRobot's normalizer, and the simulator's Pitch at home
(-90 deg) sits 4 standard deviations from the released SO-100 action stats.
A fine-tune replaces those stats with the dataset's own, so neither carries over.



`edge/export_ov.py` exports `lerobot/smolvla_base` through Intel's `physicalai`
0.3.0 library (`SmolVLA(...).to_openvino`, FP32; venv pins in
`edge/requirements-edge.txt`, separate from the main requirements). 62 s, a
1.57 GB weights file plus an OpenVINO tokenizer. `edge/parity_time.py` feeds the
same inputs (3 cameras at 512x512, 6-d state, 48 prompt tokens) to
PyTorch and to the compiled OpenVINO model. The state and the images are the
library's sample input, random numbers and not camera pictures, in every run of
this section: the output differences below say nothing about real frames. The
timings are on 4 threads. Measured
2026-11-21 on an Intel Core Ultra 5 225H in WSL2 (4 vCPUs visible), not a Jetson.
The parity row has a run file, `runs/edge_parity.json` (2026-12-28, 2 threads, inputs seeded;
the script exits 1 above 1e-4). The raw output of the other edge runs is not in the repo, so no
`runs/*.json` backs them and no test checks them; the commit that added each table
names its headline number (`git log -- edge/`).
`edge/combo_1cam.py` and `edge/fp32_interleaved.py` take an optional JSON path
as their third argument for the next run.

| | value |
|---|---|
| max \|PyTorch - OpenVINO\| over one 50 x 6 action chunk | 5.0e-6 (3 inputs; the chunks of inputs 2 and 3 differ from the first by up to 0.15). Until 2026-12-28 this row said 3.9e-6 and 0.18, from one run with unseeded inputs |
| PyTorch FP32, one chunk (10 denoising steps), p50 / p99, n = 30 | 3,154 / 3,503 ms |
| OpenVINO FP32, same, n = 30 | 3,096 / 3,255 ms |
| OpenVINO INT8 weights (`edge/int8_ov.py`, `nncf.compress_weights` defaults, nncf 3.4.0), n = 30 | 1,295 / 1,476 ms |
| max \|PyTorch - OpenVINO INT8\| over one chunk, 3 inputs | 0.073-0.160 (mean 0.023-0.048) |

Those two FP32 rows ran one after the other and look equal; interleaved call by call
in one process (`edge/fp32_interleaved.py`, n = 20 each, same input) OpenVINO FP32 is
3,008 / 3,221 ms p50 / p99 against PyTorch's 3,770 / 4,046 ms, 20 % faster (parity
2.4e-6). INT8 weight compression goes further: weights 1.57 → 0.40 GB, p50 2.4x faster. But
its error against PyTorch (up to 0.16) is the same size as the difference between
two different inputs' chunks (0.13-0.19 in that run, whose random inputs were others than those of the parity row), so INT8 is not shown to be safe: that
needs closed-loop success on a fine-tuned checkpoint (smolvla_base itself scores 0.00
on all four tasks here, so its success cannot show a drop).

Fewer denoising steps, accuracy side (`edge/steps_tradeoff.py`, PyTorch FP32, 4 threads,
n = 10 per row, error against the default 10-step chunk on the same 3 inputs, whose
10-step chunks differ from each other by up to 0.26):

| `num_steps` | max / mean error vs 10 steps | p50 / p99 per chunk |
|---|---|---|
| 10 | 0 / 0 | 2,967 / 3,039 ms |
| 5 | 0.073 / 0.030 | 3,036 / 3,233 ms |
| 2 | 0.407 / 0.121 | 2,827 / 2,990 ms |
| 1 | 0.715 / 0.200 | 3,096 / 3,414 ms |

The times in that table come from separate model loads and are too noisy to compare.
`edge/steps_interleaved.py` switches one loaded model between 10 and 1 steps on
alternating calls (n = 10 each): 10 steps 3,196 ms p50 (2,524-3,400), 1 step 2,573 ms
(2,006-2,915), so dropping to one step saves about 0.6 s (19 %) at an error of 0.5 to
0.7. Most of the chunk is the shared prefix, which the steps do not touch.

Per stage (`edge/profile_stages.py`, wall time inside every `nn.Linear` call summed by
owner, n = 5 chunks; the hooks themselves raise the chunk to 3,444 ms p50):

| stage | ms per chunk | share |
|---|---|---|
| vision encoder (3 cameras, 512x512) | 1,521 | 48 % |
| action expert (all 10 steps) | 416 | 13 % |
| VLM text layers | 218 | 7 % |
| connector + other | 21 | 1 % |
| outside Linear calls (attention, norms, resize) | 987 | 31 % |

The vision encoder is the lever: fewer cameras or a smaller input size, not fewer
steps. The interleaved 0.6 s saving is the same order as the expert's 416 ms here
(the remainder is likely attention outside Linear calls; not measured).

Camera count and image size (`edge/cameras_tradeoff.py`, one loaded model, variants
interleaved, n = 8 each; 'change' = max difference from the 3-camera 512 px chunk):

| input | p50 (min-max) per chunk | change |
|---|---|---|
| 3 cameras, 512 px | 3,020 ms (2,568-3,084) | 0 |
| 2 cameras, 512 px | 2,208 ms (1,883-2,511) | 0.47 |
| 1 camera, 512 px | 1,360 ms (1,187-1,405) | 0.63 |
| 3 cameras, 256 px | 1,107 ms (975-1,215) | 0.92 |

Time scales with pixels: about 0.83 s per 512 px camera, so one camera or 256 px
images both fit the 2.5 s chunk in FP32. The change column is not an error: the
pretrained model was trained at 512 px and sees different input, so either option
needs a fine-tune on that input before its success can be judged (the export's
preprocessor resizes to 512 px by default, so 256 px also means changing it).

Combined, 1 camera at 512 px (`edge/combo_1cam.py`: OpenVINO re-exported with a
1-camera input, since its shapes are fixed at export; the three backends interleaved
in one process, n = 20 each, same input):

| backend, 1 camera | p50 / p99 per chunk | max \|out - PyTorch\| |
|---|---|---|
| PyTorch FP32 | 1,848 / 2,039 ms | 0 |
| OpenVINO FP32 | 1,398 / 1,656 ms | 2.1e-6 |
| OpenVINO INT8 weights | 733 / 937 ms | 0.093 |

Interleaved, OpenVINO FP32 is 24 % faster than PyTorch here (20 % at 3 cameras). The same PyTorch 1-camera input took 1,360 ms p50 in the
camera run and 1,848 ms here: absolute times move between processes by about that
much, so compare within one table only. INT8 weights at 1 camera use 29 % (p50) to 37 % (p99) of the
2.5 s chunk, the only setup here with real margin, still with the accuracy
question open. Values are in the normalized action space, before the
postprocessor. One chunk covers 50 control steps = 2.5 s at the simulator's
20 Hz (`so_arm100_sim.env.CONTROL_HZ`), so a 3.1 s chunk is 1.24x too slow for
real time on this CPU: the arm would stall between chunks. INT8 weights at 1.3 s
would fit (0.52 of the chunk), if the accuracy holds.


`cpp/act_ort.cpp` runs one `LangRunner.act` step without the ensembler: uint8
image to [0,1] CHW, state normalised with the checkpoint's stats, the exported
ONNX graph, chunk denormalised. `cpp/bench.py` exports `runs/policy_hash_s0.pt`
(opset 17; the hashed-encoder policy, same network as the MiniLM one), takes 64
recorded frames with their instructions' embeddings, and times the same step in
PyTorch, Python ONNX Runtime and C++ ONNX Runtime 1.30.0, all on 1 thread,
alternating over 5 rounds of 1,000 steps (`runs/act_cpp.json`, Intel Core Ultra
5 225H in WSL2, not a Jetson).

| step, 1 thread | p50, range over 5 rounds |
|---|---|
| PyTorch 2.11 eager | 1.28-2.08 ms |
| Python + ONNX Runtime | 0.41-0.51 ms |
| C++ + ONNX Runtime | 0.35-0.44 ms |

max \|C++ - PyTorch\| over 64 chunks: 1.3e-06 rad (chunk values up to 2.7 rad).
The runtime is most of the gain, the language little of it: PyTorch eager to
ONNX Runtime is 2.9-4.6x per round, Python to C++ on the same runtime saves
0.04-0.08 ms. Both are far under the 50 ms control period. Outside the step: the
text encoder (one embedding per episode) and the ensembler. p99 moved between
0.66-2.75 ms in C++ across rounds with other jobs on the laptop, so no p99 claim.
CI builds the runner against ONNX Runtime 1.30.0 and requires the same parity on
a seeded random policy (`cpp/ci.sh`).

INT8 is not worth it here (`cpp/int8.py`, ONNX Runtime static QDQ, per-channel
weights, MinMax calibration on recorded frames disjoint from the 64 evaluated;
`runs/act_cpp_int8.json`):

| calibration frames, variant | max / mean \|INT8 - PyTorch\| | C++ p50 |
|---|---|---|
| 32, all INT8 | 0.479 / 0.012 rad | 0.43 ms |
| 32, output layer fp32 | 0.230 / 0.011 rad | 0.44 ms |
| 256, all INT8 | 0.227 / 0.016 rad | 0.43 ms |
| 256, output layer fp32 | 0.123 / 0.015 rad | 0.40 ms |

fp32 took 0.45 ms in the same run, so INT8 saves at most 0.05 ms on a 0.8M-parameter
model at batch 1 and moves single joint targets by up to 0.48 rad. The worst
errors are output clipping: the quantised output keeps only the range it saw
in calibration (32 frames: -2.60 to 2.65 normalised; the evaluated chunks reach
3.27). 256 frames widen the range and halve the max but raise the mean (coarser
step). The policy stays fp32.

ROS 2 (Humble): `ros2/so_arm100_vla_ros` wraps the same step (`cpp/act_step.hpp`) in a
node. In: `image` (rgb8, 128x96), `joint_states` (position and velocity, mapped by
joint name), TF `world` -> `ee` for the end-effector position. Out:
`joint_trajectory`, the 10-step chunk as a `JointTrajectory` (point i at (i + 1) x
50 ms), stamped with the image's time. The instruction is a 384-d embedding file
made once by the Python encoder. CI builds it in the `ros:humble` container and
feeds the `cpp-ort` job's graph and frames through real topics and TF (padded image
rows, joint order reversed): the published chunk must equal PyTorch's within 1e-4
rad, and an image without joint state, with joint state older than `max_state_age`
(0.5 s) or not finite (NaN velocity, what joint_state_broadcaster sends for a joint
without that interface), or in `bgr8`, must publish nothing. Not tested: a camera
driver, a trajectory controller, a real arm.

Closed loop (`cpp/closed_loop.py`): PyTorch and the exported graph each drive their
own copy of the same seeded episode, 8 episodes per task, through `LangRunner` with
only the network call swapped. `reach:red` (`runs/act_closed_loop.json`): same
outcome in 8 of 8, 4 successes each. `reach:blue`
(`runs/act_closed_loop_reach_blue.json`): 7 of 8, 4 successes against 3; one
episode succeeded with PyTorch and failed with the graph. The 1e-6 difference does
not stay small: in 15 of 16 episodes the executed actions differ by more than 1e-3
rad after 6-41 steps, by up to 1.69 rad. PyTorch against PyTorch on the same setup
(`--control`, `runs/act_closed_loop*_control.json`) differs by exactly 0 on both
tasks, so the simulator is deterministic and the growth is the feedback loop
amplifying the runtime's rounding. A deployed graph has to be judged on outcome
rates over many episodes, not on matching trajectories; 16 episodes cannot tell a
one-episode flip from a real drop.



```
so_arm100_vla/
  text.py        MiniLMEncoder (cached to disk) and HashEncoder, both 384-d
  splits.py      seen / paraphrase / combo, from the bench's instruction tables
  data.py        recording via the bench expert; flat cache; k-step action windows
  model.py       LangPolicy (CNN -> FiLM -> keypoints; 3 tokens; k queries), ChunkEnsembler
  policy.py      LangRunner: carries the sentence the bench env does not know about
  lora.py        LoRALinear, attach_lora
record_data.py   every training combination, distractors on, successes only
train.py         final-epoch reporting, checkpoint carries stats + encoder name
eval_language.py the three splits through the bench protocol, JSON + table
smolvla_reference.py, lora_gate.py
cpp/             act_step.hpp (policy step, C++ ONNX Runtime), act_ort.cpp, bench.py, int8.py
ros2/            so_arm100_vla_ros: the step as a ROS 2 node, JointTrajectory out
tests/           encoders, splits, windowing, shapes, ensembling, LoRA math,
                 SmolVLA mapping, and an end-to-end record -> train -> eval smoke
```

Model size at the default configuration: printed by `train.py`
(`LangPolicy N params`), 799,671 (0.8M) for the MiniLM and hash policies, 750,391 without FiLM.


## Reproducing

```
python3 -m venv .venv && . .venv/bin/activate          # Python >= 3.12
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .
./verify.sh                                            # tests, then the commands below
python record_data.py --root data/multitask --episodes 20
nice -n 10 python train.py --root data/multitask --encoder minilm --epochs 30
python eval_language.py --ckpt runs/policy_minilm_s0.pt
```

Recording renders every frame in software (about 20 ms at 96x128), so 20
episodes per combination is roughly 12 minutes (2 per combination: 71 s, 2026-11-23). Training is CPU-only,
under `nice`, chunked by epochs; the log warns when throughput drops more
than 20% from the first epochs, which on a laptop is either throttling or
another process, and the load average says which.

```
docker build -t so-arm100-vla . && docker run --rm so-arm100-vla   # offline tests
```

Image built on 2026-09-23 and its default command passed inside it (21 tests passed, 2 skipped, the one that downloads a text encoder deselected), image size 3.13 GB.
Tests added later read files the image did not copy: by 2026-12-29 its test command stopped with 8 collection errors and ran no test.
The Dockerfile now copies the whole repository. The image was not rebuilt; the same command on the files it copies, outside Docker and
without a graphics context, gives 148 passed, 4 skipped, 1 deselected (2026-12-29).


- Simulation only, fixed front camera, three cubes of three colours.
- Language is templated. Negation, relations and counting are outside the
  set (see `ISSUES.md`).
- The expert is scripted; the policy inherits its style and its failure
  modes.
- The SmolVLA line is zero-shot from a different embodiment and is not
  evidence about SmolVLA.
- Nothing here has run on a physical arm.


