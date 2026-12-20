# RoboPilot: full results

This page has every result behind the [README](../README.md), in the order the work was done. All counts are successes out of episodes, and the success check is LIBERO's own.

## 1. Reproducing LaST-R1

[robopilot/vla/last_r1.py](../robopilot/vla/last_r1.py) runs LaST-R1 on its own, without the authors' veRL/Ray/FSDP stack. It ports the validation-time path from the authors' rollout code: preprocessing, grouped latent reasoning, greedy decoding and action de-normalisation. The model class comes from the authors' transformers 4.57 fork.

| Run | Soup (task 0) | Milk (task 7) | Pudding (task 8) | Total |
|---|---:|---:|---:|---:|
| RL checkpoint, A100, bf16, 16 environments in parallel | 48 | 50 | 49 | 147/150 |
| RL checkpoint, V100, fp16 | 49 | 50 | 49 | 148/150 |

The V100 has no native bf16, so [last_r1.py](../robopilot/vla/last_r1.py) picks fp16 there automatically. On V100, one 8-step action chunk takes 0.64 s at batch 1.

The same 30 start states (3 tasks × states 0–9) were also run with PEAR (Qwen3.8-27B-PEAR-LIBERO_only), an LLM that plans each move in text. PEAR succeeded 10/30, with about 35 s of inference per turn. LaST-R1 succeeded 29/30.

## 2. Generalisation to shifted start states

LIBERO's 50 start states per task are also the states LaST-R1's RL stage trains on, and the target always sits at the centre of its region. [make_region_inits.py](../robopilot/envs/make_region_inits.py) samples new states. It moves the target by up to ±r cm per axis, requires it to stay upright and at least 7 cm from every other object, and lets the scene settle.

| Checkpoint | Standard states | r = 2.5 cm | r = 5 cm |
|---|---:|---:|---:|
| RL | 147 (98%) | 130 (87%) | 69 (46%) |
| SFT warm-up | 142 (95%) | 111 (74%) | 66 (44%) |

These runs used an A100, bf16 and batch 16. Failed episodes have larger shifts, with a median of 4.5–4.8 cm against 2.4–3.7 cm for successes in the formal monitor run. In failures, the first gripper close lands nearer the old training position for most milk (21/27) and pudding (22/24) episodes ([figure](figures/failure_mode.png)). Soup failures are mostly empty grasps beside the upright can (16/34 nearer the old spot).

## 3. Data splits

| Split | Tasks | Start states | Used for |
|---|---|---|---|
| Development | 1 cream cheese, 2 salad dressing, 3 BBQ sauce | `r5_dev`, 20 per task | detector thresholds, recovery design, grasp height |
| Validation | 4 ketchup, 5 tomato sauce, 6 butter, 9 orange juice | `r5_val`, 50 per task | choosing the locator (grounding study) |
| Test | 0 alphabet soup, 7 milk, 8 chocolate pudding | `r5`, 50 per task | the final comparison, one run per configuration |

## 4. Detector

[detector.py](../robopilot/monitoring/detector.py) reads the commanded gripper state and the finger gap only. It has three alarms:

- `repeat_empty`: two empty grasps in a row. A grasp counts as empty when the finger gap is below 1 cm 10 steps after a close command; held objects give at least 1.2 cm.
- `close_loop`: six close commands since the last successful grasp.
- `slip`: while holding, the gap falls below 1 cm and stays there for 8 steps.

In the monitor-only test run, the detector watches without intervening:

- It flagged 74 of the 85 episodes that LaST-R1 eventually failed.
- It fired in 2 of the 65 episodes that LaST-R1 eventually succeeded. With recovery, both still succeeded.

## 5. Grounding study: how to turn an image into a grasp point

Each scene is rendered from the fixed agent-view camera after the arm returns home ([ground_eval.py](../robopilot/perception/ground_eval.py)). Qwen is asked for the target's box, and the box is turned into a 3D point with the calibrated camera. The table scores the distance from that point to the true object centre.

| Step (development tasks 1–3) | Result |
|---|---|
| 256 or 512 px full frame, single box | small objects often missed or confused; median error about 20 cm |
| Reading the box as pixels | wrong for Qwen3-VL. Its boxes are in 0–1000 normalised coordinates (median error 22–30 cm when read as pixels) |
| 1024 px crop of the workspace, box centre projected to an assumed height | median 2.1–5.5 cm depending on the assumed height |
| Same crop, box bottom edge on the floor, height from the top edge | median 1.4 cm but only 69% within 2 cm: estimates pulled 1–3.5 cm toward the camera |
| Same crop, box model (object depth = width, bottom edge = front-bottom edge) | **median 1.5 cm, 90% within 2 cm**. Used from here on |

Validation (tasks 4, 5, 6, 9; 200 scenes). The success criterion is "within 4 cm of the target", which means the right object was found, because other objects are at least 7 cm away.

| Locator | Ketchup | Tomato sauce | Butter | Orange juice | Within 2 cm | Median | Time per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B single box | 50 | 6 | 42 (5 no answer) | 50 | 71% | 1.3 cm | 1.4 s (A100) |
| Qwen3.8-27B single box | 50 | 22 | 47 | 50 | 83% | 1.2 cm | 3.8 s (A100) |
| Qwen3-VL-8B detect → verify | 49 | 48 | 50 | 43 | 90% | 1.1 cm | 7.3 s (A100) |

The single-box 8B locator mostly returns the alphabet soup can when asked for the tomato sauce. The two cans look alike from the fixed camera.

Detect-then-verify works in two calls:

1. Qwen lists every object on the floor with a box.
2. Each box is cut from a 2048 px uncropped still, padded by 30% and resized to 336 px. Qwen sees all the close-ups and answers which one is the target.

## 6. Recovery on the development tasks

Tasks 1, 2, 3 × 20 states, strictly paired, V100 fp16. *Hover* moves the gripper above the estimated point and hands control back to the VLA. *Pick* also grasps and lifts.

| Configuration | Success /60 | Rescued | Broken |
|---|---:|---:|---:|
| LaST-R1 alone | 40 | – | – |
| Return home | 36 | 1 | 5 |
| True position, hover | 43 | 6 | 3 |
| True position, pick | 43 | 8 | 5 |
| Qwen3-VL-8B single box, hover | 39 | 3 | 4 |
| Qwen3-VL-8B single box, pick | 42 | 8 | 6 |

- Pick rescued more episodes than hover: 8 against 6 with the true position, and 8 against 3 with Qwen. When the scripted pick lifted the object, LaST-R1 placed it in the basket 9 times out of 10.
- The main limit on these tasks is tall bottles that LaST-R1 had already knocked over before the alarm. None of the 15 toppled targets was lifted.
- Recovery also broke some episodes, because the alarm fired during an attempt that would have succeeded anyway.

## 7. Final test

Tasks 0, 7, 8 × 50 states (`r5`), V100 32 GB, fp16, batch 1, 320 steps, at most 2 recoveries. All seven configurations are strictly paired: 0 differing actions before the first alarm. [results/formal_r5](../results/formal_r5) holds the per-episode records.

| Configuration | Soup | Milk | Pudding | Total | Rescued | Broken | Episodes with a recovery | Recoveries | Median Qwen time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LaST-R1 alone | 16 | 23 | 26 | 65 | – | – | 0 | 0 | – |
| Return home (fixed rule) | 16 | 31 | 28 | 75 | 10 | 0 | 76 | 121 | – |
| Qwen3-VL-8B chooses primitive | 16 | 31 | 28 | 75 | 10 | 0 | 76 | 129 | 2.7 s |
| Qwen3.8-27B chooses primitive | 16 | 30 | 28 | 74 | 9 | 0 | 76 | 136 | 8.0 s |
| Qwen3-VL-8B single box → pick | 17 | 38 | 33 | 88 | 23 | 0 | 76 | 143 | 2.4 s |
| **Qwen3-VL-8B detect → verify → pick** | **22** | **39** | **34** | **95** | **30** | **0** | 76 | 144 | 9.0 s |
| True position → pick | 30 | 45 | 35 | 110 | 45 | 0 | 76 | 142 | – |

The "Recoveries" column counts primitives, so return home and pick each count once.

When Qwen chose the primitive, 8B picked return home 79 times and shift-and-reapproach 50 times. 27B picked shift-and-reapproach 128 times and return home 8 times. Neither did better than always returning home.

Localisation in the test runs:

| Locator | Calls | No box | Within 2 cm | Within 3 cm | More than 10 cm off |
|---|---:|---:|---:|---:|---:|
| Single box | 71 | 27 | 26 | 30 | 12 |
| Detect → verify | 63 | 0 | 40 | 43 | 17 |

Why the true-position upper bound still misses 40 episodes:

- 11 never raised an alarm.
- 22 ran out of the 320-step budget with the object still lifted in the gripper. Their picks finished later (median step 238 for soup and 264 for pudding) than in the successful ones (208 and 226).
- 7 failed for other reasons.

For detect-then-verify, 16 of the 28 remaining soup failures are picks that did not lift the target. In these, the locator either chose the wrong can or the grasp missed.

## 8. Instruction mapping (side experiment)

Qwen3.8-27B maps a free-form or Chinese instruction to one of the 10 LIBERO-Object task strings, or rejects it.

- It mapped 33 of 34 paraphrases correctly.
- It rejected all 8 instructions that match no task.
- The median time was 0.23 s on an A100 ([results/instruction_map_summary.json](../results/instruction_map_summary.json)).

## 9. Process notes

- Development, validation and test tasks are disjoint. Design choices were made on development and validation tasks, and each test configuration was run once.
- The detect-then-verify locator was built after the single-box test run showed the soup/tomato-sauce confusion. Its prompts and parameters were chosen on validation tasks only.
- The true-position run was first done by mistake on a 16 GB V100 node type. That node type gives slightly different fp16 numerics, which caused 77 pre-alarm action differences. The run was discarded and redone on the 32 GB node type used by all other configurations.
- Recovery and alarm events, Qwen's raw answers, the boxes and the localisation errors are all stored per episode in `episodes.jsonl`.
