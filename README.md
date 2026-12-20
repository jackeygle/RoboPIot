# RoboPilot: failure detection and vision-guided re-grasping for a VLA policy

A vision-language-action (VLA) model that succeeds 98% of the time on its training start states drops to 43% when the target object is moved a few centimetres. It keeps closing its gripper where the object used to be. RoboPilot watches the gripper signals and raises an alarm on repeated empty grasps. It then asks a vision-language model where the object really is, re-grasps it with a scripted pick, and hands control back to the VLA.

On 150 held-out start states, this raises the VLA's success from **65/150 to 95/150**. It rescues 30 failed episodes and breaks none that would have succeeded on their own.

![RoboPilot preview: the same start state with and without recovery](media/preview_soup.gif)

**[Full demo video (84 s, MP4)](media/demo.mp4)**: three held-out start states (soup, milk, pudding), each played twice in simulation time. The top row is the VLA alone and the bottom row is the VLA with RoboPilot.

| Component | What is used |
|---|---|
| Robot policy (VLA) | [LaST-R1](https://github.com/CHEN-H01/LaST-R1) RL checkpoint for LIBERO-Object (Qwen3-VL-4B backbone), reimplemented for standalone inference |
| Simulator | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)-Object on MuJoCo 3.2.3 / robosuite 1.4.0, Franka Panda, 20 Hz |
| Locator | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), zero-shot, no fine-tuning |
| Hardware | One NVIDIA V100 32 GB per run, fp16 (Aalto Triton cluster) |

## 1. The problem

LaST-R1 reports near-perfect success on LIBERO-Object, and I reproduced it locally. On the three test tasks (alphabet soup, milk, chocolate pudding), it succeeded 147/150 in bf16 on an A100 and 148/150 in fp16 on a V100.

These numbers come from the 50 start states that ship with LIBERO. The RL stage of LaST-R1 trains on those same states, and in all of them the target sits at the centre of its placement region. To test generalisation, I generated new start states (with [make_region_inits.py](robopilot/envs/make_region_inits.py)). Each one moves the target by up to ±2.5 cm or ±5 cm per axis, keeps it upright and keeps it at least 7 cm from every other object.

| LaST-R1 checkpoint | Standard 150 states | Target moved up to ±2.5 cm | Target moved up to ±5 cm |
|---|---:|---:|---:|
| RL (used below) | 147 (98%) | 130 (87%) | 69 (46%) |
| SFT warm-up | 142 (95%) | 111 (74%) | 66 (44%) |

These runs used an A100, bf16 and batch 16. The formal test below reruns the ±5 cm RL setting on a V100 with fp16 and batch 1, where LaST-R1 alone scores 65/150.

The failures look alike: the gripper goes down next to the object, closes on nothing, lifts, and tries again until the 320-step budget runs out. For milk and pudding, the first close lands nearer the object's old training position than its actual position in 21 of 27 and 22 of 24 failed episodes. Soup failures are mostly empty grasps beside the upright can.

![Where the gripper first closes in failed episodes](docs/figures/failure_mode.png)

## 2. What RoboPilot does

![Pipeline](docs/figures/pipeline.png)

1. **Detect.** A rule-based [detector](robopilot/monitoring/detector.py) reads only the commanded gripper state and the finger width. No images are used. It raises an alarm on two empty grasps in a row, six closes without a grasp, or a confirmed slip. On the test set it flagged 74 of the 85 episodes that LaST-R1 eventually failed. It fired in 2 of the 65 episodes that LaST-R1 eventually succeeded.
2. **Return home.** The arm opens, lifts and goes back to its start pose, which clears the camera's view. The rest of the VLA's 8-step action chunk is discarded.
3. **Snapshot.** The fixed agent-view camera renders a 1024 px image cropped to the workspace, plus a 2048 px uncropped still for close-ups.
4. **Locate with Qwen3-VL-8B (detect, then verify).** In the first call, Qwen lists every object on the floor with a bounding box. Each box is then cut out of the 2048 px still as a close-up. In the second call, Qwen sees all the close-ups and answers which one is the target, for example "the alphabet soup". Qwen3-VL returns boxes in 0–1000 normalised coordinates.
5. **Box to 3D point.** The calibrated MuJoCo camera model turns the box into a grasp point ([camera.py](robopilot/perception/camera.py)). It assumes the object stands on the floor (z = 0) and is as deep as it is wide. The bottom edge of the box is the front-bottom edge of the object, and the top edge gives its height.
6. **Scripted pick.** The arm hovers above the point and descends to (estimated height − 2.5 cm). It closes for 15 steps and lifts 10 cm ([primitives.py](robopilot/controllers/primitives.py)).
7. **Hand back.** LaST-R1 gets a fresh observation and continues from there, normally carrying the object to the basket.

Each episode allows at most two recoveries, and every recovery step counts against the same 320-step budget. The simulation is paused while Qwen runs, and the measured latency is reported separately.

![Qwen detect-then-verify on a held-out milk state](docs/figures/reaim_example.png)

## 3. Results

### Main test: 150 held-out start states

The test set is LIBERO-Object tasks 0, 7 and 8 (soup, milk, pudding) × 50 start states, with the target moved up to ±5 cm per axis ([configs/region_inits/r5](configs/region_inits/r5)). No other perturbation is added.

| Configuration | Soup | Milk | Pudding | **Total** | Rescued | Broken | Locator time |
|---|---:|---:|---:|---:|---:|---:|---:|
| LaST-R1 alone (detector logs only) | 16 | 23 | 26 | **65** | – | – | – |
| + return home on alarm | 16 | 31 | 28 | **75** | 10 | 0 | – |
| + Qwen3-VL-8B chooses a recovery primitive | 16 | 31 | 28 | **75** | 10 | 0 | 2.7 s |
| + Qwen3.8-27B chooses a recovery primitive | 16 | 30 | 28 | **74** | 9 | 0 | 8.0 s |
| + Qwen3-VL-8B single box → re-grasp | 17 | 38 | 33 | **88** | 23 | 0 | 2.4 s |
| **+ Qwen3-VL-8B detect → verify → re-grasp (RoboPilot)** | **22** | **39** | **34** | **95** | **30** | **0** | **9.0 s** |
| True object position → re-grasp (upper bound) | 30 | 45 | 35 | **110** | 45 | 0 | – |

- *Rescued* means LaST-R1 alone failed and the configuration succeeded. *Broken* means the reverse. Locator time is the median Qwen time per call on a V100.
- **The comparison is strictly paired.** Every configuration runs the same 150 start states one at a time (batch 1) on the same GPU type. Before the first alarm, each one executes exactly the same actions as LaST-R1 alone. [compare_strategies.py](robopilot/analysis/compare_strategies.py) `--strict-pairs` checks this, and every configuration had 0 differing pre-alarm actions.
- **Letting an LLM choose the recovery primitive added nothing here.** Given the alarm and the two camera images the VLA sees, Qwen chose between return home, open and lift, shift 3 cm and re-approach, continue, and stop. It matched a fixed "return home" rule (75 vs 75) and was slower. What helped was telling the robot *where the object is*.
- **Detect-then-verify fixes a look-alike confusion.** Asked for a single box, Qwen3-VL-8B often returned no box (27 of 71 calls) or boxed the wrong can. With detect-then-verify, all 63 calls returned a box. 40 were within 2 cm of the true object centre, and 17 were more than 10 cm off (the wrong object).
- **What separates RoboPilot from the upper bound.** Even with the true position, 40 episodes still fail:
  - 11 never raised an alarm.
  - 22 ran out of the 320-step budget while still holding the lifted object, because the alarm came too late to finish.
  - 7 failed for other reasons.

### Choosing the locator on separate tasks

The locator was chosen on tasks that the test never uses. Development used tasks 1, 2 and 3, and validation used tasks 4, 5, 6 and 9, with 50 rendered scenes per task. The table shows how often the estimated grasp point lands within 2 cm of the true centre ([results/grounding](results/grounding)).

| Locator (validation, 200 scenes) | Within 2 cm | Median error | Ketchup | Tomato sauce | Butter | Orange juice |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B, single box | 71% | 1.3 cm | 50 | 6 | 42 | 50 |
| Qwen3.8-27B, single box | 83% | 1.2 cm | 50 | 22 | 47 | 50 |
| **Qwen3-VL-8B, detect → verify** | **90%** | **1.1 cm** | 49 | **48** | 50 | 43 |

The per-object columns count scenes, out of 50, where the estimate lands within 4 cm of the target, meaning the right object was found. Other objects are always at least 7 cm away. The single-box 8B model gave no answer for 5 butter scenes. The tomato sauce can and the alphabet soup can look alike from the fixed camera. With a single box, 8B picks the right one only 6 times out of 50, and detect-then-verify raises that to 48.

### How the numbers were kept honest

- Settings were tuned only on development and validation tasks: image size, crop, coordinate convention, geometry model, prompts and grasp height. The test tasks never informed those choices.
- One caveat: I built the detect-then-verify locator *after* the single-box run on the test set showed the soup confusion. Its prompts and settings were chosen on validation tasks 4, 5, 6 and 9, but the test set did motivate building it.
- Each configuration was run once on the test set.
- On the development tasks (cream cheese, salad dressing, BBQ sauce), every recovery variant, from return home to the true-position re-grasp, broke 3–6 of 60 episodes that would otherwise have succeeded. This happened when an alarm fired during a slow attempt that would have succeeded anyway. No breakage occurred on the test tasks, but the risk is real ([docs/results.md](docs/results.md)).

## 4. Limitations

- **Latency.** Detect-then-verify takes about 9 s per call on a V100, while one VLA action chunk takes 0.64 s. The simulation is paused during the call, so a real robot would have to stop and wait.
- **Simulation only.** All results come from one simulated benchmark suite (LIBERO-Object), three test tasks and one kind of shift: the target's start position.
- **Geometry assumptions.** The grasp is a top-down scripted pick that assumes an upright object on a flat floor. Objects that have fallen over are not handled.
- **Late or missing alarms.** These cap the gain: 11 of 85 failures never alarm, and late alarms leave too few steps to finish the task.
- **Wrong-object picks remain.** About one in four detect-then-verify locations on the test set picked the wrong object.

## 5. Reproduce

The runs used Aalto's Triton cluster with Slurm. The paths in [env.sh](env.sh) and [sbatch/qwen_model.sh](sbatch/qwen_model.sh) point to Triton's shared Hugging Face cache, so set `HUB` / `QWEN_MODEL` for another machine. The setup below is the one I used. I have not tested it from a fresh clone on another machine.

```bash
# third-party code at the pinned commits
git clone https://github.com/Lifelong-Robot-Learning/LIBERO vendor/LIBERO
git -C vendor/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git clone https://github.com/CHEN-H01/LaST-R1 vendor_dl/LaST-R1        # includes the authors' transformers 4.57 fork
git -C vendor_dl/LaST-R1 checkout ba4e939632427e066f734bf9f7abfa11cc4911f6

# Python env: torch with Volta support (Triton: module load scicomp-llm-env/2026.1) + simulator packages
python -m venv --system-site-packages .lastr1_v100
.lastr1_v100/bin/pip install -r requirements-sim.txt
# LIBERO also needs $LIBERO_CONFIG_PATH/config.yaml pointing at vendor/LIBERO/libero/libero (see LIBERO's README)

# checkpoints
huggingface-cli download chenhao01/LaST-R1 --include "LaST-R1-RL/last-r1-rl-libero_object/*" --local-dir models/last_r1
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct            # then export QWEN_MODEL=<snapshot dir>
```

Run each test configuration as one Slurm job on a V100 32 GB, with fp16, batch 1 and 320 steps:

```bash
I=configs/region_inits/r5
sbatch sbatch/last_r1_arm.sbatch results/last_r1/formal_r5/monitor        0,7,8 0-49 $I none --strategy monitor
sbatch sbatch/last_r1_arm.sbatch results/last_r1/formal_r5/fixed          0,7,8 0-49 $I none --strategy fixed --fixed-sequence return_home,return_home
sbatch sbatch/last_r1_arm.sbatch results/last_r1/formal_r5/qwen8b_pick    0,7,8 0-49 $I 8b   --strategy reaim --reaim-source qwen --reaim-mode pick
sbatch sbatch/last_r1_arm.sbatch results/last_r1/formal_r5/qwen8b_dvpick  0,7,8 0-49 $I 8b   --strategy reaim --reaim-source qwen --reaim-mode pick --reaim-locator dv
sbatch sbatch/last_r1_arm.sbatch results/last_r1/formal_r5/oracle_pick    0,7,8 0-49 $I none --strategy reaim --reaim-source oracle --reaim-mode pick
sbatch sbatch/last_r1_formal_r5.sbatch qwen8b                       # Qwen chooses a primitive
sbatch --gres=gpu:3 sbatch/last_r1_formal_r5.sbatch qwen27b

# paired table, demo video, README figures
python -m robopilot.analysis.compare_strategies results/last_r1/formal_r5/{monitor,fixed,qwen8b_dvpick,oracle_pick} --strict-pairs
python -m robopilot.analysis.demo_video results/last_r1/formal_r5 t0_s24 t7_s18 t8_s35 --out media/demo.mp4
python -m robopilot.analysis.readme_figures --out docs/figures
```

Each test configuration takes about 1–1.5 hours on one V100. The other scripts in [sbatch/](sbatch) cover the reproduction runs (`last_r1_eval`, `last_r1_v100`), the generalisation runs (`last_r1_generalize`), the grounding study (`ground_eval`, `ground_dv`) and the development-task recovery runs.

The unit tests need only the simulator packages, not the models:

```bash
python -m unittest discover -s tests
```

[results/](results) keeps the per-episode summaries (`episodes.jsonl`, with every alarm, recovery, Qwen answer and localisation error), configs and grounding scores. Raw rollouts (videos and per-step logs, 1.6 GB) are not included.

## Repository layout

```
robopilot/
  vla/last_r1.py              standalone LaST-R1 inference (ported from the authors' validation path)
  envs/libero_worker.py       LIBERO worker process: stepping, detector, primitives, snapshots
  envs/make_region_inits.py   shifted start states
  monitoring/detector.py      proprioceptive failure detector
  controllers/primitives.py   return_home, lift, shift_approach, hover_at, pick_at
  perception/camera.py        MuJoCo camera model, projection, box -> 3D point
  perception/ground_eval.py   grounding study + detect-then-verify locator
  recovery/                   Qwen server/client, primitive-choice policy, re-aim recovery
  planning/instruction_map.py free-form / Chinese instruction -> LIBERO task (Qwen)
  analysis/                   paired comparison, replay check, demo video, figures
  eval_vla.py                 evaluation entry point
configs/region_inits/         shifted start states (r2.5, r5 test; r5_dev, r5_val)
sbatch/                       Slurm jobs used for every number above
results/                      per-episode summaries for every configuration
docs/results.md               full results, development history, failure analysis
```

## Credits

- [LaST-R1](https://github.com/CHEN-H01/LaST-R1) (arXiv 2604.28192): model, checkpoints and the transformers fork. [robopilot/vla/last_r1.py](robopilot/vla/last_r1.py) ports their validation-time preprocessing and decoding (MIT licence).
- LIBERO, robosuite and MuJoCo: simulation.
- Qwen3-VL: grounding.
