# RAAG: Training-Free Retrieval-Augmented Action Generation Guided by Gripper–Object Geometry from Successful Experience

[![Project page](https://img.shields.io/badge/Project-Page-4aa8ff.svg)](https://jiaqili404.github.io/RAAG/)
[![arXiv:2611.41672](https://img.shields.io/badge/arXiv-2611.41672-b31b1b.svg)](https://arxiv.org/abs/2611.41672)
[![Hugging Face: RAAG resources](https://img.shields.io/badge/Hugging%20Face-RAAG%20resources-FFD21E)](https://huggingface.co/skylake404/RAAG)
[![Hugging Face: FailureBench dataset](https://img.shields.io/badge/Hugging%20Face-FailureBench-FFD21E)](https://huggingface.co/datasets/skylake404/FailureBench)
[![python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**RAAG helps frozen vision-language-action (VLA) policies succeed on unseen objects and scenes without any training.
It recalls from past successes where the gripper should be relative to the object, and steers the policy's actions
there.**

- **Reuse the gripper–object relation, not the scene.** RAAG matches the current moment to a success by where the gripper is relative to the object then takes the relation that success reached next, such as its grasp. Applied to the object at hand, it becomes the policy's target: the
  foresight a world model would have to predict, recalled here from an actual success. One success thus serves another
  object, appearance or position.
- **Training-free, across action heads.** The policy stays frozen and is called about as often as without RAAG; RAAG nudges the policy's own actions toward the target, whether they are tokens, flow-matching samples or regression outputs.
- **RAAG helped most when the policy struggled.** Under unseen conditions in ManiSkill3, OpenVLA-OFT reached
  68.6% with RAAG compared with the 24.0% baseline in our paper. The stronger OpenVLA-OFT-PPO reached 82.3%
  against a 75.9% baseline. On a real SO-ARM101 arm, success with an unseen plate rose from 10.0% to 56.7%.

<p align="center">
  <img src="docs/assets/examples/grasp_transfer.gif" width="100%" alt="In ManiSkill3, the robot picks up a plant pot in the recorded episode on the left. On the right, it uses RAAG to pick up a pipe and place it on a plate.">
</p>

<p align="center"><em>
The yellow markers show how RAAG adapts a successful grasp of a plant pot to pick up a pipe.
</em></p>

## Method

<p align="center">
  <img src="docs/assets/motivation.png" width="100%" alt="Motivation: future prediction and action replay break under scene changes; RAAG transfers the gripper–object geometry of a past success">
</p>

<p align="center"><em>
(a) World action models (WAM) predict the future, which needs large-scale pre-training and can fail on unseen objects.
(b) Retrieval policies replay remembered actions from a large memory, which miss when the object moves or looks
different. (c) RAAG transfers the gripper–object relation of a past success, so a small memory generalizes.
</em></p>

Reusing past successes avoids retraining, but usually only when the new scene matches the memory: replaying recorded
actions needs the object in the same place, and servoing toward a remembered image, or retrieving by appearance, needs
the same object with the same colors and textures. Such a memory must cover nearly every scene, so it is costly to
collect and narrow in use. RAAG builds on the part that transfers, the gripper–object relation, in three steps:

1. **Remember** successful episodes, with the gripper–object relation at each step.
2. **Recall** the moment of a remembered success whose relation and object shape best match the current ones.
3. **Guide** the policy toward the relation that success reached next (where it grasped, or let go), applied to the
   current object or receptacle.

## Examples

In every example the recalled success differs from the test episode in object,
appearance or position, yet its gripper–object relation carries over. These examples show episodes where the frozen
policy failed. The [results table](#results) includes both successes and failures.

<p align="center">
  <img src="docs/assets/examples/failurebench.gif" width="100%" alt="FailureBench: the episode starts with the watering can toppled; the frozen OpenVLA-OFT-GRPO cannot pick it up; with RAAG it does">
</p>

**FailureBench** The frozen policy cannot pick the can up; with RAAG it does, guided
by a success with a hamburger.

<p align="center">
  <img src="docs/assets/examples/liberoplus_camera.gif" width="100%" alt="LIBERO-Plus, camera moved: the frozen π0 drops the book; with RAAG it puts the book in the caddy, letting go where a π0.5 success under the original camera let go">
</p>

**LIBERO-Plus** The frozen policy drops the book. With RAAG, π0 puts it in the caddy.

<details>
<summary>More examples from ManiSkill3, SimplerEnv Bridge and LIBERO-Plus</summary>

<p align="center">
  <img src="docs/assets/examples/maniskill_position.gif" width="100%" alt="OpenVLA-OFT misses the pipe on its own. With RAAG, it picks up the pipe using a remembered grasp of a plant pot.">
</p>

**ManiSkill3**, a pipe at an unseen position (seed 20). OpenVLA-OFT reaches the plate empty-handed (left).
With RAAG, it picks up the pipe and places it on the plate (middle), guided by a past grasp of a plant pot (right).

<p align="center">
  <img src="docs/assets/examples/maniskill_vision.gif" width="100%" alt="ManiSkill3, an unseen texture over the image: the frozen OpenVLA-OFT pushes the can away without picking it up; with RAAG it grasps the can the way a ketchup bottle was grasped in a training scene">
</p>

**ManiSkill3**, an unseen texture over the whole image (seed 4). The frozen
policy pushes the can away without picking it up; with RAAG it grasps the can, guided by a success with a ketchup
bottle in one of the training scenes.

<p align="center">
  <img src="docs/assets/examples/maniskill_semantic.gif" width="100%" alt="ManiSkill3, two objects: the frozen OpenVLA-OFT-PPO puts the baguette on the plate; with RAAG it takes the onion">
</p>

**ManiSkill3**, two objects on the table (seed 1). The frozen policy puts the
baguette on the plate; with RAAG it takes the onion, guided by a success with a hamburger.

<p align="center">
  <img src="docs/assets/examples/simpler.gif" width="100%" alt="SimplerEnv Bridge: the frozen OpenVLA-7B never grasps the eggplant; with RAAG it puts the eggplant in the basket">
</p>

**SimplerEnv Bridge**. The frozen policy hovers over the
eggplant until time runs out; with RAAG it grasps it as SpatialVLA did in another layout of the task.

<p align="center">
  <img src="docs/assets/examples/liberoplus_robot.gif" width="100%" alt="LIBERO-Plus, new robot start: the frozen OpenVLA-OFT leaves the bowl and hovers over the plate; with RAAG it grasps the bowl and places it">
</p>

**LIBERO-Plus**, a new robot start pose (level 1). The frozen policy leaves the bowl and hovers over the plate; with RAAG
it grasps the bowl.

</details>

## Results

The table shows success rates (%). **Policy alone** uses the baselines from our paper for
[LIBERO-Plus](https://arxiv.org/html/2611.41672v1#S4.T1), [SimplerEnv Bridge](https://arxiv.org/html/2611.41672v1#A9.T13),
[FailureBench](https://arxiv.org/html/2611.41672v1#S4.T2) and [ManiSkill3](https://arxiv.org/html/2611.41672v1#S4.T2).
We measured **With RAAG** using this repository. On LIBERO-Plus, the two columns cover different task sets
because we tested RAAG on a 560-task subset.

The [RLinf](https://github.com/RLinf/RLinf) team fine-tuned OpenVLA-OFT on ManiSkill3 to produce the GRPO and PPO checkpoints.

| Benchmark | Policy | Policy alone | **With RAAG** |
|---|---|---|---|
| **LIBERO-Plus**<br><sub>camera, robot, language, light,<br>background, noise and layout changes</sub> | π0 | 46.3 | **63.3** |
| | π0.5 | 85.7 | **89.2** |
| | OpenVLA-OFT (L1) | 69.6 | **80.9** |
| **SimplerEnv Bridge**<br><sub>real-to-sim tasks on a WidowX arm</sub> | OpenVLA-7B | 1.0 | **40.6** |
| | SpatialVLA | 42.7 | **62.5** |
| **FailureBench**<br><sub>out of distribution, each episode starting<br>from a state of a failed OpenVLA-OFT episode</sub> | OpenVLA-OFT | 13.1 | **58.3** |
| | OpenVLA-OFT-GRPO | 48.2 | **62.6** |
| | OpenVLA-OFT-PPO | 66.0 | **70.7** |
| **ManiSkill3**<br><sub>unseen objects, backgrounds,<br>instructions, distractors, positions</sub> | OpenVLA-OFT | 24.0 | **68.6** |
| | OpenVLA-OFT-GRPO | 57.5 | **72.0** |
| | OpenVLA-OFT-PPO | 75.9 | **82.3** |

### LIBERO-Plus, by kind of perturbation

| Policy | Setting | Camera | Robot | Language | Light | Background | Noise | Layout | **All** |
|---|---|---|---|---|---|---|---|---|---|
| π0 | Policy alone | 17.3 | 6.7 | 63.6 | 86.5 | 82.1 | 17.6 | 74.2 | 46.3 |
| | **With RAAG** | 48.8 | 32.5 | 70.3 | 91.9 | 90.6 | 38.8 | 70.6 | **63.3** |
| π0.5 | Policy alone | 75.4 | 77.5 | 85.6 | 96.9 | 94.6 | 89.7 | 85.7 | 85.7 |
| | **With RAAG** | 77.0 | 89.8 | 88.4 | 97.0 | 98.6 | 87.0 | 87.0 | **89.2** |
| OpenVLA-OFT (L1) | Policy alone | 56.4 | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | 69.6 |
| | **With RAAG** | 62.5 | 65.0 | 92.5 | 95.0 | 95.0 | 86.2 | 70.0 | **80.9** |

The π0 baseline (46.3%) comes from a [public rerun of the official checkpoint](https://github.com/sylvestf/LIBERO-plus/issues/61)
with replanning every five steps. [Zhang et al.](https://arxiv.org/html/2603.22078v1#S3.T4) report the π0.5 baseline, and the
[LIBERO-Plus leaderboard](https://github.com/sylvestf/LIBERO-plus#-libero-plus-benchmark-leaderboard) lists the OpenVLA-OFT result for the L1 head.

All three policies share a memory of 604 successful π0.5 episodes. To compare each policy with and without RAAG
on the same 560 tasks, [run the LIBERO-Plus evaluation](docs/RUN.md#libero-plus).

### Real robot

SO-ARM101 arm, OpenVLA-OFT fine-tuned on black-plate demonstrations; 60 trials per plate (three objects, 20 initial
positions each).

| Target plate | Without | **With RAAG** |
|---|---|---|
| black (as in the demonstrations) | 33.3 | **61.7** |
| white (unseen) | 10.0 | **56.7** |

To run the evaluations, follow the [simulation evaluation guide](docs/RUN.md) or the
[SO-ARM101 trial instructions](docs/REAL_ROBOT.md).

## Quick start

FailureBench saves states where the base OpenVLA-OFT policy failed. This example tests OpenVLA-OFT-GRPO from two
of those states, once on its own and once with RAAG. Use Linux (x86_64) and an NVIDIA GPU with
[driver 525 or newer](docs/INSTALL.md#1-requirements). A 24 GB GPU is enough, and the downloads total about 18 GB.

**1. Install the simulator.** FailureBench runs in the ManiSkill3 environment. If you already have the source, run
the setup command from the repository root. Otherwise, clone the repository first.

```bash
git clone https://github.com/JiaqiLi404/RAAG.git && cd RAAG
bash requirements/setup.sh maniskill
```

**2. Download the model, simulator assets and FailureBench start states.** If you already have any of these files,
[point RAAG to your local copies](docs/DATA.md#files-you-already-have) before running the commands below.

```bash
bash requirements/download.sh models oft-grpo
bash requirements/download.sh datasets maniskill failurebench
```

**3. Choose a memory.** Download the ManiSkill3 memory bank to use the same successful episodes as our FailureBench runs.

```bash
bash requirements/download.sh memories maniskill
```

To collect your own episodes, [get the OpenVLA-OFT-PPO checkpoint](docs/DATA.md#files-for-memory-collection), then
[build your ManiSkill3 memory bank](docs/MEMORY.md#maniskill3). In step 4, use `--memory-tag mine` and a fresh
`--label` for each run.

**4. Test two saved states.** The command selects two states from the `VisionImage` condition.

```bash
source requirements/activate.sh maniskill
bash requirements/check.sh
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source failure_bench --policy oft-grpo \
    --memory-tag v1 --memory-per-cell 1 --only VisionImage --per-cond 2 --ne 2 --label try
```

Look for the `frozen` and `with RAAG` rows at the end. The table says `PARTIAL` because this run covers one condition.
For the full FailureBench evaluation, use up to 64 saved states per condition (856 in total for each method).

```bash
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source failure_bench --policy oft-grpo \
    --memory-tag v1 --memory-per-cell 1 --per-cond 64 --ne 4 --label main
```

With `--label main`, the evaluator prints the success rates and saves them in `outputs/runs/maniskill_25main/eval_failure_bench_oft-grpo_main.txt`.
For all models, data and released memory for a benchmark, choose its row below.

| Benchmark | Install | Download | Run |
|---|---|---|---|
| FailureBench | `bash requirements/setup.sh maniskill` | `bash requirements/download.sh maniskill` | [FailureBench evaluation](docs/RUN.md#failurebench) |
| LIBERO-Plus | `bash requirements/setup.sh libero-plus` | `bash requirements/download.sh libero-plus` | [LIBERO-Plus evaluation](docs/RUN.md#libero-plus) |
| SimplerEnv Bridge | `bash requirements/setup.sh simpler` | `bash requirements/download.sh simpler` | [SimplerEnv evaluation](docs/RUN.md#simplerenv-bridge) |
| ManiSkill3 | `bash requirements/setup.sh maniskill` | `bash requirements/download.sh maniskill` | [ManiSkill3 evaluation](docs/RUN.md#maniskill3) |

## Documentation

- [Install a benchmark environment](docs/INSTALL.md)
- [Download models, datasets and released memory banks](docs/DATA.md)
- [Collect and use your own memory bank](docs/MEMORY.md)
- [Run evaluations and read the results](docs/RUN.md)
- [The improved version in this repo](docs/IMPROVED.md)
- [Run the SO-ARM101 experiments](docs/REAL_ROBOT.md)

## Citation

If RAAG helps your work, please cite the paper:

```bibtex
@article{raag2026,
  title   = {RAAG: Training-Free Retrieval-Augmented Action Generation Guided by Gripper--Object Geometry from
             Successful Experience},
  author  = {Li, Jiaqi and Wang, Guangming and Zheng, Shuntian and Zhang, Zitong and
             Pham, Hoang Hai and Fang, Yu and Gu, Sai and Wang, Hesheng and Guan, Yu},
  journal = {arXiv preprint arXiv:2611.41672},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.41672}
}
```

RAAG builds on [RLinf](https://github.com/RLinf/RLinf), [RL4VLA](https://github.com/gen-robot/RL4VLA),
[OpenVLA-OFT](https://github.com/moojink/openvla-oft), [openpi](https://github.com/Physical-Intelligence/openpi),
[SimplerEnv](https://github.com/simpler-env/SimplerEnv) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus).
RAAG is licensed under the [Apache License 2.0](LICENSE).
