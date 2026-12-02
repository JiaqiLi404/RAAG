# RAAG: Training-Free Retrieval-Augmented Action Generation Guided by Gripper–Object Geometry from Successful Experience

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
- **Consistent gains, largest for weak policies.** All nine
  policy–benchmark pairs below improve: by about 40 points where the frozen policy is weakest (OpenVLA-7B on
  SimplerEnv Bridge: 1.0% → 40.6%), by 2 to 6 points for the strongest, π0.5 and OpenVLA-OFT-PPO. On a real SO-ARM101 arm, success with an unseen plate rises from 10.0% to 56.7%.

<p align="center">
  <img src="docs/assets/examples/maniskill_position.gif" width="100%" alt="ManiSkill3, a pipe at an unseen position: the frozen OpenVLA-OFT goes to the plate empty-handed; with RAAG it grasps the pipe the way a potted plant was grasped in another scene">
</p>

<p align="center"><em>
ManiSkill3, a pipe at an unseen position (seed 20). Left: the frozen policy goes
to the plate empty-handed. Middle: with RAAG it grasps the pipe and places it. Right: the success RAAG recalled, with a
potted plant. The closing still shows the shared gripper–object relation.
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
appearance or position, yet its gripper–object relation carries over. These are episodes the frozen policy fails;
[Results](#results) counts all episodes.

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
<summary>More examples: an unseen texture, the wrong object, SimplerEnv, a new robot start</summary>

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

Success rate (%) of the same policy with and without RAAG, on the same episodes and step budget, one attempt per
episode. Simulation results come from this repository's improved version of the paper's method
([docs/IMPROVED.md](docs/IMPROVED.md) compares the two; both are runnable). OpenVLA-OFT-GRPO and -PPO are OpenVLA-OFT
after reinforcement learning on ManiSkill3 ([RLinf](https://github.com/RLinf/RLinf)).

<!-- The OpenVLA-OFT rows of FailureBench and ManiSkill3 are being rerun, their numbers follow. -->

| Benchmark | Policy | Without | **With RAAG** |
|---|---|---|---|
| **LIBERO-Plus**<br><sub>camera, robot, language, light,<br>background, noise and layout changes</sub> | π0 | 50.8 | **63.3** |
| | π0.5 | 87.1 | **89.2** |
| | OpenVLA-OFT | 70.4 | **80.9** |
| **SimplerEnv Bridge**<br><sub>real-to-sim tasks on a WidowX arm</sub> | OpenVLA-7B | 1.0 | **40.6** |
| | SpatialVLA | 42.7 | **62.5** |
| **FailureBench**<br><sub>out of distribution, each episode starting<br>from a state of a failed OpenVLA-OFT episode</sub> | OpenVLA-OFT | – | – |
| | OpenVLA-OFT-GRPO | 45.7 | **62.6** |
| | OpenVLA-OFT-PPO | 67.8 | **70.7** |
| **ManiSkill3**<br><sub>unseen objects, backgrounds,<br>instructions, distractors, positions</sub> | OpenVLA-OFT | – | – |
| | OpenVLA-OFT-GRPO | 58.4 | **72.0** |
| | OpenVLA-OFT-PPO | 76.7 | **82.3** |

### LIBERO-Plus, by kind of perturbation

| Policy | | Camera | Robot | Language | Light | Background | Noise | Layout | **All** |
|---|---|---|---|---|---|---|---|---|---|
| π0 | Without | 17.8 | 13.4 | 59.7 | 91.2 | 87.2 | 20.6 | 65.9 | 50.8 |
| | **With RAAG** | **48.8** | **32.5** | **70.3** | **91.9** | **90.6** | **38.8** | **70.6** | **63.3** |
| π0.5 | Without | 72.9 | 86.8 | 85.7 | **97.5** | 98.2 | 83.0 | 85.9 | 87.1 |
| | **With RAAG** | **77.0** | **89.8** | **88.4** | 97.0 | **98.6** | **87.0** | **87.0** | **89.2** |
| OpenVLA-OFT | Without | 57.5 | 32.5 | 86.2 | 93.8 | 83.8 | 76.2 | 62.5 | 70.4 |
| | **With RAAG** | **62.5** | **65.0** | **92.5** | **95.0** | **95.0** | **86.2** | **70.0** | **80.9** |

One memory (frozen π0.5's successes on the unperturbed tasks) serves all three policies; the π0 and π0.5 rows average
several runs, and All is the rate over the 560 test tasks. RAAG lifts π0 from 17.8% to 48.8% under camera changes and
doubles OpenVLA-OFT under new robot start poses, from 32.5% to 65.0%. Under Noise, LIBERO-Plus's leaderboard lists
79.0% for π0; others running the official checkpoint get 16–19%
([LIBERO-plus#61](https://github.com/sylvestf/LIBERO-plus/issues/61)), in line with our 20.6%.

### Real robot

SO-ARM101 arm, OpenVLA-OFT fine-tuned on black-plate demonstrations; 60 trials per plate (three objects, 20 initial
positions each). These are our paper's results, with the paper's method:

| Target plate | Without | **With RAAG** |
|---|---|---|
| black (as in the demonstrations) | 33.3 | **61.7** |
| white (unseen) | 10.0 | **56.7** |

All results with the commands that reproduce them: [docs/RUN.md](docs/RUN.md); the robot: [docs/REAL_ROBOT.md](docs/REAL_ROBOT.md).

## Quick start

RAAG needs Linux (x86_64) with an NVIDIA GPU (24 GB of memory are enough) and its driver (525 or newer), and about 70 GB
of disk for ManiSkill3 and FailureBench, which this example uses; the other benchmarks are in the table below.

**1. Install.** One script builds the environment and fetches the third-party code, without root:

```bash
git clone https://github.com/JiaqiLi404/RAAG.git && cd RAAG
bash requirements/setup.sh maniskill
```

**2. Download** the three OpenVLA-OFT policies, the simulator's assets, FailureBench and our memory (about 49 GB in all). If
some of them are already on your machine, set their path as in [docs/DATA.md](docs/DATA.md#files-you-already-have):
they are then not downloaded.

```bash
bash requirements/download.sh maniskill
bash requirements/download.sh list         # every file: found or missing
```

**3. Run.** First a check and a try, two episodes of one condition with the frozen policy and with RAAG (about ten minutes):

```bash
source requirements/activate.sh maniskill
bash requirements/check.sh                 # the environment, the GPU, the simulator, the files
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source official --policy oft-grpo --memory-per-cell 1 \
    --only VisionImage --n 2 --ne 2 --label try
python -m analysis.table_baselines --arm try --policies oft-grpo
```

Then the whole of ManiSkill3, 896 episodes with each of the two (about 8 hours on a 24 GB GPU, 4 on a 48 GB GPU), and its
success rates:

```bash
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source official --policy oft-grpo --memory-per-cell 1 \
    --ne 4 --label main
python -m analysis.table_baselines --arm main --policies oft-grpo
```

The same three steps for the other benchmarks (the results, and the commands that reproduce each of them, are in
[docs/RUN.md](docs/RUN.md)):

| benchmark | install | download | run |
|---|---|---|---|
| LIBERO-Plus | `bash requirements/setup.sh libero-plus` | `bash requirements/download.sh libero-plus` | [docs/RUN.md](docs/RUN.md#libero-plus) |
| SimplerEnv Bridge | `bash requirements/setup.sh simpler` | `bash requirements/download.sh simpler` | [docs/RUN.md](docs/RUN.md#simplerenv-bridge) |
| FailureBench | as ManiSkill3 | as ManiSkill3 | [docs/RUN.md](docs/RUN.md#failurebench) |
| ManiSkill3 | `bash requirements/setup.sh maniskill` | `bash requirements/download.sh maniskill` | [docs/RUN.md](docs/RUN.md#maniskill3) |

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md) — the environments, one command per benchmark
- [docs/DATA.md](docs/DATA.md) — checkpoints, our releases on Hugging Face, the benchmark data
- [docs/MEMORY.md](docs/MEMORY.md) — collecting the memories
- [docs/RUN.md](docs/RUN.md) — running each benchmark, the results with their commands, other experiments, videos,
  failures
- [docs/IMPROVED.md](docs/IMPROVED.md) — how RAAG further improves on the success rates reported in the paper
- [docs/REAL_ROBOT.md](docs/REAL_ROBOT.md) — the SO-ARM101 experiments

## Citation

If RAAG helps your work, please cite the paper:

```bibtex
@misc{raag2026,
  title   = {RAAG: Training-Free Retrieval-Augmented Action Generation Guided by Gripper--Object Geometry from
             Successful Experience},
  author  = {Li, Jiaqi and Wang, Guangming and Zheng, Shuntian and Zhang, Zitong and
             Pham, Hoang Hai and Fang, Yu and Gu, Sai and Wang, Hesheng and Guan, Yu},
  year    = {2026}
}
```

RAAG builds on [RLinf](https://github.com/RLinf/RLinf), [RL4VLA](https://github.com/gen-robot/RL4VLA),
[OpenVLA-OFT](https://github.com/moojink/openvla-oft), [openpi](https://github.com/Physical-Intelligence/openpi),
[SimplerEnv](https://github.com/simpler-env/SimplerEnv) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus).
Licensed under Apache-2.0 ([LICENSE](LICENSE)).
