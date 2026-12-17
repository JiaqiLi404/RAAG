# Running

Each evaluation tests the policy alone and with RAAG from the same starting states and with the same step budget.
Each attempt is scored separately. The tables below pair the **Policy alone** baselines from our paper with the
**With RAAG** results we measured using this repository.

## Run an evaluation

Run the commands from the repository root after [installing the environment](INSTALL.md) and
[downloading the files for your benchmark](DATA.md). Each example below uses the released memory. If you collected
your own, the [memory guide](MEMORY.md) shows how to test it.

| Benchmark | How to start |
|---|---|
| [FailureBench](#failurebench) or [ManiSkill3](#maniskill3) | Use one terminal. For a two-state FailureBench test, see the [README quick start](../README.md#quick-start). |
| [SimplerEnv Bridge](#simplerenv-bridge) | Use one terminal. One command per task runs the policy alone and with RAAG. |
| [LIBERO-Plus](#libero-plus) | Start the policy server in one terminal and run the simulator in a second terminal. |

On ManiSkill3 and FailureBench, `--ne 4` runs four episodes side by side on a 24 GB GPU. Use `--ne 8` on a 48 GB GPU.
Run `python -m scripts.eval_retrieval --help` for the full option list.

On ManiSkill3, FailureBench and SimplerEnv, RAAG uses object masks, robot sensors, forward kinematics and camera
calibration to choose actions. It uses simulator object poses only for scoring.

## LIBERO-Plus

The test covers 560 tasks across seven kinds of changes to the original LIBERO tasks. All three policies use the same
604 successful π0.5 episodes as memory.

**Terminal 1. Start one policy server and leave it running.** For π0.5, use the command below. For π0, change
`pi05_libero` to `pi0_libero`. Wait until the server prints `serving` and its port.

```bash
source requirements/activate.sh libero-plus
PYTHONPATH=third_party/pyoverlay_openpi_torch:third_party/openpi_clean/src:third_party/openpi_clean/packages/openpi-client/src:$PWD \
  python -m raag.envs.libero.serving.openpi_server --config pi05_libero --port 8000 --batch 8 --guide-n 8 --guide-step 0.5
```

For OpenVLA-OFT, use its own server in terminal 1.

```bash
source requirements/activate.sh libero-plus
PYTHONPATH=$PWD "${VENV_ROOT:-.}/.venv-openvla-oft/bin/python" -m raag.envs.libero.serving.oft_server --port 8000
```

**Terminal 2. Run the four suites with each method.** Set `model` to match your server (`pi05`, `pi0` or `oft`).
Leave `bank` empty for the released banks. For your own collection, set `bank=outputs/memory/libero/mine` and use
a new result tag, such as `tag=mine_full`.

```bash
source requirements/activate.sh libero-plus
export PYTHONPATH=third_party/pyoverlay_mujoco332:third_party/pyoverlay_plus:$PWD
model=pi05
tag=1
bank=""
for method in frozen improved; do
  for suite in spatial object goal 10; do
    python -m scripts.eval_libero --suite "${suite}_plus" --plus-per 2 --n-init 1 --server 127.0.0.1:8000 \
        --model "$model" --raag-config "$method" --raag-bank "$bank" --policy "${model}_${method}" --tag "$tag" &
  done
  wait
done
```

Rerun with the same tag to resume after an interruption. Use a new tag for an independent run.

The **Policy alone** rows show the success rates (%) from [Table 1 of our paper](https://arxiv.org/html/2611.41672v1#S4.T1).
We tested RAAG on a 560-task subset, with four runs for π0, seven for π0.5 and one for OpenVLA-OFT.
To compare both settings on the same tasks, use the two scores from your own run.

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

If [several clients share a policy server](../raag/envs/libero/README.md#running), use `--shard i/n` to split a suite among them.

## SimplerEnv Bridge

The two policies share 37 successful SpatialVLA episodes. Each policy runs four tasks from 24 starting layouts per
task, once alone and once with RAAG. Allow about one hour per policy on a 48 GB GPU.

The example runs OpenVLA-7B. For SpatialVLA, set `policy=simpler-spatialvla` and `label=svla`. For your own bank,
set `memory=my_svla` and choose a new label.

```bash
source requirements/activate.sh simpler
policy=simpler-openvla
label=openvla
memory=v1_svla
for task in spoon_cloth carrot_plate stack_cube eggplant_basket; do
  RAAG_DATASET=simpler_bridge RAAG_CONFIG=simpler/revised python -m scripts.eval_retrieval \
      --scene simpler --policy "$policy" --source official --only "$task" --memory-cells "$task" \
      --memory-tag "$memory" --n 24 --ne 1 --label "${label}_${task}"
done
python -m analysis.table_simpler --policy "$policy" --label "$label"
```

The **Policy alone** rows show the success rates (%) from [Table 13 of our paper](https://arxiv.org/html/2611.41672v1#A9.T13).
They match [SpatialVLA's WidowX results](https://arxiv.org/html/2501.15830v1#S4.T2). Our paper averages three runs.
Here we ran each policy with RAAG once. Each run covers 24 episodes per task, and the last column averages the four tasks.

| Policy | Setting | Spoon | Carrot | Stack | Eggplant | **Average** |
|---|---|---|---|---|---|---|
| OpenVLA-7B | Policy alone | 0.0 | 0.0 | 0.0 | 4.1 | 1.0 |
| | **With RAAG** | 20.8 | 50.0 | 16.7 | 75.0 | **40.6** |
| SpatialVLA | Policy alone | 16.7 | 25.0 | 29.2 | 100.0 | 42.7 |
| | **With RAAG** | 29.2 | 83.3 | 37.5 | 100.0 | **62.5** |

## FailureBench

FailureBench uses the ManiSkill3 memory and starts from 856 saved failures (up to 64 per condition).
If you already have the ManiSkill3 assets, add the saved states with `bash requirements/download.sh datasets failurebench`.

Run the example for OpenVLA-OFT-GRPO. Use `oft-ppo` or `oft-base` for the other policies after downloading their
checkpoints. For your own memory, change `--memory-tag v1` to `--memory-tag mine` and choose a new label.

```bash
source requirements/activate.sh maniskill
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source failure_bench --policy oft-grpo \
    --memory-tag v1 --memory-per-cell 1 --ne 4 --label main
```

Allow about 8 hours per policy on a 24 GB GPU or 4 hours on a 48 GB GPU.

The **Policy alone** rows show the FailureBench success rates (%) from [Table 2 of our paper](https://arxiv.org/html/2611.41672v1#S4.T2).
Position, Appearance and Adjacent group failures by what happened to the object.
The OOD score averages the Vision, Semantic and Execution condition groups.

| Policy | Setting | ID | Position | Appearance | Adjacent | **OOD** |
|---|---|---|---|---|---|---|
| OpenVLA-OFT | Policy alone | 18.8 | 7.1 | 12.2 | 19.9 | 13.1 |
| | **With RAAG** | 59.4 | 56.5 | 64.4 | 61.1 | **58.3** |
| OpenVLA-OFT-GRPO | Policy alone | 62.5 | 44.8 | 46.8 | 52.7 | 48.2 |
| | **With RAAG** | 68.8 | 64.9 | 72.3 | 60.5 | **62.6** |
| OpenVLA-OFT-PPO | Policy alone | 84.4 | 65.3 | 63.8 | 68.2 | 66.0 |
| | **With RAAG** | 78.1 | 73.4 | 72.9 | 70.9 | **70.7** |

## ManiSkill3

The robot puts the named object on a plate. It runs 64 episodes in the original condition (ID) and in each of 13 new
conditions (OOD). These change the appearance of the scene (Vision), the objects or instructions (Semantic), or the
object and robot positions (Execution). The released bank supplies one success per training object–scene pair, 255 in all.

Use `oft-grpo`, `oft-ppo` or `oft-base` for the policy you downloaded. For your own bank, use `--memory-tag mine`
and a new label. A full run takes about 8 hours per policy on a 24 GB GPU or 4 hours on a 48 GB GPU.

```bash
source requirements/activate.sh maniskill
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source official --policy oft-grpo \
    --memory-tag v1 --memory-per-cell 1 --ne 4 --label main
```

The **Policy alone** rows show the ManiSkill3 success rates (%) from [Table 2 of our paper](https://arxiv.org/html/2611.41672v1#S4.T2).

| Policy | Setting | ID | Vision | Semantic | Execution | **OOD** |
|---|---|---|---|---|---|---|
| OpenVLA-OFT | Policy alone | 35.9 | 31.2 | 27.6 | 13.3 | 24.0 |
| | **With RAAG** | 75.0 | 76.2 | 69.7 | 59.9 | **68.6** |
| OpenVLA-OFT-GRPO | Policy alone | 93.8 | 75.6 | 55.3 | 41.7 | 57.5 |
| | **With RAAG** | 85.9 | 84.7 | 68.8 | 62.5 | **72.0** |
| OpenVLA-OFT-PPO | Policy alone | 96.9 | 89.1 | 69.4 | 69.3 | 75.9 |
| | **With RAAG** | 90.6 | 92.8 | 80.0 | 74.0 | **82.3** |

## SO-ARM101

The [SO-ARM101 guide](REAL_ROBOT.md) describes the hardware, trial protocol and results.

## From the records to the tables

The evaluators save episode records under `outputs/runs/`. The commands below print your own success rates
from those records without a GPU. Use the same label or tag you used for evaluation.

### LIBERO-Plus

Results are in `outputs/runs/libero/<policy>/<tag>/<suite>/episodes.shard*.jsonl`. After the π0.5 example above, print
one row for the policy alone and one for RAAG. Each complete run has `n=560`.

```bash
python -m analysis.table_libero cells plus pi05_frozen/1
python -m analysis.table_libero cells plus pi05_improved/1
```

To average repeated runs of one method, pass their tags together, for example `pi05_improved/1 pi05_improved/2`.

### SimplerEnv Bridge

Each task writes `outputs/runs/simpler_bridge/eval_official_<policy>_<label>_<task>.json`. Give the table command
the shared label (for example, `openvla`) to print all four task rates and their average.

```bash
python -m analysis.table_simpler --policy simpler-openvla --label openvla
```

### FailureBench and ManiSkill3

A run writes `outputs/runs/maniskill_25main/eval_<source>_<policy>_<label>.json`. Use `--arm` to select its label.
The table includes both benchmarks when both have results.

```bash
python -m analysis.table_baselines --arm main --policies oft-grpo
```

ID measures success in the original condition. The [scoring code](../raag/evaluation/aggregate.py) averages the
success rates for the conditions in each group (Vision, Semantic and Execution), then averages the three group means
to get the OOD rate. `[PARTIAL]` means conditions or shards are missing.

Use `--frozen-mean --list-runs` to average your own complete runs. To split a long evaluation, use `--shard r/n`.
The resulting filenames end in `_shard<r>of<n>.json`. Keep the same label for all shards of one run.

To print OOD rates for two ablation runs, use their labels.

```bash
python -m analysis.table_ablation --label full --label look
```

## Other experiments

### Ablations

RAAG with one thing changed, for the base OpenVLA-OFT, on FailureBench and ManiSkill3: RAAG alone (`--skip-base`). For
this policy `contact` and `revised` are the same method. The rows marked * also run without the policy's finishing turn;
compare them with the row *RAAG without the policy's finishing turn*.

| change | reproduce |
|---|---|
| **RAAG** | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=contact \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label full; done` |
| *components* | |
| no geometric retrieval (one episode of the memory per test episode, chosen by the look of the object) | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_MEM_SELECT=look \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label look; done` |
| no future guidance (replays the recalled actions)* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_METHOD=replay_gr \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label replay; done` |
| no confidence gate (a fixed blend of 0.5) | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_FUSE_W=0.5 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label nogate; done` |
| *choice of the memory's episode* | |
| always the same episode | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_MEM_SELECT=fixed \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label fixed; done` |
| a random episode, drawn anew for each test episode | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_MEM_SELECT=random \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label random; done` |
| the memory's most central episode, by its approach and placement | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_MEM_SELECT=relproto \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label relproto; done` |
| the most central episode of the same object (an unseen object: of the whole memory) | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_MEM_SELECT=proto \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label proto; done` |
| appearance as the retrieval key instead of geometry | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_LOCALIZE_KEY=emb \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label emb; done` |
| the key without its relation term | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=maniskill/key/norel_revised \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label norel; done` |
| the key without its shape term | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=maniskill/key/noshape_revised \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label noshape; done` |
| the key without its appearance term | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=maniskill/key/noappearance_revised \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label noappearance; done` |
| *use of the memory* | |
| replays the actions, episode chosen by looks* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_METHOD=replay_look \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label replay_look; done` |
| visual servoing to the memory's endpoints, without policy actions* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_METHOD=ram \`<br>`RAAG_FUSE_MODE=servo RAAG_POLICY_FINISHES=0 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label servo_endpoint; done` |
| only the approach is guided, then the policy | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised \`<br>`RAAG_HANDOFF_AFTER_LOCALIZE=1 \`<br>`RAAG_HANDOFF_CLOSED_START=1 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label locateonly; done` |
| the policy makes the approach, RAAG guides grasp, carry and placement | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_SKIP_LOCALIZE=1 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label interactonly; done` |
| the approach servoed to the memory instead of blended | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_FUSE_MODE=servo \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label servo; done` |
| RAAG's whole routine without any policy action (servoing to the memory, its checks and retries)* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=maniskill/ablation/servo_novla_revised \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label nopolicy; done` |
| *size of the memory* | |
| one episode in all (`MEMORY_SUBSAMPLE_SEED=k` picks another) | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=contact MEMORY_SUBSAMPLE=1 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label one; done` |
| sixteen cells | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=contact MEMORY_SUBSAMPLE=16 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label sixteen; done` |
| *other controls* | |
| RAAG without the policy's finishing turn* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_POLICY_FINISHES=0 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label nofinish; done` |
| a hard switch between policy and memory instead of the blend* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_FUSE_MODE=switch \`<br>`RAAG_POLICY_FINISHES=0 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label switch; done` |
| a bounded correction of the policy's step* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_FUSE_MODE=residual \`<br>`RAAG_POLICY_FINISHES=0 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label residual; done` |
| the smallest correction that reaches the memory's step* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_FUSE_MODE=project \`<br>`RAAG_POLICY_FINISHES=0 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label project; done` |
| RAAG's camera extrinsics off by 2 degrees and 2 cm* | `for s in official failure_bench; do \`<br>`RAAG_CONFIG=revised RAAG_CALIB_NOISE=2,2 \`<br>`RAAG_POLICY_FINISHES=0 \`<br>`python -m scripts.eval_retrieval \`<br>`--source $s --policy oft-base --ne 4 \`<br>`--skip-base --memory-per-cell 1 \`<br>`--label calib; done` |

### A policy's own memory

To test OpenVLA-OFT-GRPO with a memory of its own successes, [collect its ManiSkill3 memory bank](MEMORY.md#maniskill3)
with `--policy oft-grpo --tag v1_grpo`. The table compares this bank with the shared one.

| policy | memory | ManiSkill3 OOD | FailureBench OOD | reproduce |
|---|---|---|---|---|
| OpenVLA-OFT-GRPO | shared, 255 episodes | 72.0 | 62.6 | the [ManiSkill3](#maniskill3) and [FailureBench](#failurebench) evaluation commands |
| OpenVLA-OFT-GRPO | its own, 252 episodes | 75.8 | 64.2 | `for s in official failure_bench; do RAAG_CONFIG=contact \`<br>`  python -m scripts.eval_retrieval --source $s --policy oft-grpo \`<br>`  --memory-tag v1_grpo --memory-per-cell 1 --ne 4 --skip-base --label own_grpo; done` |

### Retrieval baselines

Over the same memory (all 750 of its episodes): RT-Cache, which replays the actions recalled by an image embedding, and
VINN, nearest neighbours without a policy.

```bash
python -m raag.comparisons.rtcache_index --tag v1 --split train      # the index that both read, once
RAAG_CONFIG=default RAAG_METHOD=rtcache python -m scripts.eval_retrieval --source official --policy oft-base --ne 4 --label rtcache
RAAG_CONFIG=default RAAG_METHOD=vinn    python -m scripts.eval_retrieval --source official --policy oft-base --ne 4 --label vinn
```

### Other analyses

Cost per step (RAAG over all 750 episodes of the memory):

```bash
RAAG_CONFIG=revised python -m analysis.bench_efficiency --source failure_bench --policy oft-base --ne 1 --per-cond 4 --label tim
python -m analysis.bench_efficiency --aggregate 'outputs/runs/maniskill_25main/timing_tim*.jsonl'
```

On one 48 GB GPU, a localization round takes 57.7 ms for the policy's forward pass and 32.8 ms of CPU time for RAAG's
retrieval and mask geometry: 94.9 ms one after the other, 61.8 ms overlapped.

The gate's signals as predictors of a failure (AUROC), from fresh starts and from failure states:

```bash
python -m analysis.gate_auroc --policy oft-grpo
python -m analysis.gate_auroc --policy oft-grpo --source failure_bench
```

The data guide shows how to [compare SAM 3, GroundingDINO + SAM 2 and fine-tuned SAM 3](DATA.md#sam-3-optional).
To test whether the models recognize the task's object and plate in the first frame, run the commands below.

```bash
source requirements/activate.sh maniskill
python -m analysis.seg_dump_first_frames --out outputs/sam3/first_frames
source requirements/activate.sh sam3
python -m analysis.seg_identify_first_frames --frames outputs/sam3/first_frames --outputs outputs \
    --model sam3=models/sam3 --model finetuned=models/sam3_finetuned --out outputs/sam3/first_frames_id
```

Object masks predicted by SAM 3 in an evaluation (ManiSkill3 and FailureBench): start a server, then run with
`RAAG_PERCEPTION=sam3track RAAG_SAM3_TRACK_URL=http://127.0.0.1:18711`:

```bash
source requirements/activate.sh sam3
python -m real_robot.perception.sam3_track_server --model models/sam3 --port 18711
```

## Visualization

`--video` on an evaluation writes a folder for every episode:

```bash
# ManiSkill3 and FailureBench: a few episodes of one condition
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source official --policy oft-grpo --memory-per-cell 1 \
    --only VisionWhole05 --n 8 --ne 4 --label show --video
```

The folder is `outputs/runs/<dataset>/viz/raag_<source>/sample<k>_<group>_<episode>/`; `<dataset>` is `maniskill_25main`
or `simpler_bridge` (move it away before the next run with `--video` on the same episodes: it is written over):

- `base.mp4`: the frozen policy's episode; `pipeline.mp4`: RAAG's, with the stage and the guidance written on it
  (`pipeline_raw_all_attempts.mp4` without them); one video per stage.
- `topk_guidance.png`, `topk_transport.png`: the five episodes of the memory closest to the state, with their distances.
- `memory.json`, `attempts.json` and one trace per stage (`trace.json`, `grasp_trace.json`, `transport_trace.json`): the
  episodes recalled, the attempts, every step's numbers.

`--video` renders every episode, which takes time. On LIBERO-Plus, `scripts.eval_libero --video` writes one file per
episode to `outputs/runs/libero/<policy>/<tag>/<suite>/videos/`, named `S` or `F`; these and the printed `SUCCESS` count
episodes that succeed within 1.5 times the official step limit, the tables only those within the limit itself.

A side-by-side clip: the frozen policy, RAAG and the memory's episode that RAAG recalled, then a still of the gripper's
place relative to the object in the memory and in the episode. Pick an episode that the frozen policy fails and RAAG
solves: the clip labels them so.

```bash
source requirements/activate.sh maniskill
python -m analysis.video_showcase maniskill --memory-root outputs/memory/maniskill_25main \
    --episode outputs/runs/maniskill_25main/viz/raag_official/sample04_Vision_VisionWhole05v1_test_seed4 \
    --title "ManiSkill3 | seed 4 | OpenVLA-OFT-GRPO" --now "7up can" --out clip.gif
```

```bash
# LIBERO-Plus: both arms' runs with --video, and the recalled episode of the memory replayed from its recorded actions
source requirements/activate.sh libero-plus
export PYTHONPATH=third_party/pyoverlay_mujoco332:third_party/pyoverlay_plus:$PWD
python -m raag.envs.libero.bank.replay --bank outputs/memory/libero/p2/raag_bank_10.npz --suite 10 --episode 169 \
    --out outputs/runs/libero/replay/p2_10_ep169
python -m analysis.video_showcase libero --frozen-run outputs/runs/libero/pi0_frozen/1/10_plus \
    --raag-run outputs/runs/libero/pi0_improved/1/10_plus --scene task913_i00_nominal --bank p2 --at 201 \
    --title "LIBERO-Plus | task 913 | π0" --out clip.gif
```

`--at` names a step of your own RAAG record. `python -m analysis.video_showcase maniskill --help` and `libero --help` list
the options. The episodes of the ManiSkill3 and SimplerEnv memories carry their own previews: a `*_phases.png` montage and
an `*.mp4` with the stages marked, next to each under `outputs/memory/`.

## If something fails

### A run stops, or does not start

| symptom | cause and fix |
|---|---|
| `No module named 'rlinf'`, `mani_skill`, `openpi` or `simpler_env` | another environment is active: `source requirements/activate.sh <benchmark>` in this shell |
| `CUDA out of memory` | too many episodes side by side, or another program on the GPU (`nvidia-smi`): `--ne 4`, or `--ne 2`; the policy server of LIBERO-Plus: `--batch 4` |
| `cannot create buffer`, after some conditions | the renderer has no memory left: a smaller `--ne`, or, on `official`, one condition per process under one label: `--shard 0/14`, `--shard 1/14`, … |
| "rendering on the CPU", "no Vulkan driver" | ManiSkill3 and SimplerEnv found no NVIDIA Vulkan driver and render on the CPU, or not at all. The driver's graphics libraries bring it back (on Ubuntu `libnvidia-gl-<driver version>`; in a container `NVIDIA_DRIVER_CAPABILITIES=all`) |
| "MuJoCo cannot render through EGL" (LIBERO-Plus) | the same graphics libraries are missing |
| `RuntimeError: MuJoCo 3.8.1 … LIBERO runs on 3.3.2` | the `PYTHONPATH` of terminal 2 was left out: it puts MuJoCo 3.3.2 first |
| `no failure states found` | the files are missing, or their path is another: `bash requirements/download.sh list` |
| `per_cell(1) -> 0 samples`, or `GraspIndex: no grasp-segment frames` | no memory under `outputs/memory/`, or another `--memory-tag`: `bash requirements/download.sh memories maniskill` |
| the LIBERO-Plus client prints nothing | it is waiting for the server: wait for `serving …` there, and use the same port |
| `a request carries __seeds__ … (with --guide-n)` | the server was started without `--guide-n 8` |
| SimplerEnv or ManiSkill3 stops without a message (segmentation fault) | a package of the environment was changed (numpy above all): run `setup.sh` for that benchmark again |
| the disk is full | `VENV_ROOT=<dir>` before `setup.sh`, `download.sh` and `activate.sh` puts the environments and `.tools/` on another disk; `UV_CACHE_DIR=<dir>` moves uv's download cache (about 20 GB, `~/.cache/uv`) |
| anything else | run the same command again: `setup.sh` and `download.sh` resume; `bash requirements/check.sh` tests the environments |

### The run ends, but the numbers are off

| symptom | cause |
|---|---|
| my policy-only scores differ from the published baselines | The tables use the baselines from our paper. For a comparison on the same episodes, use both scores from [your own evaluation records](#from-the-records-to-the-tables). |
| the rates vary by a few points between runs | The simulator and policy can give different outcomes. Repeat the run on the same GPU type with the same `--ne`, which also affects layout selection on `official`. |
| rates well below the tables | rendering on the CPU; another memory than ours (`--memory-tag`, `OUTPUTS`), or not one episode per cell (`--memory-per-cell 1`); `RAAG_CONFIG` or `RAAG_DATASET` left out; an earlier run of the same `--label` mixed in |
| a row marked `[PARTIAL]` | the run is not finished: some conditions or shards have no result yet, and the mean of the rest is not the number of the table |
| results of two runs under one name | a `--label` (or `--policy`/`--tag` on LIBERO-Plus) used twice: the files of the second run overwrite, or continue, those of the first |
| the base OpenVLA-OFT acts at random | `Base-Main` alone is a LIBERO policy, and its ManiSkill fine-tuning is the LoRA: the code loads both; a tool of your own has to do the same |

## Code map

```
raag/
├── core/          the scene and policy interfaces, the robot's conventions, geometry, masks and cameras
├── memory/        the memory of successes: collecting, reading, phases, crop embeddings
├── method/        RAAG: localize → grasp → transport, the confidence gate, one episode, the lock-step driver
├── evaluation/    evaluation drivers, per-episode records and videos, the definition of a table's number
├── comparisons/   ablations and baselines (RT-Cache, VINN)
├── envs/          ManiSkill3, SimplerEnv, and the client/server harness that runs LIBERO-Plus
├── policies/      OpenVLA-OFT and the SimplerEnv policies
└── paths.py       the paths of the models, data and outputs
config/            RAAG's configurations
scripts/           entry points: collect_memory, collect_failures, eval_retrieval, eval_libero
analysis/          tables, timing and the example videos
requirements/      setup.sh (environments), download.sh (models, datasets, memories), activate.sh, check.sh; the package
                   lists and the patches to third-party code
real_robot/        the SO-ARM101 (docs/REAL_ROBOT.md)
```
