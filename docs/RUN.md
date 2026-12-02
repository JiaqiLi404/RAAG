# Running

An evaluation takes a frozen policy and plays a benchmark's episodes twice: once with the policy alone, once with RAAG on
top of it. Both start from the same states, get the same number of steps, and are scored on their own. On SimplerEnv
Bridge, FailureBench and ManiSkill3, RAAG's control decisions read object masks, the robot's proprioception, forward
kinematics and the camera calibration; simulator poses are used for scoring only.

Before the first run: the environments ([INSTALL.md](INSTALL.md)) and the models, datasets and memories
([DATA.md](DATA.md)). Every command below runs from the repository root, after `source requirements/activate.sh
<benchmark>` (`libero-plus`, `simpler` or `maniskill`) in the same shell.

## Run an evaluation

| file | benchmark |
|---|---|
| [`scripts/eval_libero.py`](../scripts/eval_libero.py) | LIBERO-Plus: one suite, with the policy alone or with RAAG, as a client of a server that runs the policy |
| [`scripts/eval_retrieval.py`](../scripts/eval_retrieval.py) | SimplerEnv Bridge, FailureBench, ManiSkill3: every episode, with the policy alone and with RAAG |

Each writes one record per episode; when a run has ended, the tables are read from the records
([From the records to the tables](#from-the-records-to-the-tables), after the benchmarks).

A first try, two episodes of one condition with both arms, about ten minutes (mostly the loading of the model):

```bash
source requirements/activate.sh maniskill
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source official --policy oft-grpo --memory-per-cell 1 \
    --only VisionImage --n 2 --ne 2 --label try
python -m analysis.table_baselines --arm try --policies oft-grpo
```

The options of `scripts.eval_retrieval` that you may want to change:

| option | values |
|---|---|
| `--source` | `official` (fresh starts) or `failure_bench` (starts from saved failure states) |
| `--policy` | `oft-base`, `oft-grpo`, `oft-ppo`; for SimplerEnv `simpler-openvla`, `simpler-spatialvla` |
| `--label` | the name of the run, in its result files: give every run its own |
| `--ne` | episodes played side by side: 4 on a 24 GB GPU, 8 on a 48 GB GPU |
| `--shard r/n` | plays part `r` of `n`, so that a benchmark spreads over several GPUs, one process each |

`python -m scripts.eval_retrieval --help` lists the others. A run writes its records at the end: a run that stops starts
over, so split a long one with `--shard`.

## LIBERO-Plus

LIBERO-Plus changes each original LIBERO task in seven ways. The test set is 560 of its tasks, two for every kind of
change and original task, one episode each. RAAG's memory: 604 successful episodes of π0.5 on the unchanged tasks, shared
by the three policies. Two programs run, in two terminals; the frozen policy and RAAG are two commands.

**Terminal 1, the server** with the policy (leave it running; it prints `serving …` with its port when it is ready). For
π0.5 and π0, and for OpenVLA-OFT:

```bash
source requirements/activate.sh libero-plus
# π0.5 (π0: --config pi0_libero); --guide-n and --guide-step let RAAG guide the policy's sampling
PYTHONPATH=third_party/pyoverlay_openpi_torch:third_party/openpi_clean/src:third_party/openpi_clean/packages/openpi-client/src:$PWD \
  python -m raag.envs.libero.serving.openpi_server --config pi05_libero --port 8000 --batch 8 --guide-n 8 --guide-step 0.5
```

```bash
source requirements/activate.sh libero-plus
PYTHONPATH=$PWD "${VENV_ROOT:-.}/.venv-openvla-oft/bin/python" -m raag.envs.libero.serving.oft_server --port 8000
```

**Terminal 2, the clients** with the simulator (the commands of the table, four at once, one per suite):

```bash
source requirements/activate.sh libero-plus
export PYTHONPATH=third_party/pyoverlay_mujoco332:third_party/pyoverlay_plus:$PWD
```

Success rate (%), by kind of change, frozen policy → with RAAG:

<table>
<tr><th>policy</th><th>Camera</th><th>Robot</th><th>Language</th><th>Light</th><th>Background</th><th>Noise</th><th>Layout</th><th>all</th></tr>
<tr><td><b>π0</b></td><td>17.8 → <b>48.8</b></td><td>13.4 → <b>32.5</b></td><td>59.7 → <b>70.3</b></td><td>91.2 → <b>91.9</b></td><td>87.2 → <b>90.6</b></td><td>20.6 → <b>38.8</b></td><td>65.9 → <b>70.6</b></td><td>50.8 → <b>63.3</b></td></tr>
<tr><td colspan="9"><b>reproduce</b>: terminal 1, the openpi server with <code>--config pi0_libero</code>; terminal 2, the frozen policy:<pre>for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 \
    --server 127.0.0.1:8000 --model pi0 --raag-config frozen \
    --policy pi0_frozen --tag 1 &amp;
done; wait</pre>and RAAG:<pre>for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 \
    --server 127.0.0.1:8000 --model pi0 --raag-config improved \
    --policy pi0_improved --tag 1 &amp;
done; wait</pre></td></tr>
<tr><td><b>π0.5</b></td><td>72.9 → <b>77.0</b></td><td>86.8 → <b>89.8</b></td><td>85.7 → <b>88.4</b></td><td><b>97.5</b> → 97.0</td><td>98.2 → <b>98.6</b></td><td>83.0 → <b>87.0</b></td><td>85.9 → <b>87.0</b></td><td>87.1 → <b>89.2</b></td></tr>
<tr><td colspan="9"><b>reproduce</b>: terminal 1, the openpi server with <code>--config pi05_libero</code>; terminal 2, the frozen policy:<pre>for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 \
    --server 127.0.0.1:8000 --model pi05 --raag-config frozen \
    --policy pi05_frozen --tag 1 &amp;
done; wait</pre>and RAAG:<pre>for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 \
    --server 127.0.0.1:8000 --model pi05 --raag-config improved \
    --policy pi05_improved --tag 1 &amp;
done; wait</pre></td></tr>
<tr><td><b>OpenVLA-OFT</b></td><td>57.5 → <b>62.5</b></td><td>32.5 → <b>65.0</b></td><td>86.2 → <b>92.5</b></td><td>93.8 → <b>95.0</b></td><td>83.8 → <b>95.0</b></td><td>76.2 → <b>86.2</b></td><td>62.5 → <b>70.0</b></td><td>70.4 → <b>80.9</b></td></tr>
<tr><td colspan="9"><b>reproduce</b>: terminal 1, OpenVLA-OFT's server; terminal 2, the frozen policy:<pre>for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 \
    --server 127.0.0.1:8000 --model oft --raag-config frozen \
    --policy oft_frozen --tag 1 &amp;
done; wait</pre>and RAAG:<pre>for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 \
    --server 127.0.0.1:8000 --model oft --raag-config improved \
    --policy oft_improved --tag 1 &amp;
done; wait</pre></td></tr>
</table>

Each π0 and π0.5 row is the mean over several runs (π0: 4, π0.5: 7; the frozen rows likewise): their rates move by a few
points from run to run, so run each method more than once, under tags `1`, `2`, … OpenVLA-OFT repeats almost every
episode on one GPU type, so one run each. A stopped run is continued by the same command: episodes that are already
recorded are skipped. `--shard i/n` splits a suite over more clients. The harness's other options are in
[raag/envs/libero/README.md](../raag/envs/libero/README.md).

## SimplerEnv Bridge

Four WidowX tasks in SimplerEnv's visual-matching setting, 24 official configurations each. RAAG's memory: 37 successful
episodes of SpatialVLA, shared by both policies. One command plays both arms, the frozen policy and RAAG, from the same starts; one
policy takes about an hour on a 48 GB GPU.

Success rate (%), frozen policy → with RAAG; the average is over the four tasks:

| policy | Spoon | Carrot | Stack | Eggplant | **average** | reproduce |
|---|---|---|---|---|---|---|
| OpenVLA-7B | 0.0&nbsp;→&nbsp;**20.8** | 0.0&nbsp;→&nbsp;**50.0** | 0.0&nbsp;→&nbsp;**16.7** | 4.2&nbsp;→&nbsp;**75.0** | 1.0&nbsp;→&nbsp;**40.6** | `for task in spoon_cloth carrot_plate \`<br>`stack_cube eggplant_basket; do \`<br>`RAAG_DATASET=simpler_bridge \`<br>`RAAG_CONFIG=simpler/revised \`<br>`python -m scripts.eval_retrieval \`<br>`--scene simpler \`<br>`--policy simpler-openvla \`<br>`--memory-tag v1_svla \`<br>`--memory-cells $task \`<br>`--source official --only $task \`<br>`--n 24 --ne 1 \`<br>`--label openvla_$task; done` |
| SpatialVLA | 16.7&nbsp;→&nbsp;**29.2** | 25.0&nbsp;→&nbsp;**83.3** | 33.3&nbsp;→&nbsp;**37.5** | 95.8&nbsp;→&nbsp;**100.0** | 42.7&nbsp;→&nbsp;**62.5** | `for task in spoon_cloth carrot_plate \`<br>`stack_cube eggplant_basket; do \`<br>`RAAG_DATASET=simpler_bridge \`<br>`RAAG_CONFIG=simpler/revised \`<br>`python -m scripts.eval_retrieval \`<br>`--scene simpler \`<br>`--policy simpler-spatialvla \`<br>`--memory-tag v1_svla \`<br>`--memory-cells $task \`<br>`--source official --only $task \`<br>`--n 24 --ne 1 \`<br>`--label spatialvla_$task; done` |

## FailureBench

Starts from 856 states in which a frozen OpenVLA-OFT had failed (up to 64 of each condition): an object toppled or
flipped (*Appearance*), an object touching another (*Adjacent*), an object in an unusual position (*Position*). RAAG's
memory is that of ManiSkill3. One command plays both arms, the frozen policy and RAAG, from the same starts; one policy
takes about 8 hours on one 24 GB GPU, about 4 on a 48 GB GPU.

Success rate (%), frozen policy → with RAAG. **OOD** is computed as on ManiSkill3, over the groups of conditions (Vision,
Semantic, Execution); the columns *Position*, *Appearance* and *Adjacent* group the same episodes by the type of their
failure, so OOD is not their mean.

| policy | ID | Position | Appearance | Adjacent | **OOD** | reproduce |
|---|---|---|---|---|---|---|
| OpenVLA-OFT | 35.9&nbsp;→&nbsp;**59.4** | 14.9&nbsp;→&nbsp;**56.5** | 17.0&nbsp;→&nbsp;**64.4** | 33.4&nbsp;→&nbsp;**61.1** | 22.7&nbsp;→&nbsp;**58.3** | `RAAG_CONFIG=contact python -m \`<br>`scripts.eval_retrieval \`<br>`--source failure_bench \`<br>`--policy oft-base \`<br>`--memory-per-cell 1 --ne 4 \`<br>`--label main` |
| OpenVLA-OFT-GRPO | 62.2&nbsp;→&nbsp;**68.8** | 43.5&nbsp;→&nbsp;**64.9** | 43.9&nbsp;→&nbsp;**72.3** | 51.7&nbsp;→&nbsp;**60.5** | 45.7&nbsp;→&nbsp;**62.6** | `RAAG_CONFIG=contact python -m \`<br>`scripts.eval_retrieval \`<br>`--source failure_bench \`<br>`--policy oft-grpo \`<br>`--memory-per-cell 1 --ne 4 \`<br>`--label main` |
| OpenVLA-OFT-PPO | **84.3**&nbsp;→&nbsp;78.1 | 64.9&nbsp;→&nbsp;**73.4** | 65.5&nbsp;→&nbsp;**72.9** | 70.9&nbsp;→&nbsp;70.9 | 67.8&nbsp;→&nbsp;**70.7** | `RAAG_CONFIG=contact python -m \`<br>`scripts.eval_retrieval \`<br>`--source failure_bench \`<br>`--policy oft-ppo \`<br>`--memory-per-cell 1 --ne 4 \`<br>`--label main` |

## ManiSkill3

`PutOnPlateInScene25`: a robot arm puts the named object on the plate. Fresh starts, 64 episodes in each of the
in-distribution condition (*ID*) and 13 out-of-distribution ones: changed backgrounds and textures (*Vision*); other
objects, plates and instructions, several objects (*Semantic*); other positions and robot poses, an object moved during
the episode (*Execution*). RAAG's memory: 255 successful episodes, one per cell (a cell is one training object in one
training scene). One command plays both arms, the frozen policy and RAAG, from the same starts; one policy takes about 8
hours on one 24 GB GPU, about 4 on a 48 GB GPU.

Success rate (%), frozen policy → with RAAG:

| policy | ID | Vision | Semantic | Execution | **OOD** | reproduce |
|---|---|---|---|---|---|---|
| OpenVLA-OFT | 45.3&nbsp;→&nbsp;**75.0** | 40.6&nbsp;→&nbsp;**76.2** | 26.2&nbsp;→&nbsp;**69.7** | 20.8&nbsp;→&nbsp;**59.9** | 29.2&nbsp;→&nbsp;**68.6** | `RAAG_CONFIG=contact python -m \`<br>`scripts.eval_retrieval \`<br>`--source official \`<br>`--policy oft-base \`<br>`--memory-per-cell 1 --ne 4 \`<br>`--label main` |
| OpenVLA-OFT-GRPO | **90.9**&nbsp;→&nbsp;85.9 | 78.7&nbsp;→&nbsp;**84.7** | 57.1&nbsp;→&nbsp;**68.8** | 39.5&nbsp;→&nbsp;**62.5** | 58.4&nbsp;→&nbsp;**72.0** | `RAAG_CONFIG=contact python -m \`<br>`scripts.eval_retrieval \`<br>`--source official \`<br>`--policy oft-grpo \`<br>`--memory-per-cell 1 --ne 4 \`<br>`--label main` |
| OpenVLA-OFT-PPO | **96.4**&nbsp;→&nbsp;90.6 | 89.2&nbsp;→&nbsp;**92.8** | 69.4&nbsp;→&nbsp;**80.0** | 71.5&nbsp;→&nbsp;**74.0** | 76.7&nbsp;→&nbsp;**82.3** | `RAAG_CONFIG=contact python -m \`<br>`scripts.eval_retrieval \`<br>`--source official \`<br>`--policy oft-ppo \`<br>`--memory-per-cell 1 --ne 4 \`<br>`--label main` |

## SO-ARM101

The robot's results are reported, with the setup, in [REAL_ROBOT.md](REAL_ROBOT.md).

## From the records to the tables

When the commands above have ended, their records are in `outputs/runs/`. The commands of this section read them and print
the success rates; they need no GPU. An episode has two outcomes, the frozen policy's and RAAG's, and the rate of a
condition is the share of its episodes that succeed. A group of conditions (*Vision*, *Semantic*, *Execution*) is the mean
of its conditions, **OOD** the mean of the three groups, and *ID* the in-distribution condition alone.
[`raag/evaluation/aggregate.py`](../raag/evaluation/aggregate.py) holds this definition. A row still missing conditions or
shards is marked `[PARTIAL]`: do not quote it.

### LIBERO-Plus

The records of a run are `outputs/runs/libero/<policy>/<tag>/<suite>/episodes.shard*.jsonl`. The rates per kind of change and
over the 560 tasks, of several runs of one method, and their mean (`n`, the episodes of a run, is 560 when it has finished):

```bash
python -m analysis.table_libero cells plus pi05_improved/1 pi05_improved/2
```

### SimplerEnv Bridge

The records of a run are `outputs/runs/simpler_bridge/eval_official_<policy>_<label>_<task>.json`. The four tasks of one
policy, frozen and with RAAG, and their average:

```bash
python -m analysis.table_simpler --policy simpler-openvla --label openvla
```

### FailureBench and ManiSkill3

The records of a run are `outputs/runs/maniskill_25main/eval_<source>_<policy>_<label>.json` (with shards,
`..._shard<r>of<n>.json`). Every policy with records of that label, frozen and with RAAG, on both benchmarks (`--policies
oft-grpo` for one policy):

```bash
python -m analysis.table_baselines --arm main
```

The frozen policy's rate moves by a few points from run to run, so the frozen rates above are the mean over repeated runs
(16 for GRPO, 14 for PPO); OpenVLA-OFT's come from one run on a 24 GB GPU, since a second one repeated every outcome.
`--frozen-mean --list-runs` averages your own runs in the same way, over the labels that are
complete on both benchmarks. The ablations:

```bash
python -m analysis.table_ablation --label full --label look     # the OOD rates on FailureBench and ManiSkill3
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

The memory of a policy's own successes instead of the shared one, collected with the commands of
[MEMORY.md](MEMORY.md#maniskill3) (`--policy oft-grpo --tag v1_grpo`):

| policy | memory | ManiSkill3 OOD | FailureBench OOD | reproduce |
|---|---|---|---|---|
| OpenVLA-OFT-GRPO | shared, 255 episodes | 72.0 | 62.6 | the commands of the ManiSkill3 and FailureBench tables |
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

SAM 3 against GroundingDINO + SAM 2, and the fine-tuned SAM 3: the commands are in [DATA.md](DATA.md#sam-3-optional).
Recognizing the task's object and plate on the first frame of an episode:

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
| the rates differ from the tables by a few points | neither the simulators nor the policies repeat exactly: compare with repeated runs, on the same GPU type and with the same `--ne` (on `official` it decides which layouts are drawn) |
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
