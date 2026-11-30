# Memory collection

> **Already downloaded our memories?** Skip this page. `bash requirements/download.sh memories libero-plus` (or `simpler`,
> `maniskill`) downloads them ([DATA.md](DATA.md#memories)).

A memory is a set of a frozen policy's successful episodes, stored per frame as relations: the gripper's pose relative
to the object and the receptacle, the object's footprint, orientation and elongation, its masks and crop embeddings.
Nothing is trained on it. The memory and the live query must be measured the same way, so a change to how a quantity is
measured means collecting again. A new collection draws other episodes: compare it with our numbers on the downloaded
memories.

| benchmark | collected with | successes | folder |
|---|---|---|---|
| LIBERO-Plus | π0.5 on the unperturbed tasks | 604 | `outputs/memory/libero/p1`, `p2` |
| SimplerEnv Bridge | SpatialVLA | 37 | `outputs/memory/simpler_bridge/v1_svla` |
| ManiSkill3 (also FailureBench) | OpenVLA-OFT-PPO | 750, up to three per object–scene cell (the evaluation reads the first of each: 255) | `outputs/memory/maniskill_25main/v1` |
| SO-ARM101 | its demonstrations ([REAL_ROBOT.md](REAL_ROBOT.md#6-build-the-memory)) | 49 (black plate), 19 (white-plate carrot) | `real_robot/outputs/memory_bank/v1`, `carrot30_v1` |

## LIBERO-Plus

π0.5's episodes on each suite's unperturbed tasks, from their official initial states 0–29, are recorded through RAAG's
client (the π0.5 server and the client environment of [RUN.md](RUN.md#libero-plus)); the successes make a bank per
suite:

```bash
source requirements/activate.sh libero-plus
export PYTHONPATH=third_party/pyoverlay_mujoco332:third_party/pyoverlay_plus:$PWD
for suite in spatial object goal 10; do
  python -m scripts.eval_libero --suite $suite --tag rec --n-init 30 --model pi05 --server 127.0.0.1:8000 \
      --raag-opts pplan=1+calib=exact --raag-record outputs/memory/libero/record
done
python -m raag.envs.libero.bank.build build --record outputs/memory/libero/record --out outputs/memory/libero/v1
```

Our banks keep 170, 152, 46 and 236 successes (spatial, object, goal, long). The evaluation reads `p1` for spatial and
object and `p2` for goal and long (`config/libero/*.yaml`); `--raag-bank <folder>` points a run at another memory.
`bank.build subset` and `bank.build merge` cut a bank down and add another recording;
`raag/envs/libero/README.md` has the bank tools in full.

## SimplerEnv Bridge

```bash
source requirements/activate.sh simpler
for task in widowx_carrot_on_plate widowx_spoon_on_towel widowx_stack_cube widowx_put_eggplant_in_basket; do
  RAAG_DATASET=simpler_bridge python -m scripts.collect_memory --scene simpler --env-id $task \
      --policy simpler-spatialvla --tag my_svla --n-per-cell 3 --accept-terminal-success
done
```

## ManiSkill3

```bash
source requirements/activate.sh maniskill
python -m scripts.collect_memory --policy oft-ppo --tag mine      # roll out, keep the clean successes
python -m raag.memory.check_phases --tag mine                     # flag samples with an anomalous phase structure
```

The downloaded memory is in `v1`: collect into a folder of your own, as here, and evaluate on it with
`--memory-tag mine`. A success is kept when the task succeeded with one physical grasp and the gripper then opened. The
evaluation reads one per object–scene cell (`--memory-per-cell 1`); its out-of-distribution conditions use objects, scenes
and instructions the memory never saw.

## SO-ARM101

The robot's memory is built from its demonstrations, with SAM 3 tracking the object and the plate:
[REAL_ROBOT.md](REAL_ROBOT.md#6-build-the-memory).
