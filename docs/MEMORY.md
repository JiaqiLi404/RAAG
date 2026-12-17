# Memory collection

> A memory bank stores successful episodes. RAAG uses them to recall where the gripper was relative to the object when
> it grasped or released it.
>
> **If you already have a memory bank, you can go straight to [evaluation](RUN.md).**

To collect and test your own bank, run the commands for your benchmark from the repository root. Use the same
gripper and object measurements during collection and evaluation.

The table shows the banks used in our evaluations. Your runs may produce different successful episodes.

| Benchmark | Collected with | Successful episodes |
|---|---|---|
| ManiSkill3 and FailureBench | OpenVLA-OFT-PPO | 750 across 255 object–scene pairs |
| SimplerEnv Bridge | SpatialVLA | 37 across four tasks |
| LIBERO-Plus | π0.5 on the original LIBERO tasks | 604 across four suites |
| SO-ARM101 | Robot demonstrations | 49 for the black plate and 19 for the white-plate carrot task |

## ManiSkill3

**Collect.** The PPO policy tries each training object in each training scene. The collector keeps up to three successes
per pair. Each kept episode has one physical grasp followed by a release.

```bash
source requirements/activate.sh maniskill
python -m scripts.collect_memory --policy oft-ppo --tag mine
python -m raag.memory.check_phases --tag mine
```

The bank is in `outputs/memory/maniskill_25main/mine/train/`. The last command prints the sample count and flags
videos to inspect. Rerunning the collector with `--tag mine` skips successes it already saved.

**Test it.** Pass the same tag to the evaluator. As in the published evaluation, this reads one success per object–scene pair.

```bash
RAAG_CONFIG=contact python -m scripts.eval_retrieval --source official --policy oft-ppo \
    --memory-tag mine --memory-per-cell 1 --only VisionImage --n 2 --ne 2 --label try_mine
```

FailureBench uses the same bank. Pass `--memory-tag mine` to the [FailureBench evaluation](RUN.md#failurebench).

## SimplerEnv Bridge

**Collect.** Run SpatialVLA once per task. All four tasks write to the same bank, `my_svla`. Some tasks end as soon
as the robot succeeds, so the collector accepts those episodes even if the gripper has yet to open.

```bash
source requirements/activate.sh simpler
for task in widowx_carrot_on_plate widowx_spoon_on_towel widowx_stack_cube widowx_put_eggplant_in_basket; do
  RAAG_DATASET=simpler_bridge python -m scripts.collect_memory --scene simpler --env-id "$task" \
      --policy simpler-spatialvla --tag my_svla --n-per-cell 3 --max-steps 120 --accept-terminal-success
done
```

**Test it.** A task with saved successes has a folder for each successful layout under
`outputs/memory/simpler_bridge/my_svla/train/`. For example, folders starting with `eggplant_basket` belong to the
eggplant task. Use that name to select both the task and its memories.

```bash
RAAG_DATASET=simpler_bridge RAAG_CONFIG=simpler/revised python -m scripts.eval_retrieval \
    --scene simpler --policy simpler-spatialvla --source official --only eggplant_basket \
    --memory-tag my_svla --memory-cells eggplant_basket --n 2 --ne 1 --label mine_eggplant_basket
```

## LIBERO-Plus

**1. Start the policy server.** In terminal 1, run the [π0.5 server command](RUN.md#libero-plus) and leave it running.
You will collect episodes on the original LIBERO tasks. All three policies can use the resulting bank on LIBERO-Plus.

**2. Record and build the bank in terminal 2.** The loop records the first 30 starting states of each task.
The builder keeps the successful episodes and writes one file per suite.

```bash
source requirements/activate.sh libero-plus
export PYTHONPATH=third_party/pyoverlay_mujoco332:third_party/pyoverlay_plus:$PWD
for suite in spatial object goal 10; do
  python -m scripts.eval_libero --suite "$suite" --tag my_record --n-init 30 --model pi05 \
      --server 127.0.0.1:8000 --raag-opts pplan=1+calib=exact --raag-record outputs/memory/libero/my_record
done
python -m raag.envs.libero.bank.build build \
    --record outputs/memory/libero/my_record --out outputs/memory/libero/mine
```

Look for `raag_bank_spatial.npz`, `raag_bank_object.npz`, `raag_bank_goal.npz` and `raag_bank_10.npz` in
`outputs/memory/libero/mine/`. To resume a recording, reuse its tag and recording folder.

**3. Test it in terminal 2.** Run one LIBERO-Plus task using the bank you just built.

```bash
python -m scripts.eval_libero --suite spatial_plus --tasks 0 --n-init 1 --model pi05 \
    --server 127.0.0.1:8000 --raag-config improved --raag-bank outputs/memory/libero/mine \
    --policy pi05_improved --tag mine_test
```

For the [full LIBERO-Plus evaluation](RUN.md#libero-plus), pass the same `--raag-bank` folder to the frozen and
improved runs and choose a new result tag. Our runs used `p1` for spatial and object (170 and 152 successes) and
`p2` for goal and long (46 and 236).

## SO-ARM101

The real robot uses recorded demonstrations. Follow the [SO-ARM101 memory instructions](REAL_ROBOT.md#6-build-the-memory)
to track the object and plate with SAM 3 and build the bank.
