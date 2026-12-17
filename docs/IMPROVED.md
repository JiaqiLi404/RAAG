# The improved version

To guide a grasp, both versions of RAAG recall where the gripper closed relative to the object in a successful
episode. If the object is in a different place now, that relationship still tells RAAG where to aim. The improved
version changes how RAAG steers the policy toward that target and when the policy takes over.

| What changes | Paper version | Improved version |
|---|---|---|
| **Approaching the target** | Depending on the policy, RAAG favors actions toward the target or picks the action sequence predicted to bring the gripper closest to it. | RAAG adjusts the direction of the policy's movement to bring the gripper closer to the target. |
| **When to steer** | RAAG weighs how likely the policy is to fail and how well the current position matches a past success. | Only the match matters. On ManiSkill3 and SimplerEnv, a closer match means a stronger nudge. On LIBERO-Plus, RAAG steers when the gripper strays from a remembered path. |
| **Switching between memory and policy** | On LIBERO-Plus, the policy decides when to close the gripper.<br>RAAG uses memory to guide the robot for the whole episode. | On LIBERO-Plus, if the gripper lingers near the target without making progress, RAAG opens or closes it to match the successful example.<br>On ManiSkill3 and SimplerEnv, if memory guidance ends before the task is done, the policy takes over and keeps trying with the steps left. |

The commands below run the paper version with the full memory bank. To run the improved version, follow the
[evaluation guide](RUN.md).

```bash
# ManiSkill3. For FailureBench, change --source official to --source failure_bench.
RAAG_CONFIG=guided python -m scripts.eval_retrieval --source official --policy oft-grpo --ne 4 --label paper

# SimplerEnv Bridge
for task in spoon_cloth carrot_plate stack_cube eggplant_basket; do
  RAAG_DATASET=simpler_bridge RAAG_CONFIG=simpler/rerank python -m scripts.eval_retrieval --scene simpler \
      --policy simpler-spatialvla --memory-tag v1_svla --memory-cells $task --source official --only $task \
      --n 24 --ne 1 --label paper_$task
done

# LIBERO-Plus. Start the π0.5 server and set PYTHONPATH in the client terminal as shown in RUN.md.
for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 --server 127.0.0.1:8000 \
      --model pi05 --raag-config paper --policy pi05_paper --tag 1 &
done; wait
```
