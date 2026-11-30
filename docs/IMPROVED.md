# The improved version

**In short.** The improved version keeps RAAG's idea — recall a successful gripper–object geometry and steer the policy
toward it — and makes it simpler and stronger.

| | Paper | Improved |
|---|---|---|
| **Guidance on the approach** | Discrete-token heads (OpenVLA-OFT): the action-token logits are biased toward the retrieved endpoint. Other policies: several action chunks are sampled and the one whose predicted end lands nearest the endpoint is kept. | The policy's own action chunk, its translation blended toward the endpoint with a short servo step. ManiSkill3 and SimplerEnv weight the blend by the retrieval confidence. On LIBERO-Plus the endpoint acts only while retrieval says the gripper is off the memories' path: it pulls a flow-matching policy's (π0, π0.5) own sample during denoising, and blends OpenVLA-OFT's chunk halfway toward it. |
| **Gate** | Policy risk × retrieval reliability. | The retrieval distance alone, no policy-risk term. ManiSkill3 and SimplerEnv lean the blend further toward the endpoint the closer the current state is to the retrieved memory; on LIBERO-Plus the endpoint acts only once the gripper has drifted off the memories' paths. |
| **Contact** | A memory-guided grasp: retrieved grasp plans voted together with policy samples (ManiSkill3, SimplerEnv); the guided policy's own actions (LIBERO-Plus). | **ManiSkill3:** a policy that already succeeds in most of the memory's cells makes the contact itself, taking turns with the memory-guided grasp on retries; a weaker policy leaves it to the memory-guided grasp. If the object was pushed on the way in, RAAG approaches it again instead of closing. **LIBERO-Plus:** when the gripper lingers near the memory's contact point without progress, or its grasp closes on nothing, RAAG performs the memory's grasp or release itself and retries a grasp that comes up empty. **SimplerEnv:** the memory-guided grasp. |
| **After RAAG's routine** | RAAG runs the whole episode. | ManiSkill3 and SimplerEnv: if RAAG's routine ends without success, the frozen policy acts for the rest of the same step budget. SimplerEnv also lets the memory's approach compete for a step when a blended step makes no headway far from the endpoint. |
| **Policy samples** | One (logit bias) or several per step of the approach (sampling). | One per step of the approach, four per round of the memory-guided grasp, eight per guided request on LIBERO-Plus. |

Both versions stay runnable. The commands of [RUN.md](RUN.md) run the improved one; the paper's reads the whole memory:

```bash
# FailureBench and ManiSkill3 (--source failure_bench, --source official)
RAAG_CONFIG=guided python -m scripts.eval_retrieval --source official --policy oft-grpo --ne 4 --label paper

# SimplerEnv Bridge
for task in spoon_cloth carrot_plate stack_cube eggplant_basket; do
  RAAG_DATASET=simpler_bridge RAAG_CONFIG=simpler/rerank python -m scripts.eval_retrieval --scene simpler \
      --policy simpler-spatialvla --memory-tag v1_svla --memory-cells $task --source official --only $task \
      --n 24 --ne 1 --label paper_$task
done

# LIBERO-Plus, with the server and the PYTHONPATH of RUN.md
for s in spatial object goal 10; do
  python -m scripts.eval_libero --suite ${s}_plus --plus-per 2 --n-init 1 --server 127.0.0.1:8000 \
      --model pi05 --raag-config paper --policy pi05_paper --tag 1 &
done; wait
```
