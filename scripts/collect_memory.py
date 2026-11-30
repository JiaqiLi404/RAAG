"""Memory collection: roll out the frozen policy and keep its successes as the relational memory bank.

--scene selects the SceneAdapter (raag.envs; default ManiSkill PutOnPlate25). On SIMPLER one run is one task
(--env-id); the four tasks share one bank with task-prefixed cells:

  python -m scripts.collect_memory --split train --tag v2 --max-cells 2 --n-per-cell 2 --n-pos 6
  RAAG_DATASET=simpler_bridge python -m scripts.collect_memory --scene simpler \
      --env-id widowx_carrot_on_plate --policy simpler-spatialvla --tag v1_svla --n-per-cell 3
"""
from __future__ import annotations

import argparse

from raag import paths
from raag.envs import SCENE_NAMES, make_scene
from raag.memory.collect import collect
from raag.policies import make_policy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="maniskill", choices=list(SCENE_NAMES))
    ap.add_argument("--env-id", default=None, help="scene env id override (SIMPLER: one task per run)")
    ap.add_argument("--policy", default="oft-ppo")
    ap.add_argument("--split", default="train")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--n-per-cell", type=int, default=3)
    ap.add_argument("--n-pos", type=int, default=10)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default=None,
                    help="r/n: this worker collects cells r::n (run n workers with r=0..n-1 for multi-GPU)")
    ap.add_argument("--accept-terminal-success", action="store_true",
                    help="accept success WITHOUT observed release when the success itself terminated the "
                         "env (SIMPLER stack-type envs end on success while the object is still gripped)")
    ap.add_argument("--num-envs", type=int, default=1,
                    help=">1 = vectorized GPU-sim wave collection (needs sim/render backend gpu)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_root = args.out or paths.memory_root()   # dataset from RAAG_DATASET (see raag.paths)
    scene_kw = {"num_envs": args.num_envs}
    if args.env_id:
        scene_kw["env_id"] = args.env_id
    scene = make_scene(args.scene, **scene_kw)
    policy = make_policy(args.policy, temperature=args.temperature)
    collect(scene, policy, split=args.split, tag=args.tag, n_per_cell=args.n_per_cell, n_pos=args.n_pos,
            max_cells=args.max_cells, max_steps=args.max_steps,
            seed=args.seed, out_root=out_root, fps=args.fps, shard=args.shard,
            accept_terminal_success=args.accept_terminal_success)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
