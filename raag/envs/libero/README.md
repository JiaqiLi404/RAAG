# The LIBERO harness

LIBERO clients send observations to a server that runs the frozen policy. RAAG wraps the client, so both evaluations
use the same episodes, seeds and policy server. The [LIBERO-Plus evaluation guide](../../../docs/RUN.md#libero-plus)
shows how to start the server and run `python -m scripts.eval_libero`. The module map is in `raag/envs/libero/__init__.py`.

## The protocol

- **Episodes**: per (task, official init state) one closed-loop rollout: `env.reset()` (placement reseeded on
  `RandomizationError`), the official init state with the controller's posture target left as the reset set it, then
  10 settle steps of the dummy action (`tasks.reset_official`). Every task's official init states 0-49 are run
  (`--n-init 50`).
- **Step limits**: spatial 220, object 280, goal 300, 10 520. An episode runs to `--extend` times the limit (default
  1.5); `success_official` is success within the limit itself, the number reported.
- **Observations**: both 256 px cameras turned half round and the 8-d state (eef position, axis-angle, gripper qpos),
  as openpi's LIBERO client sends them; the server resizes with padding to 224. The client replans every `--replan`
  actions (5; OpenVLA-OFT: 8).
- **Seeds** depend only on the episode, never on the process, shard or order: placement
  `stable_int("std", suite, task)`, reset `stable_int("fb-reset", suite, task, init)`, the policy's sampling noise
  `stable_int("fb-policy", suite, task, init)` (each request's noise seed is made from it and the request's number);
  `env.seed(7)`.
- **MuJoCo 3.3.2** for simulation and rendering; another version is refused (`sim.check_mujoco`).
- **LIBERO-Plus**: suites `<suite>_plus`, one episode a task (`--n-init 1`); the test set is `--plus-per 2`, the first
  2 tasks of every (kind of perturbation x original task) cell in a fixed order, 560 tasks over the four suites. The
  instruction is the task's language as its package gives it.
- **RAAG's memory** is one set of successful episodes on the unperturbed tasks' init states 0-29, shared by the three
  policies.

## The methods

Each method is a configuration in `config/libero/<name>.yaml`: its `--raag-opts`, the openpi server's guidance
(`GUIDE_N`, `GUIDE_STEP`), its bank per suite and per-policy settings. `scripts.eval_libero --raag-config <name>
--model <pi05|pi0|oft>` runs one.

| configuration | what it runs | `--raag-opts` |
|---|---|---|
| `frozen` | the frozen policy through RAAG's request (the gate never opens) | `gate=9+n=1+lockd=0.12+calib=exact+ownmem=1+langgt=1` |
| `paper` | the paper's sampling-based reranking: the policy's chunk and 2 seeded draws, the gate at 0.2, the candidate whose predicted relation lands nearest the memory's endpoint | `n=3+gate=0.2+sel=rel+lockd=0.12+calib=exact+ownmem=1+langgt=1` |
| `improved` | the frozen policy's chunk pulled toward the memory's endpoint in the server's sampling where the hand is off the memories' way (c_ret low), and the memory's contact | `frozen`'s + `pull=1+pullgate=0.7+mcontact=80+mevent=1+mcheck=1+mfast=1+mreplay=1+mzoner=0.3+mrel=100+pplan=1+dmed=1+trace=1` |

Per policy, `improved` adds: OpenVLA-OFT `fusew=0.5` (its deterministic chunk blended toward the endpoint, no server guidance) and
`--replan 8`; pi0 nothing. The pull needs the openpi server flags `--guide-n 8 --guide-step 0.5`.
For SAM 3 perception, start the segmentation server in its environment:

```bash
source requirements/activate.sh sam3
python -m raag.envs.libero.serving.sam3_id_server --model models/sam3_finetuned --dino models/dinov2-small --port 18700
```

SAM 3 identifies the target on the first
frame with the help of DINOv2 appearance matches. Subsequent frames follow the selected simulator instance mask.
Every option and its default: `DEFAULTS` and the module docstring of `client/raag.py`.

To use the released SAM 3 memory with the client, run `bash requirements/download.sh memories libero-sam3`.
Set `RAAG_LOOKS=$PWD/outputs/memory/libero/sam3looks.pkl`, point `RAAG_SAM3_URL` at the SAM 3 server's
`/segment` endpoint (start the server with `--dino`), and pass `--raag-bank outputs/memory/libero/sam3look`
and `--raag-opts seg=sam3look+lookguard=1` to `scripts.eval_libero`. For camera self-calibration, download the
robot anchors with `bash requirements/download.sh memories calibration`.

## Building RAAG's memory

```bash
# 1. frozen pi0.5 through RAAG's request, nothing guided (its server running), per suite: every episode's hand,
#    targets, embeddings and actions recorded (pplan=1: a task with other predicates too has its moves as targets;
#    calib=exact, since the default calib=auto needs a camera file beside a bank that does not exist yet); inits 0-29.
#    pi0 and OpenVLA-OFT use pi0.5's memory.
python -m scripts.eval_libero --suite spatial --tag rec --n-init 30 --model pi05 --raag-opts pplan=1+calib=exact \
    --raag-record outputs/memory/libero/record
# 2. a bank per suite: the segments of the successful episodes of inits 0-29, the gate's taus
python -m raag.envs.libero.bank.build build --record outputs/memory/libero/record --out outputs/memory/libero/v1
# 3. the memory sizes (p1: spatial 170, object 152, goal 40 successful episodes); p2 adds the tasks with other
#    predicates from a bank of their own recording with pplan=1 (goal: 6 episodes; 10: 88, 236 in all)
python -m raag.envs.libero.bank.build subset --bank outputs/memory/libero/v1 --out outputs/memory/libero/p1 \
    --suite spatial --episodes 170
python -m raag.envs.libero.bank.build merge --base outputs/memory/libero/p1 --add outputs/memory/libero/rec_p2 \
    --suite goal --episodes 6 --out outputs/memory/libero/p2
# 4. the side files of calib=auto / stale_pose: the nominal front cameras beside every bank, the robot's parts as anchors
python -m raag.envs.libero.bank.cameras nominal --out outputs/memory/libero/p1
python -m raag.envs.libero.bank.cameras anchors --record outputs/memory/libero/record --out outputs/memory/libero/robot_anchors.npz
# SAM 3 perception (a SAM 3 server running, RAAG_SAM3_URL): bank.sam3 cands -> looks (sam3looks.pkl, seg=sam3look);
# bank.sam3 relabel --relabel <dir> writes a copy of the record under SAM 3's choices, for bank.build build
```

The configurations' banks (`banks:` in `config/libero/*.yaml`) sit in `outputs/memory/libero/`: spatial and object `p1`,
goal and 10 `p2`, each with its `raag_nominal_cams.npz`; `sam3look` for the SAM 3 arm; beside them the recordings,
`sam3looks.pkl` and `robot_anchors.npz`. A run that names its own `--raag-bank` keeps it.

## Running

Follow the evaluation guide to [start the policy server and connect a simulator client](../../../docs/RUN.md#libero-plus).
Several clients can share one server. For PyTorch checkpoints, put the clean openpi checkout first on the server's Python path.

## Results

`outputs/runs/libero/<policy>/<tag>/<suite>/episodes.shard<i>of<n>.jsonl` (`--video`: `videos/`
beside it), one JSON row per episode: `scene` (`task<t>_i<k>_nominal`), `success_official`, `success_extended`,
`steps`, `limit`, `progress` (the goal predicates over time), `plus` (LIBERO-Plus: name, kind, level, original
task), `raag` (RAAG's episode summary: requests, gate openings, pulls, the memory's contacts, which thing was lifted
first, ...). An episode recorded by any shard is skipped, so a stopped run resumes with any shard count.

## Paths

The default paths in `raag/paths.py` point inside this checkout. Use `RAAG_<KEY>` to override a path. By default the
memory lives in `outputs/memory/libero` and runs in `outputs/runs/libero`. Both use the `OUTPUTS` root.

`LIBERO_RECOVERY_ROOT` points to `liulin815/LIBERO-Recovery` at `8c175c7`, where `LIBERO/` is the package.
`LIBERO_PLUS_ROOT` points to `sylvestf/LIBERO-plus` at `4976dc3`. Follow the data guide to
[install the LIBERO-Plus scene assets](../../../docs/DATA.md#libero-plus).

The other path keys are `LIBERO_DATASETS`, `MUJOCO332_OVERLAY` (a `--target` folder containing only MuJoCo 3.3.2),
`OPENPI_DATA_HOME`, `PI05_LIBERO_CKPT`, `PI0_LIBERO_CKPT` and `OFT_LIBERO_CKPT`. The PyTorch checkpoints are
served with `third_party/openpi_clean` (openpi @15a9616) and `third_party/pyoverlay_openpi_torch` (transformers
4.53.2, datasets 3.6.0) first on the path.

## Environment variables

| variable | read by | meaning |
|---|---|---|
| `RAAG_<KEY>` | `raag.paths` | one path key overridden |
| `RAAG_MUJOCO_ANY=1` | `sim` | run on a MuJoCo other than 3.3.2 anyway |
| `RAAG_SAM3_URL` | `client.sam3` (the client, `bank.sam3`) | SAM 3 server (default `http://127.0.0.1:18700/segment`) |
| `RAAG_LOOKS` | `client.raag`, `bank.sam3 relabel --seg sam3look` | the memory's looks, `sam3looks.pkl` |
| `RAAG_COMPILE` | `serving.openpi_server` | `torch.compile` mode of RAAG's batched pass (e.g. `max-autotune-no-cudagraphs`) |
| `OPENPI_DATA_HOME` | openpi (default set by `serving.openpi_server` from the key) | openpi's tokenizer cache |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | JAX (set from `--mem-fraction`) | the server's GPU share, should openpi start JAX |
| `LIBERO_CONFIG_PATH`, `MUJOCO_GL`, `PYOPENGL_PLATFORM`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` | set by `sim.setup_libero` | LIBERO's config; EGL; LIBERO-Plus's init files |
