# Data

RAAG reads three kinds of files: [models](#models), [datasets](#datasets) and [memories](#memories). After
[INSTALL.md](INSTALL.md), get each of them in one of two ways:

1. **Our script downloads it** into its default folder.
2. **You download it yourself, or already have it.** Then [set its path](#files-you-already-have).

## Download with the script

```bash
bash requirements/download.sh all            # everything for all the benchmarks
bash requirements/download.sh libero-plus    # everything for one: libero-plus, simpler, or maniskill (and FailureBench)
bash requirements/download.sh models         # one kind of file: models, datasets or memories
bash requirements/download.sh list           # no download: every file with its path, found or missing
```

The sections below name the single models, datasets and memories that you can download one by one. A file that is
already in its folder is left as it is.

## Files you already have

The defaults in [`raag/paths.py`](../raag/paths.py) are relative to the checkout. To use an existing copy,
set `RAAG_` followed by its path key in the shell that runs the download script or the evaluation. For example:

```bash
export RAAG_OPENVLA_7B="$HOME/models/openvla-7b"
```

These paths can be replaced by your own copies:

| files | path key | default folder |
|---|---|---|
| models | one for each model: the *path key* column of the tables in [Models](#models) | `models/`, one folder per model |
| LIBERO-Plus: its code and assets | `LIBERO_PLUS_ROOT` | `third_party/LIBERO-plus` |
| the original LIBERO: its code | `LIBERO_RECOVERY_ROOT` | `third_party/LIBERO-Recovery` |
| FailureBench | `FAILURE_BENCH` | `outputs/data/FailureBench` |
| ManiSkill3's assets | none: the environment variable `MS_ASSET_DIR` | `~/.maniskill` |
| memories, and the results of the runs | `OUTPUTS` | `outputs` |

## Models

The tables below list every model with its **name** (for the script) and its **path key** (for a copy of your own). Get
each model in one of two ways:

- **With the script.** It takes the names in the tables, or a benchmark for all of its models:

  ```bash
  bash requirements/download.sh models oft-base oft-ppo    # these two models
  bash requirements/download.sh models libero-plus         # LIBERO-Plus: pi05, pi0, oft-libero
  bash requirements/download.sh models simpler             # SimplerEnv Bridge: openvla, spatialvla, dinov2
  bash requirements/download.sh models maniskill           # FailureBench and ManiSkill3: oft-base, oft-grpo, oft-ppo
  ```

- **Yourself**, from the page linked in the table (`hf` is in every environment of [INSTALL.md](INSTALL.md)). In the
  default folder there is nothing to set; in another folder, set the model's path key to it
  ([above](#files-you-already-have)). For example OpenVLA-7B:

  ```bash
  hf download openvla/openvla-7b --local-dir models/openvla-7b          # the default folder
  hf download openvla/openvla-7b --local-dir "$RAAG_OPENVLA_7B"    # another one: set OPENVLA_7B to it
  ```

### OpenVLA-OFT, OpenVLA-7B, SpatialVLA, DINOv2

Ready after the download. The default folder is `models/` and the name of the Hugging Face repository.

| model | benchmark | name | Hugging Face repository | size | path key |
|---|---|---|---|---|---|
| OpenVLA-OFT | ManiSkill3, FailureBench | `oft-base` | [`RLinf/RLinf-OpenVLAOFT-ManiSkill-Base-Main`](https://huggingface.co/RLinf/RLinf-OpenVLAOFT-ManiSkill-Base-Main) | 15.1&nbsp;GB | `OFT_BASE_MAIN` |
| and its LoRA | ManiSkill3, FailureBench | `oft-base` | [`RLinf/RLinf-OpenVLAOFT-ManiSkill-Base-Lora`](https://huggingface.co/RLinf/RLinf-OpenVLAOFT-ManiSkill-Base-Lora) | 0.5&nbsp;GB | `OFT_BASE_LORA` |
| OpenVLA-OFT-GRPO | ManiSkill3, FailureBench | `oft-grpo` | [`RLinf/RLinf-OpenVLAOFT-GRPO-ManiSkill3-25ood`](https://huggingface.co/RLinf/RLinf-OpenVLAOFT-GRPO-ManiSkill3-25ood) | 15.1&nbsp;GB | `OFT_GRPO` |
| OpenVLA-OFT-PPO | ManiSkill3, FailureBench | `oft-ppo` | [`RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood`](https://huggingface.co/RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood) | 15.1&nbsp;GB | `OFT_PPO` |
| OpenVLA-OFT | LIBERO-Plus | `oft-libero` | [`moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10`](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10) | 15.9&nbsp;GB | `OFT_LIBERO_CKPT` |
| OpenVLA-7B | SimplerEnv Bridge | `openvla` | [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b) | 15.1&nbsp;GB | `OPENVLA_7B` |
| SpatialVLA | SimplerEnv Bridge | `spatialvla` | [`IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge`](https://huggingface.co/IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge) | 8.1&nbsp;GB | `SPATIALVLA_BRIDGE` |
| DINOv2 (RAAG's crop encoder) | SimplerEnv Bridge | `dinov2` | [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) | 0.2&nbsp;GB | `DINOV2_SMALL` |

- OpenVLA-OFT's own code rewrites a few files in the folder of `oft-libero` when the LIBERO server loads it, so give it a
  copy that it may write to.
- Two comparisons download models of their own at their first run: RT-Cache (CLIP) and the segmentation study
  (GroundingDINO, SAM 2).

### π0 and π0.5

For LIBERO-Plus. openpi publishes them as JAX checkpoints, and RAAG reads them converted to PyTorch: a folder with
`model.safetensors` and `assets/physical-intelligence/libero/norm_stats.json`. The path key names this converted folder.

| model | name | JAX checkpoint | converted | path key | default folder |
|---|---|---|---|---|---|
| π0.5 | `pi05` | `gs://openpi-assets/checkpoints/pi05_libero` (12.4&nbsp;GB) | 7.2&nbsp;GB | `PI05_LIBERO_CKPT` | `models/pi05_libero_pytorch` |
| π0 | `pi0` | `gs://openpi-assets/checkpoints/pi0_libero` (12.0&nbsp;GB) | 7.0&nbsp;GB | `PI0_LIBERO_CKPT` | `models/pi0_libero_pytorch` |
| openpi's tokenizer | comes with both | [`RLinf/openpi_tokenizer`](https://huggingface.co/RLinf/openpi_tokenizer) | | `OPENPI_DATA_HOME` | `models/.openpi` |

The script does all of it: it takes the JAX checkpoint from openpi's cache (`~/.cache/openpi`) or downloads it, converts
it on the CPU with up to 45 GB of RAM, adds its normalization statistics, and deletes the downloaded JAX checkpoint.

```bash
bash requirements/download.sh models pi05 pi0
```

Yourself, from a JAX checkpoint that you already have or that you download (`gsutil` is in this environment). For π0, no
folder in the path may have `pi05` in its name, since openpi's script then takes it for π0.5:

```bash
source requirements/activate.sh libero-plus
name=pi05_libero                                  # or pi0_libero
jax="$HOME/models/$name"                            # the folder of the JAX checkpoint
mkdir -p $jax && gsutil -m cp -r "gs://openpi-assets/checkpoints/$name/*" $jax/    # only if you do not have it
PYTHONPATH=third_party/pyoverlay_openpi_torch:third_party/openpi_clean/src:third_party/openpi_clean/packages/openpi-client/src \
  JAX_PLATFORMS=cpu python third_party/openpi_clean/examples/convert_jax_model_to_pytorch.py --config_name $name \
  --checkpoint_dir $jax --output_path models/${name}_pytorch --precision bfloat16
cp -r $jax/assets models/${name}_pytorch/         # the normalization statistics
hf download RLinf/openpi_tokenizer --local-dir models/.openpi
```

### SAM 3 (optional)

For predicted object masks and the segmentation study, in an environment of its own.

| model | name | Hugging Face repository | size | path key | default folder |
|---|---|---|---|---|---|
| SAM 3 | `sam3` | [`facebook/sam3`](https://huggingface.co/facebook/sam3), gated: request access on its page | 6.9&nbsp;GB | `SAM3` | `models/sam3` |
| SAM 3, fine-tuned by us | `sam3-finetuned` | [RAAG fine-tuned SAM 3](https://huggingface.co/skylake404/RAAG/tree/main/models/sam3_finetuned) | 3.4&nbsp;GB | `SAM3_FT` | `models/sam3_finetuned` |

```bash
bash requirements/setup.sh sam3                          # its environment; source requirements/activate.sh sam3
bash requirements/download.sh login                      # your Hugging Face token (SAM 3 is gated)
bash requirements/download.sh models sam3 sam3-finetuned
hf download facebook/sam3 --local-dir models/sam3        # or yourself, after the login
```

<details>
<summary>Fine-tuning SAM 3</summary>

The released checkpoint starts from Meta's pretrained SAM 3. Its detector was fine-tuned on frames from 1,081 trajectories:
444 from LIBERO (Spatial, Object, Goal and Long), 575 from ManiSkill3 and 62 from SimplerEnv Bridge. The vision and text
encoders stayed frozen. The run lasted 3,000 steps with batch size 8. Validation on 58 separate trajectories selected
the step-500 checkpoint. Another 314 trajectories were held out for testing.
The [model card](https://huggingface.co/skylake404/RAAG/blob/main/models/sam3_finetuned/README.md) gives the training split and settings.

```bash
source requirements/activate.sh sam3
RAAG_OUTPUTS="$PWD/outputs" bash requirements/download.sh memories maniskill simpler sam3-episodes
python -m real_robot.perception.finetune_sam3 --outputs outputs --sam3 models/sam3 \
    --exclude outputs/training/sam3/evaluation_frames.jsonl --out outputs/sam3/finetune/run1 \
    --steps 3000 --batch 8 --lr 2e-5 --val-every 500 --seed 0
# Optional segmentation comparison on held-out frames
python -m real_robot.perception.compare_segmenters --outputs outputs --sam3 models/sam3 --out outputs/sam3/compare/run1
python -m analysis.seg_eval_finetuned --outputs outputs --run outputs/sam3/compare/run1 \
    --sam3 outputs/sam3/finetune/run1/snapshot --out outputs/sam3/finetune/run1/eval
```

</details>

## Datasets

The script takes their names `libero-plus`, `failurebench` and `maniskill`; without a name it downloads all three:

```bash
bash requirements/download.sh datasets                  # all three
bash requirements/download.sh datasets failurebench     # one of them
```

### LIBERO-Plus

The assets, from [`Sylvest/LIBERO-plus`](https://huggingface.co/datasets/Sylvest/LIBERO-plus): a 6.4 GB archive,
unpacked and linked into the code. The tasks and the initial states come with the code (`third_party/LIBERO-plus`), and
so does the original LIBERO (`third_party/LIBERO-Recovery`); LIBERO's demonstrations are not needed.

```bash
bash requirements/download.sh datasets libero-plus    # unpacks the 3.5 GB that the tasks use, deletes the archive
# yourself, all 9 GB
source requirements/activate.sh libero-plus
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir data/LIBERO-plus
python -m zipfile -e data/LIBERO-plus/assets.zip data/LIBERO-plus/unpacked
ln -sfn "$(find "$PWD/data/LIBERO-plus/unpacked" -type d -name assets | head -n1)" third_party/LIBERO-plus/libero/libero/assets
```

If you already have some of it:

- the assets: link your folder to the place that the code reads,
  `ln -sfn "$HOME/LIBERO-plus/assets" third_party/LIBERO-plus/libero/libero/assets`
- all of LIBERO-Plus: set its path key, `LIBERO_PLUS_ROOT`, before `setup.sh libero-plus`. Your copy needs the commit of
  our numbers and our patch: `git checkout 4976dc3`, then `git apply <RAAG>/requirements/patches/libero_plus.patch`
- the original LIBERO: set `LIBERO_RECOVERY_ROOT` to the folder that holds `LIBERO/`.

### SimplerEnv Bridge

Nothing to download: the scenes and the objects come with the code (`third_party/SimplerEnv-OpenVLA`).

### FailureBench

ManiSkill3 starts from 1,515 states in which the frozen OpenVLA-OFT had failed, each a `*.pt` with a replay video
(0.35 GB, [`skylake404/FailureBench`](https://huggingface.co/datasets/skylake404/FailureBench)). The path key is `FAILURE_BENCH`, the default folder
`outputs/data/FailureBench`.

```bash
bash requirements/download.sh datasets failurebench
# yourself
hf download skylake404/FailureBench --repo-type dataset --local-dir outputs/data/FailureBench
```

The states are of three types:

<p align="center">
  <img src="assets/failure_bench.jpg" width="80%" alt="FailureBench start states: a toppled object, an object touching another, an object in an unusual position">
</p>

<p align="center"><em>
(a) Appearance change: the object toppled or flipped. (b) Adjacent object: touching or right next to another object.
(c) Unusual position: far from the object's usual place, or in a pose that is hard to grasp.
</em></p>

Our numbers are on these states. A collection of your own draws other failures, here up to 8 per object in each of the
14 conditions; point `FAILURE_BENCH` at it to evaluate on it (only a collection of `--policy oft-base` can be evaluated):

```bash
source requirements/activate.sh maniskill
python -m scripts.collect_failures --policy oft-base --per-object 8 --temperature 0.8 --out outputs/data/my_failures
```

### ManiSkill3

The scene and the robot (0.2 GB), from ManiSkill3's own downloads, into `~/.maniskill/data`. The tasks and their objects
come with the code.

```bash
bash requirements/download.sh datasets maniskill
# yourself
source requirements/activate.sh maniskill
python -m mani_skill.utils.download_asset bridge_v2_real2sim
python -m mani_skill.utils.download_asset widowx250s
```

If the assets are already in `$HOME/maniskill/data`, set `export MS_ASSET_DIR="$HOME/maniskill"` (ManiSkill's own
variable, without `RAAG_`).

## Memories

Our successful episodes are available in the [RAAG memory banks](https://huggingface.co/skylake404/RAAG/tree/main/memories). [MEMORY.md](MEMORY.md) describes how to collect new ones. They are in
`outputs/memory/`; with another path in `OUTPUTS` (the path key), in that folder's `memory/`, and the runs' results in its
`runs/`.

| benchmark | name | default folder | size |
|---|---|---|---|
| LIBERO-Plus | `libero-plus` | `outputs/memory/libero/p1` and `p2` | 0.15&nbsp;GB |
| SimplerEnv Bridge | `simpler` | `outputs/memory/simpler_bridge/v1_svla` | 0.1&nbsp;GB |
| FailureBench, ManiSkill3 | `maniskill` | `outputs/memory/maniskill_25main/v1` | 2.3&nbsp;GB |

```bash
bash requirements/download.sh memories                # all three
bash requirements/download.sh memories libero-plus    # one of them
bash requirements/download.sh memories maniskill-grpo # the optional GRPO policy's own memory
bash requirements/download.sh memories libero-sam3    # LIBERO's SAM 3 banks and appearance exemplars
bash requirements/download.sh memories calibration    # camera calibration anchors for LIBERO and ManiSkill3
# Manual download of one bank
hf download skylake404/RAAG memories/libero/p1.zip --local-dir downloads
python -m zipfile -e downloads/memories/libero/p1.zip outputs/memory/libero/p1
```

For LIBERO's optional `seg=sam3look` mode, SAM 3 proposes masks on the first frame. The client compares candidates
with DINOv2 features from successful demonstrations, then follows the selected simulator instance mask for the episode.
The download installs the matching four suite banks
in `outputs/memory/libero/sam3look/` and their appearance exemplars in `outputs/memory/libero/sam3looks.pkl`.
[LIBERO setup and usage](../raag/envs/libero/README.md#the-methods)

The calibration download installs `robot_anchors.npz` under `outputs/memory/libero/` and `gripper_anchor.json` under
`outputs/memory/maniskill_25main/`. The camera self-calibration code uses these fixed points on the robot.

The `sam3-episodes` download also installs the trajectory split manifest at `outputs/training/sam3/evaluation_frames.jsonl`.
The SO-ARM101's checkpoints, demonstrations and memories: [REAL_ROBOT.md](REAL_ROBOT.md#2-download).

## Directory structure

```
RAAG/
├── models/
│   ├── RLinf-OpenVLAOFT-ManiSkill-Base-Main/
│   ├── RLinf-OpenVLAOFT-ManiSkill-Base-Lora/
│   ├── RLinf-OpenVLAOFT-GRPO-ManiSkill3-25ood/
│   ├── RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood/
│   ├── openvla-7b-oft-finetuned-libero-spatial-object-goal-10/
│   ├── pi05_libero_pytorch/
│   │   ├── model.safetensors
│   │   └── assets/physical-intelligence/libero/norm_stats.json
│   ├── pi0_libero_pytorch/                                        (the same two files)
│   ├── .openpi/big_vision/paligemma_tokenizer.model
│   ├── openvla-7b/
│   ├── spatialvla-4b-224-sft-bridge/
│   ├── dinov2-small/
│   ├── sam3/                                                      (optional)
│   └── sam3_finetuned/                                            (optional)
├── data/LIBERO-plus/assets/
├── third_party/LIBERO-plus/libero/libero/assets -> data/LIBERO-plus/assets
└── outputs/
    ├── memory/
    │   ├── libero/p1/, libero/p2/
    │   ├── simpler_bridge/v1_svla/
    │   └── maniskill_25main/v1/
    └── data/FailureBench/

~/.maniskill/data/
├── tasks/bridge_v2_real2sim_dataset/
└── robots/widowx/
```

## Check

```bash
bash requirements/check.sh
```

tests every environment that is there (its packages, the GPU, the simulator's rendering), lists the files, and runs the
tests in the OpenVLA-OFT or the openpi environment.
