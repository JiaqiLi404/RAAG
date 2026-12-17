# Data

Start in the repository root after [installing your benchmark environment](INSTALL.md). If you already have a
model or dataset, [set its path](#files-you-already-have) before downloading.

## Download with the script

**To run with the released memory**, choose one benchmark. Each command gets its models, simulator assets or datasets,
and the memory used for the published results.

| Benchmark | Command |
|---|---|
| ManiSkill3 and FailureBench | `bash requirements/download.sh maniskill` |
| SimplerEnv Bridge | `bash requirements/download.sh simpler` |
| LIBERO-Plus | `bash requirements/download.sh libero-plus` |

After the download, go to the [evaluation guide](RUN.md). To check individual files, run
`bash requirements/download.sh list` and read the section for your benchmark. The list covers all benchmarks.

For individual downloads, choose from the [models](#models), [datasets](#datasets) or [memory banks](#memories).

### Files for memory collection

To build your own bank, run the commands for your benchmark, then [collect and test your memory bank](MEMORY.md).

| Benchmark | Models | Simulator assets |
|---|---|---|
| ManiSkill3 and FailureBench | `bash requirements/download.sh models oft-ppo` | `bash requirements/download.sh datasets maniskill` |
| SimplerEnv Bridge | `bash requirements/download.sh models spatialvla dinov2` | Included with the simulator |
| LIBERO-Plus | `bash requirements/download.sh models pi05` | `bash requirements/download.sh datasets libero-plus` |

To test a ManiSkill3 bank on FailureBench, you also need the [saved start states](#failurebench).

## Files you already have

Find the path key in the table below. Set `RAAG_` followed by that key in each terminal where you download files or run
RAAG. For example, if OpenVLA-7B is already in `/data/models/openvla-7b`, use the following command.

```bash
export RAAG_OPENVLA_7B=/data/models/openvla-7b
```

To make this location the default for your checkout, set `OPENVLA_7B` to `"/data/models/openvla-7b"` in the
`DEFAULT` dictionary in [`raag/paths.py`](../raag/paths.py). The downloader and evaluator both use this setting.

| files | path key | default folder |
|---|---|---|
| models | one per model, listed in the *path key* column of the [model tables](#models) | `models/`, one folder per model |
| LIBERO-Plus: its code and assets | `LIBERO_PLUS_ROOT` | `third_party/LIBERO-plus` |
| the original LIBERO: its code | `LIBERO_RECOVERY_ROOT` | `third_party/LIBERO-Recovery` |
| FailureBench | `FAILURE_BENCH` | `outputs/data/FailureBench` |
| ManiSkill3's assets | none: the environment variable `MS_ASSET_DIR` | `~/.maniskill` |
| memories, and the results of the runs | `OUTPUTS` | `outputs` |

## Models

Use the **name** column to download a model and the **path key** column to point RAAG at a copy you already have.
For example, `bash requirements/download.sh models oft-base oft-ppo` gets two policies. To get all the models for one
benchmark, run `bash requirements/download.sh models` followed by `maniskill`, `simpler` or `libero-plus`.

For a manual download, activate the benchmark environment first so the `hf` command is available. For example, these
commands get OpenVLA-7B for SimplerEnv. If you choose a different `--local-dir`, set `RAAG_OPENVLA_7B` to that path.

```bash
source requirements/activate.sh simpler
hf download openvla/openvla-7b --local-dir models/openvla-7b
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

For manual conversion, set `jax` to your JAX checkpoint folder. The example downloads it if that folder has no
`params/` directory. For π0, choose a path that does not contain `pi05` because openpi uses the path to identify the model.

```bash
source requirements/activate.sh libero-plus
name=pi05_libero        # Use pi0_libero for π0
jax="/data/models/$name"
if [ ! -d "$jax/params" ]; then
  mkdir -p "$jax"
  gsutil -m cp -r "gs://openpi-assets/checkpoints/$name/*" "$jax/"
fi
PYTHONPATH=third_party/pyoverlay_openpi_torch:third_party/openpi_clean/src:third_party/openpi_clean/packages/openpi-client/src \
  JAX_PLATFORMS=cpu python third_party/openpi_clean/examples/convert_jax_model_to_pytorch.py --config_name "$name" \
  --checkpoint_dir "$jax" --output_path "models/${name}_pytorch" --precision bfloat16
mkdir -p "models/${name}_pytorch/assets"
cp -r "$jax/assets/." "models/${name}_pytorch/assets/"
hf download RLinf/openpi_tokenizer --local-dir models/.openpi
```

### SAM 3 (optional)

For predicted object masks and the segmentation study, in an environment of its own.

| model | name | Hugging Face repository | size | path key | default folder |
|---|---|---|---|---|---|
| SAM 3 | `sam3` | [`facebook/sam3`](https://huggingface.co/facebook/sam3), gated: request access on its page | 6.9&nbsp;GB | `SAM3` | `models/sam3` |
| SAM 3, fine-tuned by us | `sam3-finetuned` | [RAAG fine-tuned SAM 3](https://huggingface.co/skylake404/RAAG/tree/main/models/sam3_finetuned) | 3.4&nbsp;GB | `SAM3_FT` | `models/sam3_finetuned` |

```bash
bash requirements/setup.sh sam3
bash requirements/download.sh login
bash requirements/download.sh models sam3 sam3-finetuned
```

Request access to the base SAM 3 model before logging in. For a manual download after login, activate the SAM 3
environment and run `hf download facebook/sam3 --local-dir models/sam3`.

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

For a single dataset, use `bash requirements/download.sh datasets` followed by its name. ManiSkill3 needs the
robot and scene assets. FailureBench also needs the saved failure states. SimplerEnv installs its scenes and objects
with the simulator.

```bash
bash requirements/download.sh datasets maniskill failurebench
```

### LIBERO-Plus

The tasks and starting states come with the code. Download the [LIBERO-Plus scene assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus)
with `bash requirements/download.sh datasets libero-plus`. The script extracts the 3.5 GB used by the tasks from
the 6.4 GB archive and links them into the simulator.

For a manual installation of the full archive (9 GB unpacked), use the following commands.

```bash
source requirements/activate.sh libero-plus
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir data/LIBERO-plus
python -m zipfile -e data/LIBERO-plus/assets.zip data/LIBERO-plus/unpacked
ln -sfn "$(find "$PWD/data/LIBERO-plus/unpacked" -type d -name assets | head -n1)" third_party/LIBERO-plus/libero/libero/assets
```

If you already have the assets, link the folder that contains `scenes/` into the simulator. For example,
`ln -sfn /data/LIBERO-plus/assets third_party/LIBERO-plus/libero/libero/assets`.

If you also use your own code checkout, set `RAAG_LIBERO_PLUS_ROOT` before installation. Use commit `4976dc3`
with the [RAAG patch](../requirements/patches/libero_plus.patch) applied. For the original LIBERO tasks, set
`RAAG_LIBERO_RECOVERY_ROOT` to the folder containing `LIBERO/`.

### SimplerEnv Bridge

The scenes and objects come with the simulator in `third_party/SimplerEnv-OpenVLA`.

### FailureBench

The [FailureBench dataset](https://huggingface.co/datasets/skylake404/FailureBench) contains 1,515 saved ManiSkill3
states where OpenVLA-OFT failed, each with a replay video. Run `bash requirements/download.sh datasets failurebench`
to download the 0.35 GB dataset to `outputs/data/FailureBench`. The evaluator uses up to 64 states per condition,
856 states in total.

For a manual download, run this from the ManiSkill3 environment.

```bash
hf download skylake404/FailureBench --repo-type dataset --local-dir outputs/data/FailureBench
```

<p align="center">
  <img src="assets/failure_bench.jpg" width="80%" alt="FailureBench start states: a toppled object, an object touching another, an object in an unusual position">
</p>

<p align="center"><em>
(a) Appearance change: the object toppled or flipped. (b) Adjacent object: touching or right next to another object.
(c) Unusual position: far from the object's usual place, or in a pose that is hard to grasp.
</em></p>

To evaluate on failures of your own, collect them with the base policy. This example tries to save up to eight failures
per object in each of 14 conditions. Set `RAAG_FAILURE_BENCH` in the evaluation terminal to use the new files.

```bash
bash requirements/download.sh models oft-base
bash requirements/download.sh datasets maniskill
source requirements/activate.sh maniskill
python -m scripts.collect_failures --policy oft-base --per-object 8 --temperature 0.8 --out outputs/data/my_failures
export RAAG_FAILURE_BENCH="$PWD/outputs/data/my_failures"
```

### ManiSkill3

Run `bash requirements/download.sh datasets maniskill` to put the scene and robot assets (0.2 GB) in
`~/.maniskill/data`. The tasks and objects come with the code. For a manual installation, run the two asset commands below.

```bash
source requirements/activate.sh maniskill
python -m mani_skill.utils.download_asset bridge_v2_real2sim
python -m mani_skill.utils.download_asset widowx250s
```

For existing assets, set `MS_ASSET_DIR` to the folder containing `data/`. For example, if the assets are in
`/data/maniskill/data`, use `export MS_ASSET_DIR=/data/maniskill`.

## Memories

The benchmark downloads include the [released memory banks](https://huggingface.co/skylake404/RAAG/tree/main/memories).
To get just one bank, use
`bash requirements/download.sh memories` followed by its name from the table. By default, banks live under
`outputs/memory/` and results under `outputs/runs/`. Set `RAAG_OUTPUTS` to change their shared root.

| benchmark | name | default folder | size |
|---|---|---|---|
| LIBERO-Plus | `libero-plus` | `outputs/memory/libero/p1` and `p2` | 0.15&nbsp;GB |
| SimplerEnv Bridge | `simpler` | `outputs/memory/simpler_bridge/v1_svla` | 0.1&nbsp;GB |
| FailureBench, ManiSkill3 | `maniskill` | `outputs/memory/maniskill_25main/v1` | 2.3&nbsp;GB |

For example, `bash requirements/download.sh memories libero-plus` gets both LIBERO banks. To download one archive
manually, activate the benchmark environment and use the commands below.

```bash
hf download skylake404/RAAG memories/libero/p1.zip --local-dir downloads
python -m zipfile -e downloads/memories/libero/p1.zip outputs/memory/libero/p1
```

For optional experiments, use `bash requirements/download.sh memories` with `maniskill-grpo` for the GRPO policy's
own bank, `libero-sam3` for SAM 3 banks and examples, or `calibration` for camera calibration anchors.

In LIBERO's optional [`seg=sam3look` mode](../raag/envs/libero/README.md#the-methods), SAM 3 proposes masks on
the first frame. The client compares candidates
with DINOv2 features from successful demonstrations, then follows the selected simulator instance mask for the episode.
The download installs the four matching suite banks in `outputs/memory/libero/sam3look/` and their appearance
exemplars in `outputs/memory/libero/sam3looks.pkl`.

The calibration download installs `robot_anchors.npz` under `outputs/memory/libero/` and `gripper_anchor.json` under
`outputs/memory/maniskill_25main/`. The camera self-calibration code uses these fixed points on the robot.

The `sam3-episodes` download also installs the trajectory split manifest at `outputs/training/sam3/evaluation_frames.jsonl`.
For the SO-ARM101, follow the robot guide to [download the checkpoints, demonstrations and memory banks](REAL_ROBOT.md#2-download).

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

Run `bash requirements/check.sh` to check the installed environments, GPU and rendering. It also lists asset paths
for every benchmark and runs the repository tests if an OpenVLA-OFT or openpi environment is installed.
Once your benchmark's files are ready, continue to the [evaluation guide](RUN.md).
