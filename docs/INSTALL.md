# Installation

One script sets up the environments and the third-party code, without root. Run the commands of the benchmarks you want;
each can be run again and picks up where it stopped.

## 1. Requirements

- Linux (x86_64) with an NVIDIA GPU (ours had 24 or 48 GB of memory) and its driver (525 or newer): `nvidia-smi` works.
- `git`, `python3`, and `curl` or `wget`.
- Disk space, mostly for the models: about 70 GB for LIBERO-Plus, 35 GB for SimplerEnv, 70 GB for ManiSkill3.

The script installs everything else: CUDA's libraries, the Python environments, ffmpeg and, where the system has none,
a compiler.

## 2. Build the environment

```bash
bash requirements/setup.sh libero-plus    # LIBERO-Plus
bash requirements/setup.sh simpler        # SimplerEnv Bridge
bash requirements/setup.sh maniskill      # FailureBench and ManiSkill3
```

The script picks the CUDA build that suits your driver, fetches the third-party code at the commits our numbers were run
with, and builds each Python environment from the exact package list ours had. The environments are in the repository's
root, the third-party code is in `third_party/`:

| command | environment | runs |
|---|---|---|
| `libero-plus` | `.venv-openpi` | simulator, π0, π0.5, RAAG |
| | `.venv-openvla-oft` | OpenVLA-OFT |
| `simpler` | `.venv-simplerenv` | simulator, policies, RAAG |
| `maniskill` | `.venv-openvla-oft` | simulator, policies, RAAG |

`source requirements/activate.sh libero-plus` (or `simpler`, `maniskill`) activates a benchmark's environment, in every
new shell. The script's own tools are in `.tools/`; outside the repository it writes `~/.local/share/uv` (Python),
`~/.cache/uv` (the packages) and `~/.sapien` (the GPU physics of ManiSkill3).

Next: the models, datasets and memories ([DATA.md](DATA.md)).
