# Installation

If you haven't already, [clone the RAAG repository](../README.md#quick-start). Run the commands below in Bash
from the repository root.

## 1. Requirements

- Linux (x86_64), an NVIDIA GPU (we used 24 or 48 GB), and driver 525 or newer. Check that `nvidia-smi` shows your GPU.
- `git`, `python3`, and either `curl` or `wget`.
- For a full benchmark setup, allow about 70 GB of disk for LIBERO-Plus, 35 GB for SimplerEnv, or 70 GB for ManiSkill3 and FailureBench.

## 2. Build the environment

Choose the row for your benchmark. Run the install command once, then run the activation command in each new terminal.

| Benchmark | Install | Activate |
|---|---|---|
| ManiSkill3 or FailureBench | `bash requirements/setup.sh maniskill` | `source requirements/activate.sh maniskill` |
| SimplerEnv Bridge | `bash requirements/setup.sh simpler` | `source requirements/activate.sh simpler` |
| LIBERO-Plus | `bash requirements/setup.sh libero-plus` | `source requirements/activate.sh libero-plus` |

The installer runs without root. It fetches the benchmark code, installs the package versions used for our results,
and chooses a CUDA build for your driver. If installation stops, rerun the same command.

ManiSkill3 uses `.venv-openvla-oft` and SimplerEnv uses `.venv-simplerenv`. LIBERO-Plus installs two environments.
`.venv-openpi` runs the simulator and the π policies, and `.venv-openvla-oft` runs the OpenVLA-OFT server.
The installer puts shared tools in `.tools/` and third-party code in `third_party/`. It also uses `~/.local/share/uv`
for Python, `~/.cache/uv` for packages and `~/.sapien` for ManiSkill3 physics.

Next, [download the models, data and memory for your benchmark](DATA.md).
