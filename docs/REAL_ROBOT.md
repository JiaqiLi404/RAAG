# Real robot

RAAG on a LeRobot SO-ARM101 with a frozen OpenVLA-OFT: three computers, eight steps from the calibration to the success
rates, and the paper's results.

## Three computers

<p align="center">
  <img src="assets/so101_computers.svg" width="900" alt="The robot computer sends its observations to the inference computer over one port, 8777, and gets the next actions back, already guided by RAAG, which reads the memory there; the training computer makes the policy and the memory from the demonstrations">
</p>

| computer | needs | does | steps |
|---|---|---|---|
| **robot computer** | Windows, no GPU | calibrates and records, then checks and executes the actions | 1, 3, 4, 7, 8 |
| **training computer** | Linux, NVIDIA GPU (ours: 48 GB) | trains the policy, builds the memory | 1, 2, 5, 6 |
| **inference computer** | Linux, NVIDIA GPU with 24 GB | answers every observation with **actions that RAAG has guided**: OpenVLA-OFT, SAM 3 and the memory are here | 1, 2, 7 |

**First, every file goes once to the computer that reads it**: the demonstrations and the calibration to the training computer
(step 4); from there the policy (step 5), and the memory with the calibration (step 6), to the inference computer.

**Then the robot runs, over one port, 8777:**

1. Once per rollout, the robot computer sends the first overhead image and the object's name. SAM 3 finds the object, the
   calibration places it on the table, and RAAG then recalls the success of the memory that matches it best.
2. For every chunk of actions, it sends both images, the joint state and the instruction. OpenVLA-OFT scores the next 10
   actions, and RAAG then chooses those that lead to the recalled gripper–object relation. From the pose before the grasp
   on, the policy chooses alone.
3. The robot computer gets these actions, checks each against the safety limits, executes them, and goes on with 2.

For the frozen policy, 1 is left out, and the most probable actions come back.

Run the commands from the `RAAG` folder on each computer. Replace `user@training-host` and `user@inference-host`
with your SSH logins. If training and inference share a computer, skip the transfer between them.

## Hardware

- **Arms.** A LeRobot SO-ARM101 on 12 V, and its leader arm. **The official SO-ARM101 has STS3215 servos at every joint; ours
  has STS3250 at the shoulder lift and the elbow flex**, for payload. Both work; an STS3250 only has to be named in step 3.
- **Cameras.** An overhead and a wrist RGB camera, 1280×720 at 10 Hz; the policy sees both at 256×256.
- **Objects.** We used a black plate and [3D-printed models of a carrot, a banana and an orange](#2-download).
  The two objects that an instruction does not name are its distractors.
- **Calibration board.** A ChArUco board of 8 × 8 squares of 19.88 mm with markers of 15.00 mm. First print the image that
  OpenCV draws, then glue it flat onto something rigid, then measure a square and a marker: step 3 takes these sizes.

  ```python
  import cv2
  dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
  board = cv2.aruco.CharucoBoard((8, 8), 0.01988, 0.01500, dictionary)
  cv2.imwrite("charuco.png", board.generateImage((2000, 2000), marginSize=40))
  ```

## 1. Install

**Robot computer**, with conda. The last line replaces LeRobot's OpenCV, which opens no windows: the calibration and the
sessions show the cameras in one.

```powershell
conda env create -f real_robot/environment.yml
conda activate lerobot
pip uninstall -y opencv-python-headless; pip install "opencv-python>=4.9,<4.14"
```

From then on, every new terminal starts with `conda activate lerobot`. (An environment of another name: set
`RAAG_LEROBOT_PYTHON` to its `python.exe`.)

**Training and inference computer.** One command builds the environments of OpenVLA-OFT and SAM 3, without root:

```bash
bash requirements/setup.sh so101
```

## 2. Download

**Training and inference computer:**

```bash
bash requirements/download.sh models openvla    # OpenVLA-7B
bash requirements/download.sh login             # your Hugging Face token; first request access on SAM 3's page
bash requirements/download.sh models sam3       # SAM 3
bash requirements/download.sh so101 weights     # our policy
```

**Training computer, besides:**

```bash
bash requirements/download.sh so101 datasets    # our training data and memories
bash requirements/download.sh so101 3D_print_objects  # one project with five printable models
```

| files | contents | Hugging Face | size | folder |
|---|---|---|---|---|
| OpenVLA-7B | the policy's base model | [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b) | 15.1 GB | `models/openvla-7b` |
| SAM 3 | finds the objects in the images | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | 6.9 GB | `models/sam3` |
| policy | two OpenVLA-OFT checkpoints (step 5) | [SO-ARM101 weights](https://huggingface.co/skylake404/RAAG/tree/main/so101/weights) | 7.8 GB | `real_robot/outputs/weights` |
| training data | recordings, HDF5 exports and RLDS training sets | [SO-ARM101 datasets](https://huggingface.co/skylake404/RAAG/tree/main/so101/datasets) | 6.7 GB | `real_robot/outputs/datasets` |
| memories | `v1` (black plate), `carrot30_v1` (white plate) | [SO-ARM101 memory banks](https://huggingface.co/skylake404/RAAG/tree/main/so101/memory_bank) | 14 MB | `real_robot/outputs/memory_bank` |
| 3D print project | two carrot designs, banana, lemon and cucumber fridge magnet; the orange is available from its designer | [SO-ARM101 print files and sources](https://huggingface.co/skylake404/RAAG/blob/main/so101/3D_print_objects/README.md) | 10.2 MB | `real_robot/outputs/3D_print_objects` |

**Our policy, training data and memories fit our arm and its calibration only.** For an arm of your own, leave out `weights`
and `datasets`: yours come from the steps below, and take the same folders.

## 3. Calibrate

**Robot computer, once, before the demonstrations**, in five steps.

### 3.1 Prepare

1. Power both arms and find their ports with `lerobot-find-port`. In [LeRobot's SO-101 guide](https://huggingface.co/docs/lerobot/so101),
   follow *Configure the motors* and then *Calibrate* for `follower_arm` and `leader_arm`. Those commands support only
   STS3215 servos. If your follower uses STS3250 servos, use the commands below for that arm.

   ```powershell
   python -m real_robot.scripts.arm_motors setup --port COM5 --sts3250 shoulder_lift elbow_flex
   python -m real_robot.scripts.arm_motors calibrate --port COM5 --sts3250 shoulder_lift elbow_flex
   ```
2. Then fix both cameras for good, and set their focus: from now on neither moves.
3. Then look up the camera indices (`lerobot-find-cameras opencv`).
4. Finally close every other program that uses the arms or the cameras.

### 3.2 Start the command

```powershell
python -m real_robot.scripts.calibrate --name lab_YYYYMMDD --follower-port COM5 --leader-port COM3 `
  --top-camera 1 --wrist-camera 0 --square-mm 19.88 --marker-mm 15.00
```

Adjust it to your setup:

| option | value |
|---|---|
| `--name` | a name for this setup |
| `--follower-port`, `--leader-port` | the ports of 3.1 |
| `--top-camera`, `--wrist-camera` | the camera indices of 3.1 |
| `--square-mm`, `--marker-mm` | a square and a marker of the printed board, as measured |
| `--sts3250 shoulder_lift elbow_flex` | only if these joints have STS3250 servos, as ours; **the official SO-ARM101 has STS3215 at every joint: leave it out** |

The next time, `--name` alone is enough.

### 3.3 Choose a part

The command lists the five parts: whether each is calibrated, from how much data, its error with the limit, and the error in
our experiments. Then type:

| input | effect |
|---|---|
| ENTER | the next part starts; after the last one, the calibration is written |
| `1` … `5` | that part is taken again from the beginning |
| `+1` … `+5` | more data is added to that part |
| `q` | the command ends; the next time it goes on from here |

### 3.4 Calibrate the five parts

For each part, first click into the camera window that opens, then follow its row:

| part | first | then | repeat | end |
|---|---|---|---|---|
| 1. lens of the wrist camera | hold the board in front of the camera | when the text is green, SPACE | 25–35 pictures: along all edges, in all corners, near, far, tilted | `q` |
| 2. lens of the overhead camera | the same, with the overhead camera | as in 1 | as in 1 | `q` |
| 3. zeros of the joints, and wrist camera on the gripper | tape the board flat onto the table. Bring the leader into the follower's pose until the window says ALIGNED, then press `T`: the follower now follows it | move until the camera sees the board, hold still, SPACE | 23–30 poses: the board in every region of the image, several heights and tilts, **the wrist rolled from −60° to +60°** | hold the follower, then `q`: its motors go off |
| 4. overhead camera over the table | fix the board to the gripper, its printed side toward the camera. Then ALIGNED and `T`, as in 3 | as in 3 | 23–30 poses, which carry the board through the whole image | as in 3 |
| 5. table | lay the board flat onto the table, with the arm and your hands out of the image | SPACE | 8–12 places, all over the area of the objects | `q` |

After a part, the list shows its error. If it is `ABOVE` the limit or the part needs `MORE` data, add some (`+`), then go on
with ENTER. Everything that depends on a changed part is computed again by itself.

- If a camera has been moved or refocused, take its part again, and answer the question with ENTER: what was seen through this
  camera later is then taken again too.
- ESC, twice, gives a part up, and nothing changes.
- The follower is released by itself when a motor is hot (60 °C) or the supply falls by a sixth.
- If a window shows the other camera, first unplug all other cameras, then plug the two in again, then start the command with
  their new indices.

### 3.5 The result

The last ENTER writes three things: the *profile*, `real_robot/outputs/calibration_data/profiles/lab_YYYYMMDD`; the hardware
config of this computer, `real_robot/configs/collection/_base/so101_dual_camera_<COMPUTERNAME>.yaml`; and `ACTIVE_PROFILE`, in
`calibration_data`, which names the profile that the sessions use.

**From then on, the cameras and the arm stay as they are.** Before parts 3 and 4, every recording and every session, what the
motors hold is compared with the profile, unpowered. An arm that was calibrated again is refused, and the message names the
command that writes the old calibration back: `python -m real_robot.scripts.arm_motors restore`.

A profile that a recording was made with is never changed. If a camera has moved after that, or a servo was changed:

1. First, only for a servo, calibrate the follower with LeRobot again (3.1; `c` at its question).
2. Then make a copy of the profile: the command of 3.2 with `--name NEW --start-from OLD`.
3. Then take the parts again, and finish: those of the camera; for a servo, 3, 4 and 5, which the copy is without. The command
   offers to write the new hardware config: agree.
4. Then record new demonstrations, train a new policy and build a new memory (steps 4 to 6).
5. Finally write `profiles/NEW` into `ACTIVE_PROFILE`, on the robot computer and on the inference computer.

## 4. Collect demonstrations

**Robot computer.** Three objects and a plate lie on the table, and the instruction names one of the objects: *Put the carrot
on the black plate*. **First the plan**, a collection config of `real_robot/configs/collection/`; ours are:

| config | demonstrations |
|---|---|
| `put_on_plate_120` | carrot, banana, orange → black plate, 20 of each (60) |
| `put_on_plate_phase2_carrot20` | carrot → black plate, 20 |
| `carrot_white_plate_60` | carrot → white plate, on a second setup (episodes 0–29 are used) |

For an arm of your own, copy one, then change `extends` (the hardware config of step 3), `dataset` (name, folder and
calibration profile) and `batches` (the planned episodes).

**Then record. Before the arms connect, put the leader into the follower's pose: on connecting, the follower moves to the
leader.** They connect at the start, and again after every 10 episodes, before which the recorder waits for ENTER.

```powershell
$env:RAAG_COLLECT_CONFIG = "put_on_plate_120"
real_robot\scripts\01_collect.bat
```

For every episode, first press ENTER, then demonstrate, then press the right arrow (save) or the left arrow (again). `q` ends
the session, and the next one goes on after the last saved episode. A demonstration is one clean grasp without help, which
touches no distractor and leaves the object fully on the plate; it ends a second after the gripper has opened.

The first saved episode fixes the config, with the ports and the camera indices, and the calibration: others are then refused.

**Then export the recording, which is checked first, and copy everything to the training computer:**

```powershell
python -m real_robot.openvla_oft.scripts.export_lerobot_hdf5 --collection-config put_on_plate_120 `
  --output real_robot/outputs/datasets/so101_raag_hdf5
ssh user@training-host 'mkdir -p RAAG/real_robot/outputs'
scp -r real_robot/outputs/datasets real_robot/outputs/calibration_data user@training-host:RAAG/real_robot/outputs/
```

Every collection is an export of its own: `so101_raag_hdf5_phase2` is the one of `put_on_plate_phase2_carrot20`, and that of
`carrot_white_plate_60` takes `--episodes 0-29`.

For training on the published demonstrations, use the released HDF5 or RLDS files directly.
Re-exporting a raw recording requires its original collection configuration and calibration profile.

## 5. Train the policy

**Training computer.** One command merges the exports, then builds the RLDS dataset that OpenVLA-OFT reads, then trains. Run it
first with `--smoke`, which trains two steps only, then without. At the end it lists its checkpoints: **use the last one**.

```bash
source requirements/activate.sh so101
python -m real_robot.scripts.train_policy --config so101_oft_disc_delta80 \
  --exports real_robot/outputs/datasets/so101_raag_hdf5 real_robot/outputs/datasets/so101_raag_hdf5_phase2
```

A training that was stopped starts over. The recipe is a training config of `real_robot/configs/training/`; our two, with the
checkpoints that they gave:

| config | demonstrations | starts from | checkpoint |
|---|---|---|---|
| `so101_oft_disc_delta80` | 80 with the black plate (72 for training, 8 for validation) | OpenVLA-7B | `so101_oft_disc_delta80_v1--3640_chkpt` |
| `so101_oft_disc_carrot30_from_delta80` | 30 with the white plate (27 and 3) | the checkpoint above | `so101_oft_disc_carrot30_from_delta80_v1--900_chkpt` |

For demonstrations of your own, copy one, then change `experiment.name` (it names the checkpoints), `data.required_target`
and `data.required_instruction_fragment` (the plate, in the collection config and in the instruction). Only a config that
goes on from another checkpoint has `model.init_from`.

<details>
<summary>The policy, and a training on our data</summary>

The policy is OpenVLA-OFT with parallel decoding of discrete actions, the 256-bin tokens whose probabilities RAAG guides.
It sees both images, the joint state and the instruction (through FiLM), and predicts 10 actions: the five arm joints as
offsets from the current ones, the gripper absolute. LoRA rank 32, learning rate 5e-4, effective batch 64, 20 epochs.

A training on our data starts from the released export and dataset. It gets a folder of its own, since the released
checkpoint has the same name:

```bash
python -m real_robot.scripts.train_policy --config so101_oft_disc_delta80 \
  --exports real_robot/outputs/datasets/so101_raag_hdf5_v2_delta --rlds real_robot/outputs/datasets/so101_rlds_v2_delta \
  --runs real_robot/outputs/training
```

</details>

**Copy the checkpoint to the inference computer.** Set `checkpoint` to the folder printed by training. If training
continued from another checkpoint, copy both. The example uses the released black-plate checkpoint.

```bash
checkpoint=real_robot/outputs/weights/so101_oft_disc_delta80_v1--3640_chkpt
ssh user@inference-host 'mkdir -p RAAG/real_robot/outputs/weights'
scp -r "$checkpoint" user@inference-host:RAAG/real_robot/outputs/weights/
```

## 6. Build the memory

**Training computer.** If you downloaded the bank for the matching robot setup in step 2, skip to the copy step below.
For a new collection, use the raw demonstrations from step 4 and the calibration profile that recorded them. Replace
`lab_YYYYMMDD` with that profile's name and use a fresh bank tag, such as `my_bank`.

```bash
source requirements/activate.sh sam3
python -m real_robot.perception.build_bank --tag my_bank --root real_robot/outputs/datasets/so101_raag_pick_place \
    --profile real_robot/outputs/calibration_data/profiles/lab_YYYYMMDD
```

SAM 3 tracks the object and plate. The builder saves demonstrations with a physical grasp under
`real_robot/outputs/memory_bank/my_bank/train/`. The released banks contain the following examples.

| memory | from | keeps |
|---|---|---|
| `v1` | the 60 demonstrations of `put_on_plate_120` | 49: carrot 17, banana 14, orange 18 |
| `carrot30_v1` | episodes 0–29 of `carrot_white_plate_60` (`--episodes 0-29 --phrase "tapered carrot toy on the table"`) | 19 |

The bank records the phrase SAM 3 used to find each object. The session uses that same phrase when it looks for the
object on the table.

**Copy the bank and its matching calibration to the inference computer.** Use the same bank tag in step 7.
If the inference computer already has an older copy under the same name, move it aside first so the files stay separate.

```bash
scp -r real_robot/outputs/memory_bank real_robot/outputs/calibration_data user@inference-host:RAAG/real_robot/outputs/
```

<details>
<summary>A memory from ManiSkill3</summary>

The carrot's successes of the ManiSkill3 memory, mapped into the SO-ARM101's frame (robot base, tool axes), serve the robot
too. First download them (`bash requirements/download.sh memories maniskill`), then convert them, then copy the memory as
above. It is marked as one of another domain, and only the session arm `sim` takes it:

```bash
python -m real_robot.perception.convert_sim_bank --source outputs/memory/maniskill_25main/v1/train --object carrot \
  --tag sim_ms25_v2 --tool-offset-m 0.024 --compare-tag carrot30_v1
```

</details>

## 7. Run RAAG

**1. Start the server on the inference computer.** The example uses the released black-plate checkpoint. For a trained
policy, use the checkpoint you copied in step 5. The server prints the memory tags and calibration it found. Leave it running.

```bash
bash real_robot/scripts/serve.sh so101_oft_disc_delta80_v1--3640_chkpt
```

**2. On the robot computer, open the tunnel.** Leave this terminal open during the session.

```powershell
ssh -N -L 8777:127.0.0.1:8777 user@inference-host
```

**3. On the robot computer, start the session in a second terminal.** Set the memory tag to the name shown by the server.
Use `my_bank` for the collection above, `v1` for the released black-plate bank or `carrot30_v1` for the white-plate carrot bank.

```powershell
$env:RAAG_ARMS = "direct,real"          # Compare the policy alone and with a real-robot memory
$env:RAAG_LOCALIZATION = "guidance"     # Use the paper's method
$env:RAAG_REAL_MEMORY_TAG = "my_bank"
real_robot\scripts\03_start_session.bat
```

**The session** first checks that the inference computer has the memory, and the same calibration as this one, then that the
arm's motors hold it. Then choose the object and the plate. Every arm of the session runs once on every placement, in a random order. For each of them:

1. First restore the placement, then press ENTER. The rollout runs until its last step, or until ENTER or SPACE;
   `http://127.0.0.1:8790/` shows the mask, the recalled memory and the current query.
2. Then label it: `s` success, `g` grasped but not placed, `f` fail, `x` void (it runs again).

**The safety limits** are those of the session config, `real_robot/configs/evaluation/so101_openvla_oft.yaml` (`safety`):
every joint target is clipped close to the demonstrated joint limits, and rejected beyond them or after a jump. For an arm of
your own, set `action_min_deg` and `action_max_deg` to the range of `observation.state` in the recording's `meta/stats.json`,
with a few degrees to spare where the arm can move on safely.

<details>
<summary>Without the tunnel, on a private network</summary>

```bash
# inference computer: first a token, then the port, open to the computers that have it
source requirements/activate.sh so101
python -m real_robot.remote_access --new-token ~/.raag/gpu_token
bash real_robot/scripts/serve.sh so101_oft_disc_delta80_v1--3640_chkpt --host 0.0.0.0 --token-file ~/.raag/gpu_token
```

```powershell
# robot computer: first copy the token, then name the inference computer
mkdir "$HOME\.raag"
scp user@inference-host:.raag/gpu_token "$HOME\.raag\gpu_token"
$env:RAAG_SERVER = "http://inference-host:8777"
```

</details>

## 8. Read the results

**Robot computer.** A session is one file, `real_robot/outputs/eval_logs/interactive_session_<time>.jsonl`, with a line for
every trial. From all of them, this command prints the successes of every checkpoint, arm and memory, with 95% intervals;
`--object carrot` and `--plate black` keep one object and one plate:

```powershell
python -m real_robot.openvla_oft.summarize_sessions
```

## Protocol

For each object and plate, 20 initial positions, each run with and without RAAG on the same checkpoint, the same
cameras, horizon and speed limits. For every placement the arms run once each in a fresh random order; the operator
restores the placement before each arm and labels the rollout. A trial succeeds when the robot grasps the instructed
object and releases it onto the named plate, where it stays without help. The demonstrations of the policy all use the
black plate; the white plate is unseen.

## Results

As reported in the paper, with the paper's method and `so101_oft_disc_delta80_v1--3640` (success rate, %; completion
time on the successful trials, decision latency over all policy queries):

| Target plate | Method | Carrot | Banana | Orange | **Overall** | Completion time (s) | Decision latency (ms) |
|---|---|---|---|---|---|---|---|
| Black (seen) | OpenVLA-OFT | 45 | 40 | 15 | 33.3 | 19.3 | 174.2 |
| | **+ RAAG** | **80** | **70** | **35** | **61.7** | **15.8** | 177.6 |
| White (unseen) | OpenVLA-OFT | 20 | 10 | 0 | 10.0 | 22.5 | 174.2 |
| | **+ RAAG** | **75** | **70** | **25** | **56.7** | **20.6** | 177.6 |

Sim-to-real memory transfer, as reported in the paper: `so101_oft_disc_carrot30_from_delta80_v1--900`, 20 trials per
condition in the setup it was trained in, RAAG with the memory from ManiSkill3 (`sim_ms25_v2`) or from the robot's
demonstrations (`carrot30_v1`):

| Method | Success (%) |
|---|---|
| OpenVLA-OFT | 55 (11/20) |
| **+ RAAG, memory from ManiSkill3** | **70 (14/20)** |
| + RAAG, memory from the robot | 75 (15/20) |

## Code map

```
real_robot/
├── scripts/           one command per step: calibrate, 01_collect, train_policy, serve, 03_start_session; the parts of the
│                      calibration; arm_motors, what the motors hold; 02_ and 04_*_wsl, the inference computer in WSL on
│                      a robot computer with a GPU of its own
├── configs/           collection/ (the plans, with the hardware in _base/), training/, evaluation/ (the session config)
├── calibration/       the calibration profile; ChArUco, hand-eye, the arm's pose
├── collection/        recording, the collection contract, the audit
├── perception/        SAM 3: tracking, its servers, the memory builder; the segmentation study
├── openvla_oft/       export, RLDS, training; the sessions and the live view (robot computer); RAAG's controller and the
│                      action server, deploy/ (inference computer)
├── openpi/            π0.5: the recording as the dataset that openpi reads, and the probe of a checkpoint
├── remote_access.py   the token of a port that is open to a network
├── so101.py, kinematics.py, assets/    constants, forward and inverse kinematics, the URDF
└── tests/             python -m pytest -q real_robot/tests
```

Recordings, downloads and trained models go in `real_robot/outputs/` by default. You can [point RAAG to a different folder](DATA.md#files-you-already-have)
using the corresponding `SO101_*` key in [`raag/paths.py`](../raag/paths.py).
