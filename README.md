# Booster train

## Booster K1 dance workspace

This Windows setup trains a simulated 22-joint Booster K1 humanoid to follow prerecorded dance motion. BeyondMimic supplies the motion-tracking task and RSL-RL trains the joint-position policy with PPO in Isaac Lab. The MJ experiment uses a supplied Booster motion. The AIST++ experiments reconstruct a human dance clip with SMPL, retarget it to the K1 with GMR in MuJoCo, and convert the resulting 60 Hz joint trajectory into a 50 Hz Isaac Lab motion reference.

### Install Isaac Sim and Isaac Lab

1. Download the Windows workstation build of Isaac Sim 5.1.0 and extract it into the workspace's `isaac-sim` folder. [Isaac Sim 5.1.0 downloads](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html)
2. Set up Isaac Lab 2.3.2 with Python 3.11. Follow the prebuilt-binaries guide to connect Isaac Lab to that Isaac Sim installation and run its verification demo. [Isaac Lab 2.3.2 installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/binaries_installation.html)

### Local layout

The PowerShell launchers expect these paths relative to the workspace containing this repository.

| Path | Role |
| --- | --- |
| `booster_train` | This repository, training tasks, launchers, and experiment outputs |
| `booster_assets` | Booster K1 model and supplied MJ motion |
| `isaac-sim` and `il` | Isaac Sim 5.1 and Isaac Lab 2.3.2 |
| `e\k1\python.exe` | Training and playback interpreter with CUDA-enabled PyTorch and RSL-RL |
| `e\retarget\Scripts\python.exe` | Separate SMPL, MuJoCo, and retargeting interpreter |
| `GMR` and `datasets` | GMR checkout and local AIST++/SMPL inputs for rebuilding references |

The launchers derive these paths from their location and set simulator and import paths for the child process. In this workspace, the old `il\_isaac_sim` and `issaclab\_isaac_sim` junctions point to the missing `D:\isaac-sim`. Use the project launchers below, which point at the sibling `isaac-sim` directory directly. The detailed advanced guide lists the previously verified dependency versions.

### Watch an existing policy

From the `D:\Robotics` workspace, open the last saved checkpoint from the advanced AIST++ run in Isaac Sim.

```powershell
Set-Location 'D:\Robotics\booster_train'
$checkpoint = 'logs\rsl_rl\k1_aist_advanced_dance\2026-11-09_22-01-45\model_999.pt'
powershell -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Play -Checkpoint $checkpoint
```

A `model_*.pt` checkpoint contains the learned policy. A `motion.npz` contains the target trajectory and `reference.mp4` previews that target. Check playback to assess tracking and full-clip completion.

| Experiment | Launcher and option | Latest checkpoint found locally | Guide |
| --- | --- | --- | --- |
| MJ starter | `k1_dance.ps1 -Dance MJ` | `logs/rsl_rl/k1_dance_starter/2026-11-09_20-06-18/model_600.pt` | [MJ dance](K1_DANCE.md) |
| AIST++ breakdance | `k1_dance.ps1 -Dance Breakdance` | `logs/rsl_rl/k1_aist_breakdance/2026-11-09_20-56-47/model_999.pt` | [Breakdance](K1_BREAKDANCE.md) |
| AIST++ advanced dance | `k1_advanced_dance.ps1` | `logs/rsl_rl/k1_aist_advanced_dance/2026-11-09_22-01-45/model_999.pt` | [Advanced dance](K1_ADVANCED_DANCE.md) |

### Breakdance `d06_mBR3_ch01`

The resumed Breakdance run for `gBR_sBM_cAll_d06_mBR3_ch01` completed 1,000 updates and works in Isaac Sim on the original terrain. The ONNX export passed the model checker. Physical Booster K1 deployment has yet to be verified.

| File | Location relative to `booster_train` |
| --- | --- |
| Final checkpoint | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d06_mBR3_ch01/2026-12-03_15-03-16/model_999.pt` |
| ONNX policy | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d06_mBR3_ch01/2026-12-03_15-03-16/exported/k1_aist_advanced_dance_2026-12-03_15-03-16.onnx` |
| 50 Hz motion reference | `motions/aist_k1/gBR_sBM_cAll_d06_mBR3_ch01/motion.npz` |
| Training environment settings | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d06_mBR3_ch01/2026-12-03_15-03-16/params/env.yaml` |

To open Isaac Sim with this policy, run from `booster_train`:

```powershell
$checkpoint = '.\logs\rsl_rl\k1_aist_gBR_sBM_cAll_d06_mBR3_ch01\2026-12-03_15-03-16\model_999.pt'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Play -Clip gBR_sBM_cAll_d06_mBR3_ch01 -OriginalTerrain -Checkpoint $checkpoint
```

Files under `logs/` are local and Git-ignored. Copy them separately if moving this run to another machine.

### Breakdance `d05_mBR0_ch05`

The full 12-second `gBR_sBM_cAll_d05_mBR0_ch05` take uses a 50 Hz [K1 motion reference](motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch05/motion.npz). The retarget passed the self-collision check with 35 mm minimum IK clearance and a 75 mm collision detection distance. The [reference video](motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch05/reference.mp4) shows the motion before training.

From `booster_train`, train a fresh trial or open the final checkpoint in Isaac Sim on the original terrain:

```powershell
$clip = 'gBR_sBM_cAll_d05_mBR0_ch05'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Train -Clip $clip -OriginalTerrain -Iterations 250

$checkpoint = '.\logs\rsl_rl\k1_aist_gBR_sBM_cAll_d05_mBR0_ch05\2026-12-03_15-49-01\model_999.pt'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Play -Clip $clip -OriginalTerrain -Checkpoint $checkpoint
```

The playback command uses the existing 1,000-update run. For a new trial, substitute its saved checkpoint path.

### Freestyle Breakdance `d04_mBR0_ch01`

`gBR_sFM_cAll_d04_mBR0_ch01` is the full freestyle take, about 48 seconds. The [K1 motion reference](motions/aist_k1/gBR_sFM_cAll_d04_mBR0_ch01/motion.npz) is sampled at 50 Hz. The [reference video](motions/aist_k1/gBR_sFM_cAll_d04_mBR0_ch01/reference.mp4) shows the retargeted motion. The training task samples from across the reference during 12-second episodes.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Train -Clip gBR_sFM_cAll_d04_mBR0_ch01 -LocalFlatTerrain -Iterations 1000
```

The run writes checkpoints under `logs/rsl_rl/k1_aist_gBR_sFM_cAll_d04_mBR0_ch01`.

### Train or resume

Run these from `booster_train`. The smoke run uses 32 environments and two PPO updates. A fresh advanced run defaults to 4,096 environments and 1,000 updates. For a smaller run, pass `-NumEnvs 1024 -Iterations 500`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Smoke
powershell -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Train
powershell -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Train -Resume -Checkpoint $checkpoint -Iterations 500
```

The resume command uses the advanced checkpoint selected above and runs 500 additional updates. Training writes TensorBoard events and checkpoints under `logs\rsl_rl`, with separate experiment folders for smoke runs. For MJ or the first AIST++ clip, use the matching launcher and dance option from the table.

### Middle Hip-Hop, Waack, and Krump trials

These trials used the advanced K1 tracking task with a clip-specific reference. Each run saved a checkpoint, but episodes ended early because an elbow or ankle exceeded the vertical tracking threshold.

| Dance | `-Clip` | Latest local checkpoint under `logs/rsl_rl` | Final mean episode | Terrain |
| --- | --- | --- | --- | --- |
| Middle Hip-Hop | `gMH_sBM_cAll_d22_mMH0_ch01` | `k1_aist_gMH_sBM_cAll_d22_mMH0_ch01/2026-12-02_21-43-05/model_999.pt` | 9.5 steps (0.19 s) | Local flat |
| Waack | `gWA_sBM_cAll_d25_mWA2_ch01` | `k1_aist_gWA_sBM_cAll_d25_mWA2_ch01/2026-12-02_22-41-49/model_999.pt` | 9.8 steps (0.20 s) | Local flat |
| Krump | `gKR_sBM_cAll_d28_mKR0_ch01` | `k1_aist_gKR_sBM_cAll_d28_mKR0_ch01/2026-12-02_23-21-41/model_99.pt` | 22.3 steps (0.45 s) | Original |

Waack's reference has an abrupt position change around 4 seconds. The known-good advanced checkpoint played similarly on both floors, with slightly worse tracking observed on the local floor. Krump still reset early on the original floor.

From `booster_train`, use the clip ID and checkpoint path from the table. The example below reproduces the Krump trial and uses the same terrain for training and playback. For Middle Hip-Hop or Waack, omit `-OriginalTerrain` to use the local flat floor.

```powershell
$clip = 'gKR_sBM_cAll_d28_mKR0_ch01'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Train -Clip $clip -OriginalTerrain -Iterations 100

$checkpoint = Get-ChildItem ".\logs\rsl_rl\k1_aist_$clip" -Recurse -Filter 'model_*.pt' |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Play -Clip $clip -OriginalTerrain -Checkpoint $checkpoint.FullName
```

For a clip without a prepared reference, generate it first with the retargeting interpreter and launcher:

```powershell
& ..\e\retarget\Scripts\python.exe .\scripts\aist_to_k1.py --clip $clip --preview
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Prepare -Clip $clip
```

The launcher reads `motions/aist_k1/<clip>/motion.npz`. The optional `reference.mp4` previews the kinematic retarget. Checkpoint paths in the table refer to local runs under the Git-ignored `logs` directory.

### Rebuild the AIST++ references

Skip conversion when the matching `motion.npz` already exists. The retargeting script reads the named AIST++ clip and the local SMPL model, then writes a robot CSV under `motions\aist_k1\<clip>`. The launcher loads the CSV in simulation to generate joint and body states for training.

```powershell
& ..\e\retarget\Scripts\python.exe .\scripts\aist_to_k1.py --clip gBR_sBM_cAll_d05_mBR0_ch06 --preview
powershell -NoProfile -ExecutionPolicy Bypass -File .\k1_advanced_dance.ps1 -Mode Prepare
```

For the first AIST++ experiment, use clip `gBR_sBM_cAll_d04_mBR0_ch01` and run `k1_dance.ps1 -Mode PrepareBreakdance`. The launchers and task configs expect these exact clip directories. The guides describe source data, attribution, and dependency setup. Simulator installations, Python environments, datasets, generated references, and checkpoints are local workspace files.

### Deploy the two Breakdance policies on a physical K1

Bring the following files on the SSD. Each deployment task needs its own matching ONNX policy and 50 Hz motion reference. The `env.yaml` files document the training settings for configuring the controller. Their original Windows paths are local to the training PC.

| Dance | Final ONNX path relative to `booster_train` | Motion reference | Training config |
| --- | --- | --- | --- |
| `d06_mBR3_ch01` | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d06_mBR3_ch01/2026-12-03_15-03-16/exported/k1_aist_advanced_dance_2026-12-03_15-03-16.onnx` | `motions/aist_k1/gBR_sBM_cAll_d06_mBR3_ch01/motion.npz` | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d06_mBR3_ch01/2026-12-03_15-03-16/params/env.yaml` |
| `d05_mBR0_ch05` | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d05_mBR0_ch05/2026-12-03_15-49-01/exported/k1_aist_advanced_dance_2026-12-03_15-49-01.onnx` | `motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch05/motion.npz` | `logs/rsl_rl/k1_aist_gBR_sBM_cAll_d05_mBR0_ch05/2026-12-03_15-49-01/params/env.yaml` |

1. **Prepare and test on the laptop.** Open your group's `booster_deploy` checkout and use a local Python environment with its requirements, including `onnxruntime`, and the Booster assets installed for MuJoCo. Configure a registered K1 motion-tracking task for each file pair. Keep the policy and motion paths relative to their task folder so the same project works after copying. The controller must assemble the 119 observations in training order and map the 22 outputs using the correct joint order, action scales, and control timing. Run these commands from `booster_deploy` and test both tasks in MuJoCo before using the robot. The deployment task names are specific to your group's checkout. [Booster Sim2Sim guide](https://github.com/BoosterRobotics/booster_deploy#run-sim2sim-mujoco)

   ```bash
   python scripts/deploy.py --list
   python scripts/deploy.py --task YOUR_DANCE_TASK --mujoco
   ```

2. **Connect the laptop to the K1.** Power on the robot and connect it by Ethernet. Set the laptop's wired IPv4 address to `192.168.10.10` and subnet mask to `255.255.255.0`. The default wired K1 address is `192.168.10.102`. On Wi-Fi, use the IP shown in the Booster app instead. Open a laptop terminal and sign in using the lab's robot credentials. [K1 connection guide](https://doc-dev.booster.tech/docs/product-manual/k1/basic-operations/connect-robot/)

   ```bash
   ssh booster@192.168.10.102
   ```

3. **Copy the tested project.** In a second terminal on the laptop, change to the folder containing `booster_deploy`. Copy the project with both file pairs into a new folder on the K1. Use a fresh local Python environment on the robot. [Booster Sim2Real guide](https://github.com/BoosterRobotics/booster_deploy#run-sim2real-real-robots)

   ```bash
   scp -r ./booster_deploy booster@192.168.10.102:~/k1-dance-deploy
   ```

4. **Set up and launch on the K1.** Run the commands below in the SSH terminal. Check the robot firmware against the deployment guide. Replace `YOUR_DANCE_TASK` with the name that passed MuJoCo. Before enabling motion, clear the area, have the stop control ready, and follow the lab's supervised first-run procedure. Launch one dance at a time. Press **X** for Custom mode, then **A** to start the selected policy. [Booster deployment setup and controls](https://github.com/BoosterRobotics/booster_deploy#running-deployments)

   ```bash
   cd ~/k1-dance-deploy
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   source /opt/booster/BoosterRos2Interface/install/setup.bash

   python scripts/deploy.py --list
   python scripts/deploy.py --task YOUR_DANCE_TASK
   ```

The export files are local under Git-ignored `logs/`. Copy them to the deployment checkout before transferring the project. The two exports are available locally, and physical playback has yet to be verified.

## Upstream Booster Train documentation

## Overview

This repository provides a set of reinforcement learning tasks for Booster robots using [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/index.html).
Currently it includes the fabulous [BeyondMimic motion tracking](https://github.com/HybridRobotics/whole_body_tracking) framework, adapted for Booster robots, with support for the T2, T1, and K1 platforms.
This repository follows the standard Isaac Lab project structure, and is tested with IsaacLab 2.3.2  and Isaac Sim 5.1.0

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/binaries_installation.html).
  We recommend using the conda installation as it simplifies calling Python scripts from the terminal.

- Clone or copy this project/repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):
    ```bash
    git clone https://github.com/BoosterRobotics/booster_train.git
    ```

- Download and install booster_assets:
   - Clone the [booster_assets](https://github.com/BoosterRobotics/booster_assets) which contains Booster robot models and motion data.
   - Install booster_assets python helper following the instructions in the repository.

- Using a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    # use 'PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python -m pip install -e source/booster_train
    ```

- Prepare BeyondMimic motion data:
    ```bash
    # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python scripts/csv_to_npz.py --headless --input_file=<PATH_TO_BOOSTER_ASSETS>/motions/K1/<MOTION>.csv --input_fps=<FPS> --output_file=<PATH_TO_BOOSTER_ASSETS>/motions/K1/<MOTION>.npz
    ```

## Usage

- Listing the available tasks:

    ```bash
    # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python scripts/list_envs.py
    ```

- Running a task:

    ```bash
    # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python scripts/rsl_rl/train.py --task=<TASK_NAME> --headless --device cuda:N
    ```

- Play a trained policy and export it for deployment:

    ```bash
    # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python scripts/rsl_rl/play.py --task=<TASK_NAME> --checkpoint=<CHECKPOINT_PATH>
    ```

    This script also exports the trained policy to a TorchScript/ONNX file for deployment on real robots in `logs/rsl_rl/<EXPERIMENT>/<RUN>/exported/`.

## Deploy

After a model has been trained and exported, you can deploy the trained policy in MuJoCo or on real Booster robots using the [booster_deploy](https://github.com/BoosterRobotics/booster_deploy) repository. For more details, please refer to the instructions in the [booster_deploy](https://github.com/BoosterRobotics/booster_deploy) repository.


## Acknowledgements

- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking): the motion tracking training in BeyondMimic, which is a versatile humanoid control framework that provides highly dynamic motion tracking.
