# Booster K1 advanced dance: project report and run guide

## Project summary

This project trains a 22-degree-of-freedom Booster K1 humanoid to imitate a full-body, 12-second upright breakdance sequence. Both arms and legs move. The source is AIST++ motion-only clip `gBR_sBM_cAll_d05_mBR0_ch06`, converted from human SMPL motion into a K1 reference and then used by a BeyondMimic-style motion-tracking task in Isaac Lab. The policy is trained with RSL-RL's proximal policy optimization (PPO) algorithm in Isaac Sim. This is an **upright footwork** project, not a windmill, floor spin, freeze, or a real-robot deployment.

The original [k1_dance.ps1](k1_dance.ps1) and the first AIST breakdance task remain separate. The advanced task has its own launcher, task ID, reference clip, and checkpoint directory, so training it does not overwrite the earlier policy.

## The pipeline

1. The downloaded AIST++ `.pkl` supplies 60 Hz SMPL human pose and translation data; the separately downloaded male SMPL model supplies the human skeleton.
2. [scripts/aist_to_k1.py](scripts/aist_to_k1.py) reconstructs the human joint poses, converts the dataset's Y-up coordinates to Z-up, and uses GMR inverse kinematics with the local K1 model to produce a 60 Hz robot joint trajectory. It also makes a kinematic [reference video](motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch06/reference.mp4).
3. [scripts/csv_to_npz.py](scripts/csv_to_npz.py), run through Isaac Lab by `-Mode Prepare`, resamples the CSV to 50 Hz and computes robot body states and velocities in [motion.npz](motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch06/motion.npz).
4. The registered `Booster-K1-AIST-Advanced-Dance-v0` task trains a 22-action joint-position policy to follow that reference in many parallel physics environments. The `-Play` variant replays a saved policy in one visible environment.

The reference video shows the **target poses**, not the trained robot's performance. A `.pt` checkpoint is the trained policy; a `.npz` is the reference motion.

## Files and data

| Location, relative to `D:\robotics\booster_train` | Purpose |
| --- | --- |
| [k1_advanced_dance.ps1](k1_advanced_dance.ps1) | Prepare, smoke-test, train, resume, and play launcher. |
| [scripts/aist_to_k1.py](scripts/aist_to_k1.py) | AIST++/SMPL-to-K1 retargeting and reference preview. |
| [scripts/csv_to_npz.py](scripts/csv_to_npz.py) | Isaac Lab conversion from robot CSV to training NPZ. |
| [aist_advanced/__init__.py](source/booster_train/booster_train/tasks/manager_based/beyond_mimic/robots/k1/aist_advanced/__init__.py) | Registers the advanced train and play task IDs. |
| [aist_advanced/env_cfg.py](source/booster_train/booster_train/tasks/manager_based/beyond_mimic/robots/k1/aist_advanced/env_cfg.py) | Points the inherited tracking task to this clip. |
| [aist_advanced/ppo_cfg.py](source/booster_train/booster_train/tasks/manager_based/beyond_mimic/robots/k1/aist_advanced/ppo_cfg.py) | Gives the advanced task its own experiment name. |
| [tracking_env_cfg.py](source/booster_train/booster_train/tasks/manager_based/beyond_mimic/robots/k1/mj_dance_002/tracking_env_cfg.py) and [rsl_rl_ppo_cfg.py](source/booster_train/booster_train/tasks/manager_based/beyond_mimic/agents/rsl_rl_ppo_cfg.py) | Inherited simulation, observations, rewards, terminations, and PPO settings. |
| `motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch06/` | `motion.csv`, `motion.npz`, `preview.npz`, `reference.mp4`, `ik_config.json`, sample images, and [report.json](motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch06/report.json). |
| `logs/rsl_rl/k1_aist_advanced_dance/<run>/` | Full training checkpoints, TensorBoard events, and saved configuration. The smoke test uses `k1_aist_advanced_dance_smoke` instead. |

Inputs outside the project are `D:\robotics\datasets\aistplusplus\gBR_sBM_cAll_d05_mBR0_ch06.pkl`, the male SMPL model under `D:\robotics\datasets\body_models\SMPL_python_v.1.1.0\smpl\models\`, GMR at `D:\robotics\GMR`, and the K1 model at `D:\robotics\booster_assets\robots\K1\K1_22dof.xml`. The human body-model files are **not** copied into this project. The local `booster_train` repository is based on commit `8bb5b53824e0fbcfe69a5cb78a81f4bddb3e2a6e` with additional uncommitted local dance-task changes; that commit alone will not reproduce this project.

## Dependencies and environment

This is the configuration verified on this Windows 11 Enterprise (25H2) machine. The GPU is an NVIDIA RTX 5090 with driver 591.74; the launcher targets `cuda:0`. The launcher expects this directory layout and temporarily sets the Isaac Sim/Isaac Lab paths itself. It does not install missing packages.

| Component | Installed version or location | Used for |
| --- | --- | --- |
| Python (training) | 3.11.17, `D:\robotics\e\k1\python.exe` | Isaac Sim, Isaac Lab, PPO training and playback. |
| Isaac Sim / Isaac Lab | 5.1.0 at `D:\robotics\isaac-sim`; 2.3.2 at `D:\robotics\il` | Physics, motion conversion, parallel training, visualization. |
| `isaaclab`, `isaaclab-rl`, `isaaclab-tasks` Python packages | 0.54.2, 0.4.7, 0.11.12 in the training environment | Isaac Lab runtime components (package numbers differ from the repository release number). |
| `booster-train` / `booster_assets` | Local source at `D:\robotics\booster_train` / `D:\robotics\booster_assets` | K1 task and robot assets. |
| PyTorch / CUDA build | 2.7.0+cu128 | Neural network training on the NVIDIA GPU. |
| RSL-RL / Gymnasium / NumPy / TensorBoard | 3.1.2 / 1.2.1 / 1.26.4 / 2.21.0 | PPO, task registry, arrays, training plots. |
| Python (retargeting) | `D:\robotics\e\retarget\Scripts\python.exe` | Separate environment for human-to-robot conversion. |
| GMR / MuJoCo / Mink / SciPy | GMR commit `25f56db79ac411258b377b6d4ccba0c8ff3372ac`; 4.0.0 / 1.4.0 / 1.17.1 | Inverse kinematics, collision checks, reference rendering. |
| `chumpy` / `smplx` / NumPy in retarget environment | 0.70 / 0.1.28 / 2.4.6 | Loading legacy SMPL data and human-motion preprocessing. |
| `imageio` / `imageio-ffmpeg` | 2.38.1 / 0.6.0 | Optional MP4 preview generation. |

The retarget environment has its own NumPy 2.x installation; use the **training** interpreter (`e\k1`) for Isaac Sim and Isaac Lab, not the retarget interpreter. If rebuilding from scratch, follow the upstream installation guides in the Sources section, install `booster_train` and `booster_assets` into the Isaac Lab environment, and keep the retargeting dependencies isolated. Versions above describe the working installation, not a guaranteed universal compatibility matrix.

## How to run on this machine

Open PowerShell. The commands use absolute paths, so the starting directory does not matter. Do **not** regenerate `motion.npz` while a training run is using it.

The reference is already prepared. Only if it is missing or you change `motion.csv`, convert it again:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_advanced_dance.ps1 -Mode Prepare
```

Run a two-update plumbing check (32 environments, separate smoke-test log):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_advanced_dance.ps1 -Mode Smoke
```

Start a **new** full training run (default 4,096 environments and 1,000 PPO updates):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_advanced_dance.ps1 -Mode Train
```

For a smaller experiment, add `-NumEnvs 1024 -Iterations 500`. Each PPO update collects 24 control steps per environment; at the defaults, 1,000 updates correspond to 98,304,000 environment steps. The physics step is 0.005 s, with one policy action every four physics steps (50 Hz). Training is headless on `cuda:0`, uses TensorBoard logging, and saves `model_0.pt`, then checkpoints at 100-update intervals and at the final update. These are **training budgets**, not guarantees of convergence.

Find the newest full-training checkpoint and play it:

```powershell
$checkpoint = Get-ChildItem 'D:\robotics\booster_train\logs\rsl_rl\k1_aist_advanced_dance' -Recurse -Filter 'model_*.pt' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
$checkpoint
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_advanced_dance.ps1 -Mode Play -Checkpoint $checkpoint
```

`Play` opens the graphical simulation for one robot and attempts real-time playback. Choose a checkpoint by watching it; the newest file is not necessarily the best dancer. To continue **the same full run** for 500 more updates, give an exact checkpoint from its `k1_aist_advanced_dance` run directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_advanced_dance.ps1 -Mode Train -Resume -Checkpoint 'D:\robotics\booster_train\logs\rsl_rl\k1_aist_advanced_dance\2026-11-09_22-01-45\model_300.pt' -Iterations 500
```

That example path was present when this report was written; substitute your chosen run/checkpoint. Do not resume the advanced task from an older MJ/AIST task or a smoke-test checkpoint. RSL-RL interprets `-Iterations 500` on resume as 500 **additional** updates after the checkpoint. The launcher rejects a resume path outside the full advanced experiment folder.

To inspect learning curves:

```powershell
& D:\robotics\e\k1\Scripts\tensorboard.exe --logdir D:\robotics\booster_train\logs\rsl_rl\k1_aist_advanced_dance
```

Open the URL TensorBoard prints. Pay particular attention to episode length, motion-tracking errors, and which termination causes resets; reward alone is not a visual-quality score. If PowerShell displays `>>` rather than `PS ...>`, press Ctrl+C to cancel the incomplete command and paste a complete single-line command.

## Retargeting a new copy of this clip

The supplied advanced reference already exists. To regenerate it from the downloaded motion and SMPL model, use the isolated retarget interpreter, then run `Prepare`. This overwrites this clip's generated reference files, so do it only when training is stopped.

```powershell
& D:\robotics\e\retarget\Scripts\python.exe D:\robotics\booster_train\scripts\aist_to_k1.py --clip gBR_sBM_cAll_d05_mBR0_ch06 --preview
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_advanced_dance.ps1 -Mode Prepare
```

Changing `--clip` creates another retargeting directory, but the advanced task will **not** automatically switch to it: the clip ID is fixed in `aist_advanced/env_cfg.py` and `k1_advanced_dance.ps1`. Do not load untrusted `.pkl` files; Python pickle deserialization can execute code.

## Method and current evidence

The retargeter uses GMR's K1 matching configuration with body names mapped to the local 22-joint Booster XML. It constrains each joint to the central 90% of its model range, limits frame-to-frame joint speed to 8 rad/s, and rejects detected robot self-penetration deeper than 1 mm. It shifts the root vertically so the lowest foot collision box contacts the floor on every frame. That last assumption is appropriate for this **upright** reference but would erase flight phases and is unsuitable for spins, jumps, hand-supported freezes, or other floorwork.

The inherited tracking environment uses flat ground, a 12 s episode, randomized robot properties, 22 joint-position actions, motion-following rewards for root/body/feet positions, orientations, and velocities, plus penalties for action changes, acceleration, torque, joint limits, and unwanted contacts. It terminates early for large root or end-effector tracking errors. PPO uses 24 steps per environment per update, actor and critic MLPs with 512/256/128 hidden units, five training epochs, four minibatches, and checkpoint interval 100. See the linked configuration files for exact coefficients.

The generated [report.json](motions/aist_k1/gBR_sBM_cAll_d05_mBR0_ch06/report.json) records 720 source frames at 60 Hz (12.0 s), a maximum retargeted joint speed of approximately 8.0 rad/s, and zero frames with detected self-penetration greater than 1 mm. The converted reference has 600 frames at 50 Hz, and its numeric arrays were checked to be finite. The new reference's peak horizontal root speed is approximately 1.79 m/s, compared with about 0.64 m/s for the previous first AIST clip. These figures characterize the **reference**, not policy performance.

The smoke test completed two PPO updates and saved a checkpoint under `k1_aist_advanced_dance_smoke`; it confirms that the pipeline starts and writes a policy, not that the robot learned the move. As checked on 2026-11-09, a full advanced run at `logs/rsl_rl/k1_aist_advanced_dance/2026-11-09_22-01-45/` had saved `model_0.pt`, `model_100.pt`, `model_200.pt`, and `model_300.pt`. This report does not claim a successful final policy; evaluate the chosen checkpoint in `Play` and record the observed tracking quality, falls, and full-clip completion in the final results section of a submitted report.

## Limitations and responsible use

Kinematic validity is not dynamic stability: the reference checks do not establish that K1 motors can produce the required torque, that the robot balances through the clip, or that feet do not slip. The policy is trained and played **in simulation**. Running it on a physical K1 would need separate export, deployment integration, hardware-specific validation, a safe test space, and an emergency-stop procedure; this guide does not authorize or validate physical deployment. The original [K1 dance guide](K1_DANCE.md) and [first AIST breakdance guide](K1_BREAKDANCE.md) document the earlier experiments.

## Sources and attribution

These are the original data, software, and method sources. Local modifications are documented in the project files linked above. Check each source's current terms before redistributing datasets, models, videos, or derived files; in particular, SMPL is not a general-purpose unrestricted asset.

| Source | Role in this project |
| --- | --- |
| [AIST++ dataset](https://google.github.io/aistplusplus_dataset/) and its [motion-only download page](https://google.github.io/aistplusplus_dataset/download.html) | Human dance clip and dataset description; the downloaded archive is the motion-only subset. The [dataset description](https://google.github.io/aistplusplus_dataset/factsfigures.html) gives its attribution and annotation license. |
| [Li et al., *AI Choreographer: Music Conditioned 3D Dance Generation with AIST++* (ICCV 2021)](https://arxiv.org/abs/2101.08779) | Publication requested by the AIST++ dataset authors for academic citation. |
| [AIST++ API](https://github.com/google/aistplusplus_api) | Official data-format and visualization reference for the SMPL annotations. |
| [SMPL body model and license](https://smpl.is.tue.mpg.de/modellicense.html) | Human body model used for skeletal reconstruction. Review its non-commercial research/education/artistic-use terms before reuse or distribution. |
| [GMR: General Motion Retargeting](https://github.com/YanjieZe/GMR) and [GMR paper](https://arxiv.org/abs/2510.02252) | Human-to-humanoid inverse-kinematics retargeting; local checkout pinned above. |
| [Booster `booster_train`](https://github.com/BoosterRobotics/booster_train) | Base K1 Isaac Lab training project and CSV conversion script. |
| [Booster `booster_assets`](https://github.com/BoosterRobotics/booster_assets) | K1 robot description and actuator assets. |
| [BeyondMimic motion-tracking code](https://github.com/HybridRobotics/whole_body_tracking) and [Liao et al., *BeyondMimic* (2025)](https://arxiv.org/abs/2508.08241) | Framework on which Booster's motion-tracking task is based; this project uses its tracking ideas, not its guided-diffusion component. |
| [Isaac Lab 2.3.2 release](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2) and [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/main/index.html) | GPU simulation/training framework and setup guidance. |
| [Isaac Sim documentation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/) | Simulator and physics runtime. |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl) | PPO implementation, runner, checkpointing, and logging. |
| [Booster `booster_deploy`](https://github.com/BoosterRobotics/booster_deploy) | Separate optional deployment project; not used or validated by this simulation report. |

For an academic bibliography, use the papers linked above in the citation format required by your course. The AIST++ authors also suggest citing the [original AIST Dance Video Database](https://google.github.io/aistplusplus_dataset/factsfigures.html) when relevant. This document records exact local inputs, software versions, commands, and observed validation; it does not substitute for measured final-policy results.
