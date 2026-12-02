# K1 dance training

This setup uses the existing Booster BeyondMimic PPO implementation and the supplied
`booster_assets/motions/K1/k1_mj2_seg1.npz` reference: 1,261 frames at 50 Hz (25.22 seconds),
with movement in both arms and legs. A reference clip is not a trained policy.
No pretrained policy checkpoint was found in this project before setup.

Validation on November 9, 2026: the 32-environment, two-update smoke test completed
on the RTX 5090 and saved a loadable checkpoint with finite policy weights at
`logs/rsl_rl/k1_dance_smoke/2026-11-09_19-54-56/model_1.pt`.
The earlier `k1_dance_starter/2026-11-09_19-52-52` run is also only a two-update test,
created before fixing the existing CLI experiment-name override. Neither run is a
finished dancer. Full training and visual playback evaluation have not been completed.

The new `Booster-K1-Dance-Starter-v0` task trains on flat ground without interval pushes,
using the existing K1 actuators, motion observations, rewards and PPO architecture.
Other existing training randomization remains enabled. The original MJ dance task is
still available. This starter follows the supplied full-body clip, not the proposed
hand-authored planted-foot routine.

## Run from PowerShell

The launcher uses the existing Python environment and sources under `D:\robotics`.
It supplies corrected import paths for the relocated installation only while running;
it does not repair the old editable installations or junctions globally. `ExecutionPolicy
Bypass` below applies to this PowerShell process, not to the machine's saved policy.

First check that simulation, learning and checkpoint saving work (32 robots, two PPO updates):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode Smoke
```

Train a new policy (1,024 robots, up to 20,000 updates):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode Train
```

Checkpoints are saved every 100 updates and at normal completion in
`D:\robotics\booster_train\logs\rsl_rl\k1_dance_starter\<run>\model_*.pt`.
Smoke-test checkpoints are stored separately under `k1_dance_smoke` and are not
trained dancers. Training duration and final quality must be measured; the iteration
budget is a starting point, not a guarantee of a successful dance.

Watch a saved checkpoint in Isaac Sim (replace the example path):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode Play -Checkpoint 'D:\robotics\booster_train\logs\rsl_rl\k1_dance_starter\<run>\model_1000.pt'
```

Playback starts the reference at frame zero, disables observation noise and the
configured material/pose/gain randomization, and permits the full clip to play before
the episode timeout. Falls or excessive tracking errors still reset the robot.
The existing play script also exports the policy.

Resume a training checkpoint (Iterations is the number of additional updates):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode Train -Resume -Checkpoint 'D:\robotics\booster_train\logs\rsl_rl\k1_dance_starter\<run>\model_1000.pt' -Iterations 5000
```

Use `-NumEnvs 512` if GPU memory is tight. Stop with Ctrl+C, then resume from the last
saved checkpoint; an interruption may lose updates after the most recent save.
Evaluate full-clip completion and arm/foot tracking in playback, not reward alone.
These commands train and play in simulation; physical-robot deployment is a separate step.
