# AIST++ breakdance starter

The first prepared clip is `gBR_sBM_cAll_d04_mBR0_ch01`: 12 seconds of upright
breakdance footwork with arms. It is not a windmill/headspin/floorwork reference.
The downloaded motion and SMPL archives remain in `D:\robotics\datasets`.

Preview the target by opening:

`motions/aist_k1/gBR_sBM_cAll_d04_mBR0_ch01/reference.mp4`

This video replays joint poses; it is NOT a learned policy or a dynamic simulation.

## Train

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode Train -Dance Breakdance -NumEnvs 4096 -Iterations 1000
```

This starts a fresh policy, using the same BeyondMimic implementation as the MJ
dance. Checkpoints save every 100 updates under
`logs/rsl_rl/k1_aist_breakdance/<run>/model_*.pt`. Existing MJ training and checkpoints
are separate. The iteration count is an initial experiment, not a promise of convergence.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode Play -Dance Breakdance -Checkpoint 'D:\robotics\booster_train\logs\rsl_rl\k1_aist_breakdance\<run>\model_600.pt'
```

To resume, use `-Mode Train -Dance Breakdance -Resume -Checkpoint <path>`.
The chosen checkpoint must be from this dance's experiment folder. Run `-Mode Smoke
-Dance Breakdance` for a two-update plumbing test; those checkpoints go to
`k1_aist_breakdance_smoke` and are not trained dancers.

## Conversion details and limitations

- Reconstructs standard SMPL joints from the downloaded male model with zero shape
  coefficients, consistent with the official AIST++ visualization example. The
  archive includes this model as well as female and neutral models.
- Divides AIST translation by its fitted scale to recover body-model units. Converts
  Y-up to Z-up for BOTH global positions and rotations.
- Uses GMR's K1 matching weights and orientation offsets, mapped to the local K1
  XML body names. Retargeting runs against the actual local 22-joint model.
- Enforces 90% joint position ranges, a maximum per-frame joint speed of 8 rad/s,
  and self-collision avoidance. Original human poses may be adapted to satisfy these.
- Adjusts root height so the lowest foot collision box touches the floor each frame.
  This is an explicit upright-footwork assumption. Do NOT use it for jumps, hand
  support, freezes or other floorwork; those need different contact handling.
- Isaac Sim generates body transforms and velocities at the training control rate
  of 50 Hz (600 frames), stored as `motion.npz`. The current task uses the usual
  foot/elbow tracking rewards and error-based resets.
- Joint-speed and collision checks do not establish torque feasibility, balance,
  absence of foot sliding, or success of a trained policy. Full training and playback
  evaluation are still required.

The retargeting environment is `D:\robotics\e\retarget`. It shares read-only access
to the base environment's packages, with new dependencies installed locally. Use
the original K1 interpreter for Isaac Sim, not this retargeting interpreter.
GMR source is at `D:\robotics\GMR`, commit
`25f56db79ac411258b377b6d4ccba0c8ff3372ac`.

Regenerate the default reference and preview:

```powershell
& D:\robotics\e\retarget\Scripts\python.exe D:\robotics\booster_train\scripts\aist_to_k1.py --preview
powershell -NoProfile -ExecutionPolicy Bypass -File D:\robotics\booster_train\k1_dance.ps1 -Mode PrepareBreakdance
```

`aist_to_k1.py --scan` summarizes the downloaded breakdance clips. A different
`--clip` creates a separate output directory; it does not automatically change the
registered training task. Never regenerate a reference while training on it.

Validation: reconstructed SMPL joint positions matched the SMPL library on the first
four frames to less than 0.000001 m. The corrected 720-frame MuJoCo reference had
no detected self-contact penetration; joint speeds were bounded to 8 rad/s. The
Isaac reference has finite state arrays and normalized quaternions. Short training
tests validate pipeline operation, not dance quality.

Sources: https://google.github.io/aistplusplus_dataset/ and
https://github.com/YanjieZe/GMR . Retain the original dataset/model licenses with
the downloaded files. Body-model files are not copied into this project.
