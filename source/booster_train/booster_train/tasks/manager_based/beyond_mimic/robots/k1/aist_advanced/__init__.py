"""A harder, independent K1 AIST++ breakdance task."""

import gymnasium as gym

for suffix, cfg in (("", "AdvancedDanceEnvCfg"), ("-Play", "AdvancedDancePlayEnvCfg")):
    gym.register(
        id=f"Booster-K1-AIST-Advanced-Dance-v0{suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg:AdvancedDancePPORunnerCfg",
        },
    )
