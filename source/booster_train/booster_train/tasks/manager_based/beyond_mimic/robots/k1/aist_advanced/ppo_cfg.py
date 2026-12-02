"""Separate checkpoint namespace for the advanced K1 dance."""

from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.robots.k1.mj_dance_002.ppo_cfg import (
    AistBreakdancePPORunnerCfg,
)


@configclass
class AdvancedDancePPORunnerCfg(AistBreakdancePPORunnerCfg):
    experiment_name = "k1_aist_advanced_dance"
