"""Tracking configuration for the longer-travel AIST++ Break clip."""

from pathlib import Path

from isaaclab.utils import configclass
from booster_assets import BOOSTER_ASSETS_DIR

from booster_train.tasks.manager_based.beyond_mimic.robots.k1.mj_dance_002.env_cfg import (
    AistBreakdanceEnvCfg,
    AistBreakdancePlayEnvCfg,
)

CLIP = "gBR_sBM_cAll_d05_mBR0_ch06"


def advanced_reference() -> str:
    path = (Path(BOOSTER_ASSETS_DIR).parent / "booster_train" / "motions" / "aist_k1"
            / CLIP / "motion.npz")
    if not path.is_file():
        raise FileNotFoundError(f"Prepare the advanced dance motion first: {path}")
    return str(path)


@configclass
class AdvancedDanceEnvCfg(AistBreakdanceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = advanced_reference()


@configclass
class AdvancedDancePlayEnvCfg(AistBreakdancePlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = advanced_reference()
