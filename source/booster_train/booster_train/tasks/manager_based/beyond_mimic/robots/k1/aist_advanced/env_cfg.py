"""Tracking configuration for the longer-travel AIST++ Break clip."""

from pathlib import Path

from isaaclab import sim as sim_utils
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.terrains import TerrainImporter
from isaaclab.utils import configclass
from booster_assets import BOOSTER_ASSETS_DIR

from booster_train.tasks.manager_based.beyond_mimic.robots.k1.mj_dance_002.env_cfg import (
    AistBreakdanceEnvCfg,
    AistBreakdancePlayEnvCfg,
)

CLIP = "gBR_sBM_cAll_d05_mBR0_ch06"


class ReferenceJointPositionAction(JointPositionAction):
    """Apply the policy's joint position corrections around the motion reference."""

    def process_actions(self, actions):
        motion = self._env.command_manager.get_term("motion")
        self._offset = motion.joint_pos[:, self._joint_ids]
        super().process_actions(actions)


class LocalFlatTerrainImporter(TerrainImporter):
    """Spawn flat collision terrain without fetching the grid asset."""

    def import_ground_plane(self, name, size=(2.0e6, 2.0e6)):
        prim_path = f"{self.cfg.prim_path}/{name}"
        ground = sim_utils.CuboidCfg(
            size=(*size, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=self.cfg.physics_material,
        )
        ground.func(prim_path, ground, translation=(0.0, 0.0, -0.5))
        self.terrain_prim_paths.append(prim_path)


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
