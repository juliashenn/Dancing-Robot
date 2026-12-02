from isaaclab.utils import configclass
from booster_train.tasks.manager_based.beyond_mimic.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class PPORunnerCfg(BasePPORunnerCfg):
    max_iterations = 20000
    experiment_name = "k1_mj_dance_002"


@configclass
class DanceStarterPPORunnerCfg(PPORunnerCfg):
    experiment_name = "k1_dance_starter"
    save_interval = 100


@configclass
class AistBreakdancePPORunnerCfg(DanceStarterPPORunnerCfg):
    experiment_name = 'k1_aist_breakdance'
