"""Environment and PPO configs for our dances (imported after Isaac Sim starts).

Everything (robot, rewards, observations without state estimation, domain randomization,
PPO settings) is inherited unchanged from booster_train's K1 MJ_Dance_002 task; only the
reference motion and the experiment name differ.
"""

from pathlib import Path

from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg
from booster_train.tasks.manager_based.beyond_mimic.robots.k1.mj_dance_002.env_cfg import (
    PlayFlatWoStateEstimationEnvCfg,
    RoughWoStateEstimationEnvCfg,
)

from k1_dance import DANCES

MOTION_DIR = Path(__file__).resolve().parents[2] / "motions" / "k1_npz"


def motion_file(name):
    path = MOTION_DIR / f"{DANCES[name]}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Convert the CSV with booster_train's csv_to_npz.py first.")
    return str(path)


# ---- Pop1: AIST++ gPO_sBM_cAll_d10_mPO0_ch02 (12 s pop routine) --------------------------------

@configclass
class Pop1TrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop1")


@configclass
class Pop1PlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop1")


@configclass
class Pop1PPOCfg(BasePPORunnerCfg):
    max_iterations = 20000
    experiment_name = "k1_dance_pop1"


# ---- Jazz1: AIST++ gJB_sBM_cAll_d08_mJB0_ch01 (12 s ballet jazz routine) -----------------------

@configclass
class Jazz1TrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Jazz1")


@configclass
class Jazz1PlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Jazz1")


@configclass
class Jazz1PPOCfg(BasePPORunnerCfg):
    # Pop plateaued by ~5000 iterations; see deploy/README.md.
    max_iterations = 5000
    experiment_name = "k1_dance_jazz1"


# ---- Lock1: AIST++ gLO_sBM_cAll_d13_mLO0_ch01 (12 s locking routine) ---------------------------

@configclass
class Lock1TrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock1")


@configclass
class Lock1PlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock1")


@configclass
class Lock1PPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_lock1"


# ---- Jazz1Slow: Jazz1 at 2.5x slower (30 s), to learn the spins --------------------------------
# Original spins ~665 deg/s (p95) and weren't learned in 5000 iterations; slowed: ~270 deg/s.

@configclass
class Jazz1SlowTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Jazz1Slow")


@configclass
class Jazz1SlowPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Jazz1Slow")


@configclass
class Jazz1SlowPPOCfg(BasePPORunnerCfg):
    max_iterations = 10000
    experiment_name = "k1_dance_jazz1slow"


# ---- HipHop1: AIST++ gLH_sBM_cAll_d16_mLH0_ch01 (12 s LA-style hip-hop) ------------------------
# Energetic footwork (leg p99 7.2 rad/s), mild turning (93 deg/s p95), 0.5 m of travel.

@configclass
class HipHop1TrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("HipHop1")


@configclass
class HipHop1PlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("HipHop1")


@configclass
class HipHop1PPOCfg(BasePPORunnerCfg):
    max_iterations = 10000
    experiment_name = "k1_dance_hiphop1"


# ---- Routine1: Lock1 -> Pop1 -> HipHop1 chained through a neutral stance (39 s) ----------------
# Built with retarget/make_routine.py (1 s blends in/out of each clip, 0.5 s neutral holds between,
# 1 s at both ends). One policy for the whole routine: no switching between policies mid-dance.

@configclass
class Routine1TrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Routine1")


@configclass
class Routine1PlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Routine1")


@configclass
class Routine1PPOCfg(BasePPORunnerCfg):
    max_iterations = 15000
    experiment_name = "k1_dance_routine1"


# ---- Neutral-bookended dances for policy switching (Lock1N, Pop1N, HipHop1N) --------------------
# Each clip starts and ends in the neutral stance (retarget/make_routine.py --hold-ends 0.5 <clip>), so
# the deploy-side sequencer can hand over from one dance's policy to the next while standing.
# They are fine-tuned from the original dance's policy, so they share its experiment folder
# (rsl_rl --resume looks for --load_run inside the experiment folder).

@configclass
class Lock1NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock1N")


@configclass
class Lock1NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock1N")


@configclass
class Lock1NPPOCfg(BasePPORunnerCfg):
    max_iterations = 2000
    experiment_name = "k1_dance_lock1"


@configclass
class Pop1NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop1N")


@configclass
class Pop1NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop1N")


@configclass
class Pop1NPPOCfg(BasePPORunnerCfg):
    max_iterations = 2000
    experiment_name = "k1_dance_pop1"


@configclass
class HipHop1NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("HipHop1N")


@configclass
class HipHop1NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("HipHop1N")


@configclass
class HipHop1NPPOCfg(BasePPORunnerCfg):
    max_iterations = 2000
    experiment_name = "k1_dance_hiphop1"


# ---- Easy clips picked for sequencing (eval/rank_clips_for_sequencing.py), neutral-ended -------
# SJazz1N: Street Jazz gJS_sBM_cAll_d01_mJS0_ch01 (upper-body dance, easiest clip in the dataset)
# Krump1N: Krump gKR_sBM_cAll_d29_mKR0_ch02 (little turning or tilt)
# Pop2N:   Pop gPO_sBM_cAll_d10_mPO1_ch05 (starts close to neutral)
# Trained from scratch on the neutral-ended clips (retarget/make_routine.py --hold-ends 0.5 <clip>).

@configclass
class SJazz1NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz1N")


@configclass
class SJazz1NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz1N")


@configclass
class SJazz1NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_sjazz1n"


@configclass
class Krump1NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Krump1N")


@configclass
class Krump1NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Krump1N")


@configclass
class Krump1NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_krump1n"


@configclass
class Pop2NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop2N")


@configclass
class Pop2NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop2N")


@configclass
class Pop2NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_pop2n"


# ---- Second batch of easy clips (eval/rank_clips_for_sequencing.py), neutral-ended -----------------
# Pop3N:   Pop gPO_sBM_cAll_d10_mPO1_ch04 (lowest difficulty score of all clips)
# SJazz2N: Street Jazz gJS_sBM_cAll_d03_mJS3_ch02 (second Street Jazz choreography)
# Lock2N:  Lock gLO_sBM_cAll_d13_mLO2_ch02 (second Lock choreography)
# House1N: House gHO_sBM_cAll_d20_mHO5_ch04 (easiest House clip; harder than the others, ~Hip-hop level)
# Built with retarget/make_routine.py --hold-ends 0.5 <clip>. Checkpoints are saved every 250 iterations so
# the best one can be picked in MuJoCo (deploy/README.md, checkpoint sweep).


@configclass
class Pop3NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop3N")


@configclass
class Pop3NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop3N")


@configclass
class Pop3NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_pop3n"


@configclass
class SJazz2NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz2N")


@configclass
class SJazz2NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz2N")


@configclass
class SJazz2NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_sjazz2n"


@configclass
class Lock2NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock2N")


@configclass
class Lock2NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock2N")


@configclass
class Lock2NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_lock2n"


@configclass
class House1NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("House1N")


@configclass
class House1NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("House1N")


@configclass
class House1NPPOCfg(BasePPORunnerCfg):
    max_iterations = 8000
    experiment_name = "k1_dance_house1n"


# ---- Third batch of easy clips (eval/rank_clips_for_sequencing.py), neutral-ended ------------------
# SJazz3N: Street Jazz gJS_sBM_cAll_d02_mJS0_ch01 (new dancer; 3rd-easiest clip overall)
# SJazz4N: Street Jazz gJS_sBM_cAll_d03_mJS3_ch05 (new choreography)
# Lock3N:  Lock gLO_sBM_cAll_d15_mLO4_ch02 (new dancer)
# Pop4N:   Pop gPO_sBM_cAll_d10_mPO1_ch03 (new choreography; more trunk tilt and leg speed than Pop 2/3)


@configclass
class SJazz3NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz3N")


@configclass
class SJazz3NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz3N")


@configclass
class SJazz3NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_sjazz3n"


@configclass
class SJazz4NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz4N")


@configclass
class SJazz4NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("SJazz4N")


@configclass
class SJazz4NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_sjazz4n"


@configclass
class Lock3NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock3N")


@configclass
class Lock3NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Lock3N")


@configclass
class Lock3NPPOCfg(BasePPORunnerCfg):
    max_iterations = 5000
    experiment_name = "k1_dance_lock3n"


@configclass
class Pop4NTrainCfg(RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop4N")


@configclass
class Pop4NPlayCfg(PlayFlatWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = motion_file("Pop4N")


@configclass
class Pop4NPPOCfg(BasePPORunnerCfg):
    max_iterations = 6000
    experiment_name = "k1_dance_pop4n"
