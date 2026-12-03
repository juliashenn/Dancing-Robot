"""Pre-flight check for the real K1: run this on the robot before the first dance.

From the booster_deploy folder on the robot, after activating .venv and sourcing ROS 2:

    python -m tasks.k1_dance.preflight

Checks the Python packages, the robot's ROS 2 interface, that every k1_dance task registers, and that every
library model and motion loads and runs. It does not move the robot. Prints PASS/FAIL per check and a
summary; anything marked FAIL must be fixed before running a dance.
(booster_deploy imports every module under tasks/, so nothing here runs unless the file is executed.)
"""

import importlib
import os
import pkgutil
import sys

EXPECTED_ROBOT_TASKS = [
    "k1_dance_lib_sjazz_robot", "k1_dance_lib_lock_robot", "k1_dance_lib_pop2_robot",
    "k1_dance_lib_krump_robot", "k1_routine_easy_three_robot", "k1_routine_new_four_robot",
    "k1_routine_all_ten_robot",
]


def main():
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")

    def warn(name, detail):
        print(f"[WARN] {name}: {detail}")

    if not os.path.isdir("tasks") or not os.path.isfile(os.path.join("scripts", "deploy.py")):
        print("Run this from the booster_deploy folder (the one containing scripts/ and tasks/).")
        sys.exit(1)
    sys.path.insert(0, ".")

    check("python >= 3.10", sys.version_info >= (3, 10), sys.version.split()[0])
    for mod in ("torch", "numpy", "scipy", "yaml"):
        try:
            m = importlib.import_module(mod)
            check(f"import {mod}", True, getattr(m, "__version__", ""))
        except Exception as e:
            check(f"import {mod}", False, f"{e}  -> activate .venv, then: python -m pip install -r requirements.txt")

    try:
        import rclpy  # noqa: F401
        from booster_interface.msg import LowCmd, LowState  # noqa: F401
        check("ROS 2 + booster_interface", True)
    except Exception as e:
        check("ROS 2 + booster_interface", False,
              f"{e}  -> source /opt/booster/BoosterRos2Interface/install/setup.bash (after activating .venv)")
    try:
        import evdev  # noqa: F401
        check("import evdev (remote controller)", True)
    except Exception as e:
        warn("import evdev (remote controller)", f"{e}; the keyboard ('x', 'r') still works")

    # Register tasks the same way scripts/deploy.py does.
    try:
        import tasks as tasks_pkg
        for info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
            if info.name != __name__:
                importlib.import_module(info.name)
        from booster_deploy.utils.registry import list_tasks
        names = set(list_tasks())
        missing = [t for t in EXPECTED_ROBOT_TASKS if t not in names]
        ours = sorted(n for n in names if n.startswith("k1_") and n.endswith("_robot"))
        check("k1_dance tasks registered", not missing,
              f"{len(ours)} robot tasks" + (f"; missing {missing}" if missing else ""))
    except Exception as e:
        check("k1_dance tasks registered", False,
              f"{type(e).__name__}: {e}  -> is deploy/k1_dance_deploy copied to tasks/k1_dance, "
              "and is booster_deploy at commit 7bb1462?")
        names = set()

    try:
        import numpy as np
        import torch
        from tasks.k1_dance import DANCE_LIBRARY, _HERE
        for dance, (model_rel, motion_rel) in DANCE_LIBRARY.items():
            model_path, motion_path = os.path.join(_HERE, model_rel), os.path.join(_HERE, motion_rel)
            if not os.path.exists(model_path):
                warn(f"dance {dance}", f"model {model_rel} not present (dance not in this package)")
                continue
            try:
                m = torch.jit.load(model_path, map_location="cpu")
                n_in = next(p for p in m.parameters() if p.dim() == 2).shape[1]
                with torch.no_grad():
                    out = m(torch.zeros(1, n_in))
                d = np.load(motion_path)
                ok = (tuple(out.shape) == (1, 22) and bool(torch.isfinite(out).all())
                      and d["joint_pos"].shape[1] == 22)
                secs = d["joint_pos"].shape[0] / float(d["fps"][0])
                check(f"dance {dance}", ok, f"model {model_rel} ({n_in} obs -> {tuple(out.shape)[1]} actions), "
                                            f"motion {secs:.1f} s")
            except Exception as e:
                check(f"dance {dance}", False, f"{type(e).__name__}: {e}")
    except Exception as e:
        check("load models and motions", False, f"{type(e).__name__}: {e}")

    n_fail = results.count(False)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed." +
          (" Fix the FAIL lines before running a dance." if n_fail else
           " Ready: start with  python scripts/deploy.py --task k1_dance_lib_sjazz_robot"))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
