"""Retarget official AIST++ SMPL clips to the local K1 using GMR.

Run with e/retarget/Scripts/python.exe. Outputs are kinematic references,
not learned controllers. Only load pickle files from trusted dataset sources.
"""
from __future__ import annotations

import argparse
import inspect
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
NAMES = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee',
         'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
         'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar',
         'head', 'left_shoulder', 'right_shoulder', 'left_elbow',
         'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand']
BODY_MAP = {'Trunk': 'trunk', 'Head_2': 'aahead_pitch_link',
            'Left_Hip_Yaw': 'left_hip_yaw_link', 'Right_Hip_Yaw': 'right_hip_yaw_link',
            'Left_Shank': 'left_knee_pitch_link', 'Right_Shank': 'right_knee_pitch_link',
            'Left_Arm_3': 'left_elbow_pitch_link', 'Right_Arm_3': 'right_elbow_pitch_link',
            'left_hand_link': 'left_elbow_yaw_link', 'right_hand_link': 'right_elbow_yaw_link',
            'left_foot_link': 'left_ankle_roll_link', 'right_foot_link': 'right_ankle_roll_link'}


def load_skeleton(model_path):
    # The official legacy model stores Chumpy arrays. Compatibility is local to this process.
    if not hasattr(inspect, 'getargspec'):
        inspect.getargspec = inspect.getfullargspec
    for name, value in {'bool': bool, 'int': int, 'float': float, 'complex': complex,
                        'object': object, 'str': str, 'unicode': str}.items():
        if name not in np.__dict__:
            setattr(np, name, value)
    with model_path.open('rb') as stream:
        model = pickle.load(stream, encoding='latin1')
    template = np.asarray(model['v_template'])
    joints = np.asarray(model['J_regressor'] @ template)
    tree = model['kintree_table']
    index = {int(v): i for i, v in enumerate(tree[1])}
    parents = [-1] + [index[int(v)] for v in tree[0, 1:]]
    return joints, parents


def reconstruct(path, rest, parents):
    with path.open('rb') as stream:
        motion = pickle.load(stream)
    poses = np.asarray(motion['smpl_poses']).reshape(-1, 24, 3)
    scale = float(np.asarray(motion['smpl_scaling']).item())
    trans = np.asarray(motion['smpl_trans']) / scale
    if scale <= 0 or not all(np.isfinite(x).all() for x in (poses, trans)):
        raise ValueError('Invalid motion parameters')
    rotations = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    positions = np.empty((len(poses), 24, 3))
    global_rot = np.empty_like(rotations)
    positions[:, 0] = rest[0] + trans
    global_rot[:, 0] = rotations[:, 0]
    for j in range(1, 24):
        p = parents[j]
        positions[:, j] = positions[:, p] + np.einsum('nij,j->ni', global_rot[:, p], rest[j] - rest[p])
        global_rot[:, j] = global_rot[:, p] @ rotations[:, j]
    return positions, global_rot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', default='gBR_sBM_cAll_d04_mBR0_ch01')
    parser.add_argument('--scan', action='store_true')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--up-axis', choices=['y', 'z'], default='y')
    parser.add_argument('--max-joint-speed', type=float, default=8.0)
    args = parser.parse_args()
    models = list((ROOT / 'datasets/body_models').rglob('basicmodel_m_lbs*.pkl'))
    if len(models) != 1:
        raise ValueError(f'Expected one male SMPL model, found {len(models)}')
    rest, parents = load_skeleton(models[0])
    dataset = ROOT / 'datasets/aistplusplus'
    if args.scan:
        for path in sorted(dataset.glob('gBR*.pkl')):
            pos, rot = reconstruct(path, rest, parents)
            head_vector = pos[:, 15] - pos[:, 0]
            print(path.stem, 'seconds', round(len(pos)/60, 2),
                  'head_minus_pelvis_mean', head_vector.mean(0).round(3).tolist(),
                  'root_span', np.ptp(pos[:, 0], axis=0).round(3).tolist())
        return

    import mujoco as mj
    import mink
    sys.path.insert(0, str(ROOT / 'GMR'))
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT

    output = ROOT / 'booster_train/motions/aist_k1' / args.clip
    output.mkdir(parents=True, exist_ok=True)
    source = dataset / (args.clip + '.pkl')
    pos, rot = reconstruct(source, rest, parents)
    # AIST world is Y-up; transform positions AND global orientations to Z-up.
    basis = Rotation.from_euler('x', 90, degrees=True).as_matrix() if args.up_axis == 'y' else np.eye(3)
    pos = np.einsum('ij,nkj->nki', basis, pos)
    rot = basis @ rot
    pos[:, :, :2] -= pos[0, 0, :2].copy()
    # One constant floor alignment preserves jumps and changing support height.
    floor = np.percentile(pos[:, [7, 8, 10, 11], 2].min(axis=1), 5)
    pos[:, :, 2] -= floor
    quats = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(-1, 24, 4)

    config = json.loads((ROOT / 'GMR/general_motion_retargeting/ik_configs/smplx_to_k1.json').read_text())
    config['robot_root_name'] = 'trunk'
    for table in ('ik_match_table1', 'ik_match_table2'):
        config[table] = {BODY_MAP[k]: v for k, v in config[table].items()}
    config_path = output / 'ik_config.json'
    config_path.write_text(json.dumps(config, indent=2))
    IK_CONFIG_DICT['smplx']['booster_k1'] = config_path
    ROBOT_XML_DICT['booster_k1'] = ROOT / 'booster_assets/robots/K1/K1_22dof.xml'
    retarget = GeneralMotionRetargeting('smplx', 'booster_k1', verbose=False)
    retarget.model.opt.timestep = 1 / 60
    # Restrict the IK references to the same soft joint limits used in training.
    limited = retarget.model.jnt_limited.astype(bool)
    limits = retarget.model.jnt_range[limited].copy()
    midpoint = limits.mean(axis=1)
    half = np.diff(limits, axis=1).ravel() * 0.45
    retarget.model.jnt_range[limited] = np.column_stack((midpoint-half, midpoint+half))
    position_limit = mink.ConfigurationLimit(retarget.model)
    collision_geoms = [i for i in range(retarget.model.ngeom)
                       if retarget.model.geom_bodyid[i] != 0
                       and (retarget.model.geom_contype[i] or retarget.model.geom_conaffinity[i])]
    collision_limit = mink.CollisionAvoidanceLimit(
        retarget.model, geom_pairs=[(collision_geoms, collision_geoms)],
        minimum_distance_from_collisions=0.008, collision_detection_distance=0.04)
    retarget.ik_limits = [position_limit, collision_limit]
    static_lower, static_upper = position_limit.lower.copy(), position_limit.upper.copy()
    if args.max_joint_speed <= 0:
        raise ValueError('max-joint-speed must be positive')
    trajectory = []
    for frame in range(len(pos)):
        human = {name: (pos[frame, j].copy(), quats[frame, j].copy()) for j, name in enumerate(NAMES)}
        if frame == 0:
            for _ in range(20):
                retarget.retarget(human)
        else:
            # Bound total displacement across ALL IK iterations for this video frame.
            previous = trajectory[-1]
            step = args.max_joint_speed / 60
            position_limit.lower[7:] = np.maximum(static_lower[7:], previous[7:] - step)
            position_limit.upper[7:] = np.minimum(static_upper[7:], previous[7:] + step)
        trajectory.append(retarget.retarget(human))
        if frame % 120 == 0:
            print(f'Retargeted {frame}/{len(pos)}', flush=True)
    qpos = np.asarray(trajectory)
    if not np.isfinite(qpos).all():
        raise ValueError('Retargeting produced non-finite values')
    # This first upright-footwork reference keeps one sole on the floor each frame.
    # Do not use this contact assumption for jumps or floorwork.
    data = mj.MjData(retarget.model)
    foot_ids = [mj.mj_name2id(retarget.model, mj.mjtObj.mjOBJ_BODY, n) for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
    foot_geoms = [i for i in range(retarget.model.ngeom) if retarget.model.geom_bodyid[i] in foot_ids
                  and retarget.model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX]
    if not foot_geoms:
        raise ValueError('No box foot collision geometry found')
    bottom = []
    for q in qpos:
        data.qpos[:] = q
        mj.mj_forward(retarget.model, data)
        bottom.append(min(data.geom_xpos[g, 2] - np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ retarget.model.geom_size[g] for g in foot_geoms))
    qpos[:, 2] -= np.asarray(bottom)
    penetration_frames = 0
    worst_penetration = 0.0
    for q in qpos:
        data.qpos[:] = q
        mj.mj_forward(retarget.model, data)
        distances = [c.dist for c in data.contact
                     if retarget.model.geom_bodyid[c.geom1] != 0
                     and retarget.model.geom_bodyid[c.geom2] != 0]
        deepest = min(distances, default=0.0)
        worst_penetration = min(worst_penetration, deepest)
        penetration_frames += deepest < -0.001
    if penetration_frames:
        raise ValueError(f'Self-penetration exceeds 1mm in {penetration_frames} frames; reference rejected')
    if np.any(qpos[:, 7:] < static_lower[7:] - 1e-5) or np.any(qpos[:, 7:] > static_upper[7:] + 1e-5):
        raise ValueError('Reference exceeds soft joint position limits')
    names = [mj.mj_id2name(retarget.model, mj.mjtObj.mjOBJ_JOINT, j) for j in range(1, retarget.model.njnt)]
    csv_data = np.column_stack((qpos[:, :3], qpos[:, [4, 5, 6, 3]], qpos[:, 7:]))
    np.savetxt(output / 'motion.csv', csv_data, delimiter=',', header=','.join(['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'] + names), comments='')
    np.savez(output / 'preview.npz', qpos=qpos, human_pos=pos, fps=60)
    report = {'source': str(source), 'frames': len(qpos), 'fps': 60, 'seconds': len(qpos)/60,
              'up_axis': args.up_axis, 'human_model': str(models[0]), 'joint_names': names,
              'max_joint_speed_rad_s': float(np.abs(np.diff(qpos[:, 7:], axis=0)*60).max()),
              'grounding': 'Per-frame lowest foot-box support; upright footwork only, no flight phase',
              'foot_bottom_span_m_before_alignment': float(np.ptp(bottom)),
              'self_penetration_frames_over_1mm': int(penetration_frames),
              'worst_self_contact_distance_m': float(worst_penetration),
              'note': 'Kinematic retarget only. Not a trained policy or proof of dynamic feasibility.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if args.preview:
        import imageio.v2 as imageio
        renderer = mj.Renderer(retarget.model, height=480, width=640)
        camera = mj.MjvCamera()
        camera.distance = 2.6
        camera.azimuth = 135
        camera.elevation = -15
        with imageio.get_writer(output / 'reference.mp4', fps=30) as writer:
            for frame_index, q in enumerate(qpos[::2]):
                data.qpos[:] = q
                mj.mj_forward(retarget.model, data)
                camera.lookat[:] = [q[0], q[1], 0.5]
                renderer.update_scene(data, camera=camera)
                pixels = renderer.render()
                writer.append_data(pixels)
                if frame_index in (0, 60, 120, 180, 240, 300):
                    imageio.imwrite(output / f'frame_{frame_index:03d}.png', pixels)
        renderer.close()


if __name__ == '__main__':
    main()
