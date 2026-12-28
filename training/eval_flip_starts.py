"""Paired P85GL evaluation, including the native between-button reset, without ROS."""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules["tensorflow"] = None


def screen_return(e):
    """Kinematic preview only. Clone physics state, retreat 10 cm, then interpolate joints."""
    import mujoco
    from types import SimpleNamespace
    from ros2_bridge.core.obs_core import ObsCore
    robot = e.robots[0]
    m = e.sim.model._model
    d = mujoco.MjData(m)
    d.qpos[:] = e.sim.data.qpos
    sim = SimpleNamespace(model=e.sim.model, data=SimpleNamespace(qpos=d.qpos, _data=d))
    view = SimpleNamespace(env=SimpleNamespace(sim=sim), q_idx=robot._ref_joint_pos_indexes,
                           qd_idx=robot._ref_joint_vel_indexes, eef_site=robot.eef_site_id[robot.arms[0]])
    q = d.qpos[view.q_idx].copy()
    for _ in range(50):
        q += ObsCore.joint_step(view, q, -.1*e._board_R[:, 0], np.zeros(3), .02)
    diff = robot.init_qpos - q
    diff[[0, 3, 5]] = np.angle(np.exp(1j*diff[[0, 3, 5]]))
    ids = m.dof_jntid[view.qd_idx]
    lo, hi = m.jnt_range[ids].T
    for fraction in np.linspace(0, 1, 101):
        point = q + fraction*diff
        if np.any(m.jnt_limited[ids] & ((point < lo) | (point > hi))):
            return "limit"
        collisions = ObsCore.collisions(view, point, tol=0.)
        if collisions:
            return str(collisions[0])
    return "clear"


def episode(job):
    global env
    height, name, pose, seed = job
    e = env._env
    e.base_z_range = (height, height)
    e.init_qpos = np.radians(pose)
    obs, _ = env.reset(seed=seed)
    assert abs(e._base_z-height) < 1e-6
    assert np.allclose(e.robots[0].init_qpos, e.init_qpos)
    initial = [e._board_y, e._board_z, e._base_x, *e._board_R.ravel()]
    checks = []
    if check_paths:
        original = type(e)._loop_return

        def preview():
            checks.append(screen_return(e))
            original(e)

        e._loop_return = preview
    spot = False
    for step in range(1, e.horizon + 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, trunc, info = env.step(action)
        spot |= bool(e._check_spot_collision())
        if done or trunc:
            break
    return dict(height=height, name=name, seed=seed, success=bool(info['is_success']),
                steps=step, pressed=int(sum(e._pressed)), peak=float(info['force_peak']),
                trip=bool(info['force_trip']), spot=spot, returns=int(e._loop_back),
                layout=np.round(initial, 7).tolist(), paths=checks,
                attempts=info.get('attempts'), retries=int(info['loop_retry']))


def main():
    global env, model, check_paths
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path, help="JSON array of [height_m, label, joint_degrees]")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--first", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--check-paths", action="store_true")
    parser.add_argument("--model", type=Path, default=ROOT/'models/arm_p85gl.zip')
    parser.add_argument("--quality", action="store_true", help="log per-attempt contact metrics")
    parser.add_argument("--stress", action="store_true", help="apply stage D disturbances in every episode")
    args = parser.parse_args()
    check_paths = args.check_paths
    from training.train_board import RobosuiteGymWrapper, env_kwargs_from_cfg
    from stable_baselines3 import PPO
    import torch
    torch.set_num_threads(1)
    cfg = yaml.safe_load((ROOT/'training/configs/arm_p85gl.yaml').read_text())
    cfg['action_delay_steps'] = args.delay
    cfg['force_guard'].update(lo=28.5, hi=50.)
    kwargs = env_kwargs_from_cfg(cfg)
    if args.quality or args.stress:
        from training.flip_train import settings
        from training.flip_env import LoggedGym
        experiment = settings('A')['experiment']
        experiment['sample_starts'] = False
        if args.stress:
            experiment['disturbances'] = dict(settings('D')['experiment']['disturbances'], probability=1.)
        env = LoggedGym(kwargs, experiment)
    else:
        env = RobosuiteGymWrapper(kwargs)
    model = PPO.load(args.model, device='cpu')
    poses = json.loads(args.poses.read_text())
    jobs = [(h, name, q, seed) for seed in range(args.first, args.first+args.n)
            for h, name, q in poses]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for record in pool.imap_unordered(episode, jobs):
            print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
