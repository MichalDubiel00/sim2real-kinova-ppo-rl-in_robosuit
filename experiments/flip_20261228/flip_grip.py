"""Simulation-only Robotiq 85 diagnostics for the FLIP experiment tree."""
import argparse
import json
import multiprocessing as mp
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from training import eval_flip_e as fe, flip_env
from training.flip_train import BASE
import mujoco as mj
import numpy as np

PREFIX = "gripper0_right_"
SIDES = ("left", "right")
JOINTS = ("finger_joint", "left_inner_finger_joint", "left_inner_knuckle_joint",
          "right_outer_knuckle_joint", "right_inner_finger_joint", "right_inner_knuckle_joint")
MEASURED = 0.7895196676254272
MEASURED_MODES = ("raw79", "rigid79", "motor79", "tendon79", "pairs79")
SIGNS = np.array([1., -1., 1.]*2)
DRIVES = [0, 3]
# Additional joint spring [Nm/rad], viscous damping [Nm s/rad].
SPRINGS = {"soft": (20., .15), "medium": (60., .30), "firm": (120., .55)}


class GripBoard(flip_env.FlipBoard):
    def _load_model(self):
        super()._load_model()
        self.mode = self.exp["grip_mode"]
        angle = MEASURED if self.mode in MEASURED_MODES else .8
        self.closed = angle * SIGNS
        self.spring = SPRINGS.get("firm" if self.mode == "motor79" else self.mode)
        if self.mode in ("stock", "lock", "raw79"):
            return
        # Nominal q=[.8,-.8,.8] gives q1-3*q2+q3=4, outside the stock [-1,1].
        # Keep tendon stiffness and range width, centre both on the new rest pose.
        tendons = () if self.mode == "pairs79" else ("finger1_12_cpl", "finger2_12_cpl")
        for n in tendons:
            tendon = self.model.tendon.find(f"fixed[@name='{PREFIX}{n}']")
            if tendon is None:
                raise ValueError(f"Unknown gripper tendon {n}")
            length = 5 * angle
            tendon.set("range", f"{length-1} {length+1}")
            tendon.set("springlength", str(length))
        # At the nominal angle the two adjacent links overlap by 11.32 mm per side.
        for side in (() if self.mode == "tendon79" else SIDES):
            ET.SubElement(self.model.contact, "exclude", body1=PREFIX+side+"_inner_finger",
                          body2=PREFIX+side+"_inner_knuckle")
        if self.spring:
            k, b = self.spring
            for joint, rest in zip(JOINTS, self.closed):
                element = self.model.worldbody.find(f".//joint[@name='{PREFIX}{joint}']")
                element.attrib.update(stiffness=str(k), damping=str(b), springref=str(rest))

    def _reset_internal(self):
        super()._reset_internal()
        m, d = self.sim.model._model, self.sim.data._data
        joints = [m.joint(PREFIX+n).id for n in JOINTS]
        self.qg, self.vg = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.tips = [m.geom(PREFIX+s+"_fingertip_collision").id for s in SIDES]
        self.site = self.robots[0].eef_site_id["right"]
        self.latches = []
        self.snapshot = None
        if self.spring or self.mode in MEASURED_MODES:
            # Give all measured-angle variants the same initial pose.
            d.qpos[self.qg], d.qvel[self.vg] = self.closed, 0.
            self.sim.forward()
            if self.spring and (not np.allclose(d.ten_length, 5*self.closed[0])
                                or not np.allclose(m.qpos_spring[self.qg], self.closed)):
                raise ValueError("Unexpected spring configuration")

    def tip_frame(self):
        d = self.sim.data._data
        return 1000*(d.geom_xpos[self.tips]-d.site_xpos[self.site]) @ d.site_xmat[self.site].reshape(3,3)

    def _limited_integration(self, fn):
        integrate = super()._limited_integration(fn)
        def record(*args, **kwargs):
            d = self.sim.data._data
            save = getattr(self, "snapshot", None)
            q = d.qpos.copy()  # MuJoCo collision coordinates precede integration
            result = integrate(*args, **kwargs)
            if self.metrics is None or not hasattr(self, "qg"):
                return result
            if self.mode == "motor79":
                d.qpos[self.qg[DRIVES]], d.qvel[self.vg[DRIVES]] = MEASURED, 0.
            elif self.mode in ("lock", "aligned_lock", *MEASURED_MODES):
                d.qpos[self.qg], d.qvel[self.vg] = self.closed, 0.
            t = self._target_btn()
            if self.metrics["fresh_latch"] and t not in self.latches:
                self.latches.append(t)
                normal = np.asarray(self.BUTTON_FACES[t][1])
                normal = normal/np.linalg.norm(normal)
                delta = d.site_xpos[self.site]-d.site_xpos[self._btn_top_ids[t]]
                aim = 1000*np.linalg.norm(delta-normal*(normal @ delta))
                self.metrics.update(latch_aim_mm=float(aim), latch_tip_xyz_mm=self.tip_frame().tolist(),
                                    latch_gripper_q=q[self.qg].tolist())
                if save and t == save[1]:
                    path = save[0]
                    mj.mj_saveModel(self.sim.model._model, str(path.with_suffix(".mjb")), None)
                    np.savez(path.with_suffix(".npz"), q=q, target=t, site=self.site, tips=self.tips,
                             tops=d.site_xpos[self._btn_top_ids], grip=d.site_xpos[self.site],
                             tip_xyz=self.tip_frame(), aim=aim, radius=self.metrics["latch_radius_mm"],
                             force=np.linalg.norm(self._force))
                    self.snapshot = None
            return result
        return record


def make(mode):
    cfg = fe.settings("C")
    cfg.update(action_delay_steps=0, random_order=False)
    cfg["experiment"].update(sample_starts=False, precision={}, grip_mode=mode)
    with patch.object(flip_env, "FlipBoard", GripBoard):
        return flip_env.LoggedGym(fe.env_kwargs_from_cfg(cfg), cfg["experiment"])


def episode(job):
    model, mode, seed, height, capture = job
    if (mode, bool(height)) not in envs:
        envs[mode, bool(height)] = make(mode)
    env = envs[mode, bool(height)]
    e = env._env
    if height:
        h, name, pose = next(row for row in fe.STARTS if round(100*row[0]) == height)
        e.base_z_range, e.init_qpos = (h,h), np.radians(pose)
    obs, _ = env.reset(seed=seed)
    layout = np.round([e._base_z, e._board_y, e._board_z, e._base_x, *e._board_R.ravel()], 8)
    if capture:
        e.snapshot = (Path(capture), 3)
    tips = []
    for step in range(1, (e.horizon if height else 1200)+1):
        a, _ = models[model].predict(obs, deterministic=True)
        obs, _, done, trunc, info = env.step(a)
        tips.append(e.tip_frame())
        if done or trunc:
            break
    return dict(model=model, mode=mode, seed=seed, height=height, layout=layout.tolist(),
                steps=step, latched=sum(map(int, e._btn_latched)), credited=int(sum(e._pressed)),
                success=bool(info["is_success"]), trip=bool(info["force_trip"]),
                peak=float(info["force_peak"]), tips_mean=np.mean(tips,0).tolist(),
                tips_sq=np.mean(np.square(tips),0).tolist(), attempts=e.attempts)


def run(args):
    global models, envs
    envs = {}
    fe.torch.set_num_threads(1)
    models = {n:fe.PPO.load(BASE if n=="P85GL" else fe.checkpoint(n),device="cpu") for n in args.models}
    jobs = [(n,m,s,h,str(args.output.parent/"latch") if args.snapshot and s==args.first and h==20
             and n=="E2" and m=="stock" else None)
            for s in range(args.first,args.first+args.n) for h in args.heights for n in args.models for m in args.modes]
    with args.output.open("x") as stream, mp.get_context("fork").Pool(args.workers) as pool:
        for i,row in enumerate(pool.imap(episode,jobs,chunksize=1),1):
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            if i%10==0 or i==len(jobs):
                print(i,len(jobs),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--models", nargs="+", default=["P85GL","E2"], choices=["P85GL","E2","C","D"])
    cli.add_argument("--modes", nargs="+", choices=["stock","lock","aligned_lock",*SPRINGS,*MEASURED_MODES],
                     default=["stock","lock","aligned_lock",*SPRINGS])
    cli.add_argument("--first", type=int, default=17000)
    cli.add_argument("--n", type=int, default=6)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--heights", type=int, nargs="+", choices=[0,20,40,62], default=[0],
                     help="0 reproduces the original probe's default pose and sampled height")
    cli.add_argument("--snapshot",action="store_true")
    run(cli.parse_args())
