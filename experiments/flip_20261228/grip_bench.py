"""Offline-only single-finger static deflection test. The arm is a fixed fixture."""
import csv
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from training.flip_grip import make, SPRINGS, DRIVES, SIDES


def measure(mode):
    env = make(mode)
    env.reset(seed=17000)
    e = env._env
    m, d = e.sim.model._model, e.sim.data._data
    q0 = d.qpos.copy()
    fixed = np.setdiff1d(np.arange(m.nq), e.qg)
    vf = np.setdiff1d(np.arange(m.nv), e.vg)
    if mode == "motor79":
        fixed = np.r_[fixed, e.qg[DRIVES]]
        vf = np.r_[vf, e.vg[DRIVES]]
    grip_act = np.asarray(e.robots[0]._ref_joint_gripper_actuator_indexes["right"])
    def advance(i, load):
        d.qfrc_applied[:] = 0.
        f = d.site_xmat[e.site].reshape(3,3) @ load
        mj.mj_applyFT(m,d,f,np.zeros(3),d.geom_xpos[i],m.geom_bodyid[i],d.qfrc_applied)
        mj.mj_step(m,d)
        d.qpos[fixed], d.qvel[vf] = q0[fixed], 0.
        mj.mj_forward(m,d)

    for idx, tip in enumerate(e.tips):
        for direction, unit in (("axial",[0,0,-1]),("outward",[1-2*idx,0,0])):
            mj.mj_resetData(m,d)
            d.qpos[:]=q0
            d.qpos[e.qg]=e.closed
            d.ctrl[grip_act]=.8
            mj.mj_forward(m,d)
            rest=e.tip_frame()[idx]
            length=d.ten_length.copy()
            penetration=max([0.]+[-c.dist*1000 for c in d.contact
                                if all("gripper" in m.geom(g).name for g in c.geom)])
            for _ in range(250):
                advance(tip,np.zeros(3))
            unloaded=e.tip_frame()[idx]
            for k in range(350):
                advance(tip,50*min(1.,(k+1)/100)*np.array(unit))
            loaded=e.tip_frame()[idx]
            speed=max(abs(d.qvel[e.vg]))
            for _ in range(250):
                advance(tip,np.zeros(3))
            yield dict(mode=mode,side=SIDES[idx],direction=direction,
                       tendon=float(length[idx]),overlap_mm=penetration,
                       unloaded_x_mm=unloaded[0],unloaded_z_mm=unloaded[2],
                       rest_error_mm=np.linalg.norm(unloaded-rest),
                       deflection_mm=np.linalg.norm(loaded-unloaded),lateral_mm=abs(loaded[0]-unloaded[0]),
                       loaded_x_mm=loaded[0],loaded_z_mm=loaded[2],speed_rad_s=speed,
                       residual_mm=np.linalg.norm(e.tip_frame()[idx]-unloaded))
    e.close()


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x",newline="") as out:
        for mode in ("stock",*SPRINGS,"motor79"):
            for row in measure(mode):
                if out.tell()==0:
                    writer=csv.DictWriter(out,fieldnames=row,lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
