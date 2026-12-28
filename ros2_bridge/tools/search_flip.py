"""Offline screening of P85GL joint poses using the measured Kinova intrinsics."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import cap_board as cb, lab_calib as lab
from core.obs_core import ObsCore, SCENES

K = np.array([[653.68229, 0, 311.753415], [0, 651.855994, 232.400954], [0, 0, 1]])
# Bracket nominal FK and the observed residual at rl_look_flip (transfer to other poses unknown).
BIAS = np.array([[0., 0.], [18., -38.]])


def layouts(core, h, n, seed):
    rng = np.random.default_rng(seed)
    board = core.posture_board_pose(h)[0]
    p = board + rng.uniform(-1, 1, (n, 3))*[.02, .06, .06]
    r = Rotation.from_euler("ZYX", rng.uniform(-1, 1, (n, 3))*[10, 5, 5], degrees=True).as_matrix()
    p[0], r[0] = board, np.eye(3)
    return (p[:, None, :] + lab.blob_points(core) @ r.transpose(0, 2, 1),
            p + r @ core.btn_offsets[0])


def project(core, q, data):
    pts, center = data
    t, rot = cb.compose(core.flange_pose_R(np.radians(q)+lab.JOINT_OFFSET), lab.flange_cam())
    xyz = (pts-t) @ rot
    z = xyz[:, :, 2:]
    uv = (xyz @ K.T)[:, :, :2] / z
    radius = K[0, 0]*cb.CAP_RADIUS/z
    pixels = uv[:, None, :, :] + BIAS[None, :, None, :]
    margins = np.minimum(pixels, [640, 480]-pixels) - radius[:, None, :, :]
    gap = margins.min(axis=(1, 2, 3))
    gap[z.min(axis=(1, 2)) <= 0] = -1000
    return gap, np.linalg.norm(center-t, axis=1)


def solve(core, h):
    ref = np.degrees(core.init_qpos)
    data = layouts(core, h, 301, 123)

    def loss(a):
        q = ref.copy()
        q[[1, 2, 4]] = a
        gap, dist = project(core, q, data)
        return np.r_[np.minimum(gap-12, 0)/6, np.maximum(dist-.535, 0)*300,
                     (dist[0]-.49)*100, (a-ref[[1, 2, 4]])*.15]

    opt = least_squares(loss, ref[[1, 2, 4]], diff_step=1e-5,
                        bounds=([-70, -144, -65], [40, -110, -5]))
    return np.array([0, *opt.x[:2], 180, opt.x[2], 270]).round(2)


def main():
    core = ObsCore(SCENES["p85gl"])
    try:
        for h in (.2, .4, .62):
            pose = solve(core, h)
            for name, q in [('reference', np.degrees(core.init_qpos)), ('optimized', pose)]:
                gap, dist = project(core, q, layouts(core, h, 10001, 456))
                print(json.dumps(dict(height=h, name=name, q=q.tolist(),
                                      nominal_margin_px=round(gap[0], 1), nominal_distance_m=round(dist[0], 3),
                                      coverage=float(np.mean((gap[1:]>=2)&(dist[1:]<=lab.MAX_DIST))),
                                      collisions=core.collisions(np.radians(q)))))
    finally:
        core.env.close()


if __name__ == "__main__":
    main()
