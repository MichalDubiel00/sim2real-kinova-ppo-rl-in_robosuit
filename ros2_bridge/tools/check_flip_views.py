"""Reproject lab layouts, test five-cap detection on synthetic frames and export view margins."""
import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from search_flip import K, BIAS, layouts, project, cb, lab, SCENES, ObsCore
from core.flip_start import PROFILES
from cap_probe import Measure


def lab_boards(core, paths):
    for path in paths:
        with np.load(path) as a:
            cam = cb.compose(core.flange_pose_R(a["q"]+lab.JOINT_OFFSET), lab.flange_cam())
            fit = cb.board_from_image(a["bgr"], a["K"], a["D"], cam, lab.blob_points(core),
                                      (np.array([.83, 0, .47]), np.eye(3)), upright_deg=lab.UPRIGHT_DEG)
            if "fail" in fit:
                raise ValueError(f"{path}: {fit['fail']}")
            yield fit["T_base_board"]


def check(core, profile, boards):
    q = np.radians(profile.degrees)
    m = core.env.sim.model._model
    ids = m.dof_jntid[core.qd_idx]
    lo, hi = m.jnt_range[ids].T
    limited = m.jnt_limited[ids].astype(bool)
    assert np.min(np.minimum(q-lo, hi-q)[limited]) > np.radians(1.5)
    assert not core.collisions(q)
    camera = cb.compose(core.flange_pose_R(q+lab.JOINT_OFFSET), lab.flange_cam())
    probe = Measure(SimpleNamespace(scene="p85gl", flip_profile=profile.name,
                                    gate=120., max_err=8.))
    info = SimpleNamespace(k=K.ravel(), d=np.zeros(5))
    pts = lab.blob_points(core)
    try:
        for i, board in enumerate(boards):
            p, r = board
            data = ((p+pts@r.T)[None], (p+r@core.btn_offsets[0])[None])
            gap, dist = project(core, profile.degrees, data)
            for dx, dy in BIAS:
                intrinsics = K.copy()
                intrinsics[:2, 2] += [dx, dy]
                frame = cb.render_synthetic(intrinsics, cb.compose(cb.inv(*camera), board), pts, (640, 480))
                probe.prior = probe.prior0
                result = probe.frame(frame, info, q)
                error = None
                if "fail" not in result:
                    bp, br = result["T_base_board"]
                    error = np.max(np.linalg.norm(bp+core.btn_offsets@br.T-(p+core.btn_offsets@r.T),axis=1))
                yield [profile.name, i, dx, dy, round(gap[0], 2), round(dist[0], 4),
                       len(result.get('caps', [])), result.get('fail', ''), None if error is None else round(error*1000, 1)]
    finally:
        probe.core.env.close()


def main(paths):
    core = ObsCore(SCENES["p85gl"])
    try:
        lab_samples = list(lab_boards(core, paths))
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow("profile,layout,dx_px,dy_px,worst_margin_px,distance_m,caps,fail,max_position_error_mm".split(","))
        for profile in PROFILES:
            boards = [core.posture_board_pose(profile.height)]
            if profile.height == .20:
                boards += lab_samples
            writer.writerows(check(core, profile, boards))
            for name, q in [('baseline', np.degrees(core.init_qpos)), (profile.name, profile.degrees)]:
                gap, dist = project(core, q, layouts(core, profile.height, 10001, 456))
                print(profile.height, name, 'in frame and range', np.sum((gap[1:]>=2)&(dist[1:]<=lab.MAX_DIST)),
                      'nominal margin', gap[0], 'distance', dist[0], file=sys.stderr)
    finally:
        core.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, nargs="*")
    main(parser.parse_args().samples)
