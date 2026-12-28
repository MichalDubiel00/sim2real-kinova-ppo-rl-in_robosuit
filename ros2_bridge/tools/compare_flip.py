"""Static A-B-A camera check. No ROS, motion or calibration writes."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import cap_board as cb, lab_calib as lab
from core.obs_core import ObsCore, SCENES


def camera(core, frame):
    return cb.compose(core.flange_pose_R(frame["q"] + lab.JOINT_OFFSET), lab.flange_cam())


def compare(core, frames):
    a, b, end = frames
    pts = lab.blob_points(core)
    ta = camera(core, a)
    fit = cb.board_from_image(a["bgr"], a["K"], a["D"], ta, pts,
                              (np.array([.83, 0, .47]), np.eye(3)), upright_deg=lab.UPRIGHT_DEG)
    if "fail" in fit:
        raise ValueError(fit["fail"])

    def observations(frame):
        transform = cb.compose(cb.inv(*camera(core, frame)), fit["T_base_board"])
        uv, z = cb.project(frame["K"], frame["D"], transform, pts)
        blobs = cb.find_blobs(cb.red_mask(frame["bgr"]))
        matched = cb.associate(blobs, uv, z, frame["K"], 90)
        return uv, {i: np.asarray(blobs[j][:2]) for i, j in matched.items()}

    ua, oa = observations(a)
    ub, ob = observations(b)
    _, oc = observations(end)
    common = sorted(oa.keys() & ob.keys() & oc.keys() & fit["uv_obs"].keys())
    if len(common) < 3:
        raise ValueError(f"Only {common} shared caps")
    for i in common:
        observed = ob[i] - oa[i]
        predicted = ub[i] - ua[i]
        yield [i, *observed, *predicted, *(observed-predicted), *(oc[i]-oa[i])]


def main(folder):
    core = ObsCore(SCENES["p85gl"])
    try:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow("pair,cap,dx_px,dy_px,fk_dx_px,fk_dy_px,residual_x_px,residual_y_px,return_dx_px,return_dy_px".split(","))
        paths = sorted(folder.glob("*_raw.npz"))
        if len(paths) != 7:
            raise ValueError("Expected seven A-B-A-B-A-B-A samples")
        frames = []
        for i, path in enumerate(paths):
            if ("_flip_" in path.name) != bool(i % 2):
                raise ValueError(f"Unexpected pose: {path}")
            with np.load(path) as data:
                frames.append(dict(data))
        for i in range(0, 6, 2):
            for cap, *values in compare(core, frames[i:i+3]):
                out.writerow([i//2+1, cap, *np.round(values, 3)])
    finally:
        core.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
