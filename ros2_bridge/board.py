"""
Board pose sources for --board: nominal | x,y,z[,rx,ry,rz] | aruco | caps | webots.
"""

import time

import numpy as np
import rclpy

from core.obs_core import _quat2mat
import core.aruco_board as AB


def axang_to_R(v):
    v = np.asarray(v, dtype=np.float64)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def parse_board(s, core):
    if s == "nominal":
        return core.nominal_board_pose()
    if s in ("webots", "aruco", "caps"):
        return None, None          # webots: TF in the loop; aruco: after homing; caps: before homing
    v = [float(x) for x in s.split(",")]
    if len(v) == 3:
        return np.array(v), np.eye(3)
    if len(v) == 6:
        return np.array(v[:3]), axang_to_R(v[3:])
    raise SystemExit("--board: 'nominal', 'aruco', 'caps', 'webots', 'x,y,z' or 'x,y,z,rx,ry,rz'")


def _to_bgr(m):
    import cv2
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
    if m.encoding in ("bgra8", "bgr8"):
        return np.ascontiguousarray(a[:, :, :3])
    return cv2.cvtColor(np.ascontiguousarray(a[:, :, :3]), cv2.COLOR_RGB2BGR)


def measure_aruco(node, frames, T_fc, timeout=30.0):
    """Board pose from ArUco: mean of N frames on a still arm (constant per episode,
    as in training). Returns (p, R, report) or (None, None, reason)."""
    t0, last, poses, errs = time.time(), None, [], []
    while len(poses) < frames and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
        m, ci = node.img, node.cam_info
        if m is None or ci is None:
            continue
        st = (m.header.stamp.sec, m.header.stamp.nanosec)
        if st == last:
            continue
        last = st
        T_bf = node.flange_pose()
        if T_bf is None:
            continue
        T_bf = (T_bf[0], _quat2mat(T_bf[1]))
        K = np.array(ci.k).reshape(3, 3)
        D = np.array(ci.d) if len(ci.d) else np.zeros(5)
        r = AB.detect(_to_bgr(m), K, D)
        if r is None:
            continue
        ch = AB.choose_candidate(r[0], AB.compose(T_bf, T_fc))
        if ch is None:
            continue
        poses.append(AB.board_in_base(T_bf, T_fc, (ch[0], ch[1])))
        errs.append(ch[2])
    if not poses:
        return None, None, "marker not detected (camera? lighting? marker in view?)"
    p, R = AB.average_poses(poses)
    P = np.array([q for q, _ in poses])
    rot = max(AB.rot_err_deg(Ri, R) for _, Ri in poses)
    return p, R, (f"{len(poses)}/{frames} frames, reprojection med. {np.median(errs):.2f} px, "
                  f"spread {1000 * P.std(0).max():.2f} mm / {rot:.2f} deg")


def measure_caps(node, core, prior, frames=20, timeout=20.0):
    """Board pose from the five red caps (core/cap_board.py): mean of N frames on a still
    arm that sees the caps. Returns (p, R, report) or (None, None, reason)."""
    import core.cap_board as CB
    import core.lab_calib as LC
    points = LC.blob_points(core)
    t0, last, q_prev, poses, errs, fails = time.time(), None, None, [], [], {}
    while len(poses) < frames and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
        m, ci, q = node.img, node.cam_info, node.q
        if m is None or ci is None or q is None:
            continue
        st = (m.header.stamp.sec, m.header.stamp.nanosec)
        if st == last:
            continue
        last = st
        moving = q_prev is not None and np.max(np.abs(q - q_prev)) > np.radians(0.2)
        q_prev = q.copy()
        if moving:
            fails["arm moving"] = fails.get("arm moving", 0) + 1
            continue
        K = np.array(ci.k).reshape(3, 3)
        D = np.array(ci.d) if len(ci.d) else np.zeros(5)
        T_bc = CB.compose(core.flange_pose_R(q + LC.JOINT_OFFSET), LC.flange_cam())
        r = CB.board_from_image(CB.img_to_bgr(m), K, D, T_bc, points, prior, upright_deg=LC.UPRIGHT_DEG)
        if "fail" not in r:
            far = LC.too_far(core, T_bc, r["T_base_board"])
            r = dict(r, fail=far) if far else r
        if "fail" in r:
            fails[r["fail"]] = fails.get(r["fail"], 0) + 1
            continue
        poses.append(r["T_base_board"])
        errs.append(r["err_px"].max())
    if not poses:
        return None, None, f"no valid frame: {fails or 'no image/camera_info/joint_states'}"
    p, R = CB.average_poses(poses)
    P = np.array([q for q, _ in poses])
    rot = max(CB.rot_err_deg(Ri, R) for _, Ri in poses)
    return p, R, (f"{len(poses)}/{frames} frames, reprojection max med. {np.median(errs):.2f} px, "
                  f"spread {1000 * P.std(0).max():.2f} mm / {rot:.2f} deg, tilt "
                  f"{CB.rot_err_deg(R, np.eye(3)):.1f} deg")


STALE_IMG = 1.0                      # [s] older frames are skipped


def track_step(node, tracker, last):
    """Feed the newest camera frame to the CapTracker (core/cap_track.py). Image and joint times are header
    stamps (one clock on max1). last: stamp of the frame used before; returns the stamp now used."""
    import core.cap_board as CB
    m, t = node.img, node.img_t
    if m is None or t is None or len(node.q_hist) < 2:
        return last
    st = (m.header.stamp.sec, m.header.stamp.nanosec)
    if st == last:
        return last
    if st[0] > 0:
        t = st[0] + st[1] * 1e-9     # header clock: the lag was fitted on header stamps, and callbacks queue up
    H = list(node.q_hist)
    T = np.array([h[0] for h in H])
    Q = np.unwrap(np.array([h[1] for h in H]), axis=0)
    tracker.img_lag = T[-1] - t      # image behind the newest joint state, one clock
    ti = t - tracker.lag
    if ti < T[0] or tracker.img_lag > STALE_IMG:
        return st
    q = np.array([np.interp(ti, T, Q[:, i]) for i in range(Q.shape[1])])
    tracker.update(t, q, CB.img_to_bgr(m))
    return st
