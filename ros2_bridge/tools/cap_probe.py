#!/usr/bin/env python3
"""
Board pose from the red E-stop caps (core/cap_board.py), live or from a bag. Docs 6.85.

The arm must be still and see all caps; at rl_start the board is out of view (lying Spot:
Home, then ~20 cm back). Prints the --board string for bridge_node.py and saves an
annotated frame.

  # live (conda python, ROS sourced)
  python ros2_bridge/tools/cap_probe.py --prior 0.81,-0.03,0.46 --save /tmp/caps.png
  # bag recorded with /joint_states, colour, camera_info [, depth]
  python ros2_bridge/tools/cap_probe.py --bag logs/hw/<day>/caps1 --prior 0.81,-0.03,0.46
"""

import sys
sys.modules["tensorflow"] = None

import argparse
import os
import time

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "core")]
from core.flip_start import PROFILES, at_pose
import core.cap_board as CB  # noqa: E402
import core.lab_calib as LC  # noqa: E402
from core.cap_board import img_to_bgr, depth_to_np  # noqa: E402
from core.obs_core import ObsCore, SCENES  # noqa: E402

JOINTS = [f"joint_{i}" for i in range(1, 7)]


def q_from_js(m):
    """6 arm angles in joint_1..joint_6 order (names may carry a prefix)."""
    idx = {}
    for i, n in enumerate(m.name):
        for j in JOINTS:
            if n.endswith(j):
                idx[j] = i
    if len(idx) < 6:
        return None
    return np.array([m.position[idx[j]] for j in JOINTS])


def parse_pose(s):
    v = [float(x) for x in s.split(",")]
    R = cv2.Rodrigues(np.array(v[3:6]))[0] if len(v) == 6 else np.eye(3)
    return np.array(v[:3]), R


class Measure:
    def __init__(self, args, core=None):
        self.core = core if core is not None else ObsCore(SCENES[args.scene])
        self.profile = at_pose(args.flip_profile) if getattr(args, "flip_profile", None) else None
        if self.profile:
            p, R = self.core.posture_board_pose(self.profile.height)
        else:
            p, R = parse_pose(args.prior)
        if CB.rot_err_deg(R, np.eye(3)) > CB.MAX_TILT_DEG:
            print("[caps] prior turned by more than 30 deg: its rotation is ignored")
            R = np.eye(3)
        self.prior = self.prior0 = (p, R)
        self.points = LC.blob_points(self.core)
        self.args = args
        self.poses, self.errs, self.dchk, self.last = [], [], [], None
        self.q_prev = None

    def frame(self, bgr, info, q, depth=None):
        """One synchronised frame; returns the result dict."""
        if self.profile and not self.profile.matches(q):
            return dict(fail=f"arm outside {self.profile.name}")
        K = np.array(info.k, dtype=np.float64).reshape(3, 3)
        D = np.array(info.d, dtype=np.float64) if len(info.d) else np.zeros(5)
        if self.q_prev is not None and np.max(np.abs(q - self.q_prev)) > np.radians(0.2):
            self.q_prev = q
            return dict(fail="arm moving")
        self.q_prev = q
        T_bc = CB.compose(self.core.flange_pose_R(q + LC.JOINT_OFFSET), LC.flange_cam())
        res = CB.board_from_image(bgr, K, D, T_bc, self.points, self.prior,
                                  gate_px=self.args.gate, max_err_px=self.args.max_err,
                                  min_caps=5 if self.profile else 4, upright_deg=LC.UPRIGHT_DEG)
        if self.profile and "fail" not in res and (len(res["caps"]) != 5 or
                                                   max(res["err_px"]) > self.args.max_err):
            res = dict(res, fail="five reliable cap matches required")
        if "fail" not in res:
            far = LC.too_far(self.core, T_bc, res["T_base_board"])
            res = dict(res, fail=far) if far else res
        self.last = (bgr, res, K, D, q)
        if "fail" in res:
            return res
        if res.get("searched"):
            self.prior = res["T_base_board"]     # prior-free fit found: later frames start from it
        self.poses.append(res["T_base_board"])
        self.errs.append(res["err_px"].max())
        if depth is not None:
            T_cb = CB.compose(CB.inv(*T_bc), res["T_base_board"])
            self.dchk.append(CB.depth_check(depth[0], K, T_cb, self.points, res["caps"],
                                            scale=depth[1]))
        return res

    def report(self):
        if not self.poses:
            return None
        p, R = CB.average_poses(self.poses)
        P = np.array([q for q, _ in self.poses])
        rot = max(CB.rot_err_deg(Ri, R) for _, Ri in self.poses)
        rv = cv2.Rodrigues(R)[0].ravel()
        n = R[:, 0]
        yaw = np.degrees(np.arctan2(n[1], n[0]))
        pitch = np.degrees(np.arcsin(np.clip(-n[2], -1, 1)))
        dp = 1000 * (p - self.prior0[0])
        print(f"[caps] {len(self.poses)} frames, reprojection max med. {np.median(self.errs):.2f} px, "
              f"spread {1000 * P.std(0).max():.1f} mm / {rot:.2f} deg")
        print(f"[caps] board centre in the base frame {np.round(p, 4)} "
              f"(prior {np.round(self.prior0[0], 3)}, difference {np.round(dp, 0)} mm)")
        print(f"[caps] board normal yaw {yaw:.1f} deg, pitch {pitch:.1f} deg, total tilt "
              f"{CB.rot_err_deg(R, np.eye(3)):.1f} deg vs training (R = I)")
        if self.dchk:
            d = np.array([[c.get(i, np.nan) for i in range(5)] for c in self.dchk])
            print(f"[caps] depth minus PnP per cap [mm]: {np.round(1000 * np.nanmedian(d, 0), 0)}")
        with open(SCENES[self.args.scene]["cfg"]) as f:
            cfg = yaml.safe_load(f)
        if self.profile:
            # A measurement plausible at another Spot height is not sufficient here.
            cfg["base_z_range"] = [self.profile.height] * 2
        ok, text = self.core.placement(cfg, p, R)
        print(f"[range] {'OK' if ok else 'MOVE'}: {text}")
        print(f"--board {p[0]:.3f},{p[1]:.3f},{p[2]:.3f}            # position only (R = I)")
        self.board_arg = f"{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{rv[0]:.4f},{rv[1]:.4f},{rv[2]:.4f}"
        self.in_range = ok
        print(f"--board {self.board_arg}")
        return p, R

    def save(self, path):
        if self.last is None:
            return
        bgr, res, K, D, q = self.last
        cv2.imwrite(path, CB.draw(bgr, res))
        root, ext = os.path.splitext(path)
        np.savez(root + "_raw.npz", bgr=bgr, K=K, D=D, q=q)   # offline re-run
        cv2.imwrite(root + "_mask" + ext, CB.red_mask(bgr))
        print(f"[caps] saved {path} and {root}_mask{ext}")


def run_bag(args, meas):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    fmt = "mcap" if any(f.endswith(".mcap") for f in os.listdir(args.bag)) else "sqlite3"
    r.open(rosbag2_py.StorageOptions(uri=args.bag, storage_id=fmt),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    for t in (args.img, args.info, "/joint_states"):
        if t not in types:
            raise SystemExit(f"{t} not in the bag: {sorted(types)}")
    cls = {t: get_message(ty) for t, ty in types.items()}
    info = q = depth = None
    n = 0
    while r.has_next() and len(meas.poses) < args.frames:
        topic, data, _ = r.read_next()
        if topic == "/joint_states":
            qq = q_from_js(deserialize_message(data, cls[topic]))
            q = q if qq is None else qq
        elif topic == args.info:
            info = deserialize_message(data, cls[topic])
        elif args.depth and topic == args.depth:
            depth = depth_to_np(deserialize_message(data, cls[topic]))
        elif topic == args.img and info is not None and q is not None:
            n += 1
            if n % args.every:
                continue
            res = meas.frame(img_to_bgr(deserialize_message(data, cls[topic])), info, q, depth)
            if "fail" in res and args.verbose:
                print("[caps]", res["fail"])


def run_live(args, meas):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo, JointState
    rclpy.init()
    node = Node("cap_probe")
    st = dict(img=None, info=None, q=None, depth=None)
    node.create_subscription(Image, args.img, lambda m: st.update(img=m), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, args.info, lambda m: st.update(info=m), qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states",
                             lambda m: st.update(q=q_from_js(m)), qos_profile_sensor_data)
    if args.depth:
        node.create_subscription(Image, args.depth, lambda m: st.update(depth=m), qos_profile_sensor_data)
    t0, last, fails = time.time(), None, {}
    try:
        while len(meas.poses) < args.frames and time.time() - t0 < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            m = st["img"]
            if m is None or st["info"] is None or st["q"] is None:
                continue
            stamp = (m.header.stamp.sec, m.header.stamp.nanosec)
            if stamp == last:
                continue
            last = stamp
            d = depth_to_np(st["depth"]) if st["depth"] is not None else None
            res = meas.frame(img_to_bgr(m), st["info"], st["q"], d)
            if "fail" in res:
                fails[res["fail"]] = fails.get(res["fail"], 0) + 1
        missing = [k for k in ("img", "info", "q") if st[k] is None]
        if missing:
            print(f"[caps] no data on: {missing} ({args.img}, {args.info}, /joint_states)")
        if fails:
            print(f"[caps] rejected frames: {fails}")
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except RuntimeError as e:      # zenoh: "Failed to close the session" (lab 11.12)
            print(f"[ros] shutdown: {e}")
            if getattr(args, "persistent", False):
                raise


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prior", required=True, help="approximate board pose x,y,z[,rx,ry,rz] (tape measure)")
    ap.add_argument("--scene", default="p85b", choices=sorted(SCENES))
    ap.add_argument("--bag", default=None, help="bag directory (offline)")
    ap.add_argument("--img", default="/kinova_color")
    ap.add_argument("--info", default="/kinova_color_camera_info", help="lab name (bag 21.11)")
    ap.add_argument("--depth", default=None, help="registered depth topic for the cross-check")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--every", type=int, default=3, help="[bag] use every n-th image")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--gate", type=float, default=120.0, help="association gate [px]")
    ap.add_argument("--max-err", type=float, default=8.0, help="max reprojection error [px]")
    ap.add_argument("--save", default=None, help="annotated last frame (+ _mask)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--flip-profile", choices=[p.name for p in PROFILES])
    args = ap.parse_args(argv)
    if args.flip_profile and args.scene != "p85gl":
        ap.error("--flip-profile requires p85gl")
    return args


def main(args=None, session=None):
    if args is None:
        args = parse_args()
    args.persistent = session is not None
    meas = Measure(args, session.core if session else None)
    if session:
        meas.points = session.latched_points(meas.points)
    (run_bag if args.bag else run_live)(args, meas)
    if (meas.profile or session) and len(meas.poses) < args.frames:
        print(f"[caps] FAILED: only {len(meas.poses)}/{args.frames} accepted frames")
        if args.save:
            meas.save(args.save)
        return 1
    ok = meas.report()
    if args.save:
        meas.save(args.save)
    if ok is None:
        last = meas.last[1].get("fail") if meas.last else "no frame"
        print(f"[caps] FAILED: {last}")
        return 1
    if session:
        if not meas.in_range or not all(np.isfinite(v).all() for v in ok):
            return 1
        session.board = meas.board_arg
    return 0


if __name__ == "__main__":
    sys.exit(main())
