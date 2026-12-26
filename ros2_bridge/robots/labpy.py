"""
Kinova Gen3 through the lab driver kortex_ros2_python (docs 6.77).

Driver facts (code read 12.11, measured 18.11): TwistStamped on /twist_controller/commands in the
TOOL frame, values halved by the driver, a message with every component < 0.05 is a stop,
Stop() 0.2 s after the last message, Cartesian Joystick caps 0.2 m/s and 20 deg/s apply.
No base frame in TF: flange pose from the training FK. Start pose through saved actions
(/goto_position), route nuc -> Home -> rl_via -> rl_start (Home -> rl_start directly puts the
fingers into Spot's front); the PH scene starts at Home.
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped, WrenchStamped
from std_msgs.msg import String, Bool

from core.force_guard import ForceGuard
from core.lab_calib import JOINT_OFFSET
from core.obs_core import wrap_pi
from core.twist_out import base_to_tool, shift_point
from robots.base import RobotBase

DRIVER_SCALE = 0.5           # driver multiplies linear and angular values by 0.5
DEAD_BAND = 0.05             # per component of the message
WEBAPP_TCP_Z = 0.20          # lab Web App tool: TCP 0.20 m along the flange Z
# Kortex TOOL axes = training-model flange (robot0_right_hand) rotated +90 deg about Z. Fitted on the
# 19.11 in-air bag: predicted vs measured flange motion cos 0.98 (v) / 0.99 (w); identity gave
# 0.29 / 0.58 and sent the arm sideways toward the camera (docs 6.80).
R_FLANGE_TOOL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# Saved actions [deg, Web App], measured/saved 12.11 and 18.11.
POSES_DEG = {
    "nuc": [0.0, 254.5, 212.2, 0.0, 298.8, 90.0],
    "rl_look": [0.0, 328.1, 216.7, 0.0, 11.5, 90.0],    # all 5 caps in view, under lab_calib.MAX_DIST (lab 9.12,
                                                        # lying Spot); j3 3 deg inside the model limit
    "Home": [0.0, 15.0, 230.0, 0.0, 55.0, 90.0],
    "rl_via": [0.0, 15.0, 231.6, 179.9, 244.3, 180.0],
    "rl_start": [0.0, 84.2, 231.6, 179.9, 244.3, 180.0],
    # 60 % of the joint-space line rl_start -> rl_look; P85G from here 35/50 (rl_start 77/100), docs 6.104.
    # Reached from rl_look only (LOOP_LEGS); to be saved as an action in the arm.
    "rl_s": [0.0, 14.5, 222.7, 72.0, 320.6, 126.0],
    # rl_look with the wrist flipped (j4+180, -j5, j6+180): nominally same view, upper caps cropped in lab on 22.12 (docs 6.108).
    # To be saved as an action in the arm; reached from rl_look only (wrist turns, LOOP_LEGS).
    "rl_look_flip": [0.0, 328.1, 216.7, 180.0, 348.5, 270.0],
}
LOOP_LEGS = {("rl_look", "rl_s"), ("rl_s", "rl_look"), ("rl_look", "rl_look_flip"), ("rl_look_flip", "rl_look"),
             ("nuc", "Home"), ("Home", "nuc")}   # nuc <-> Home: as clear as nuc <-> rl_look in the model
ROUTE = ["nuc", "rl_look", "Home", "rl_via", "rl_start"]

PROFILE_LAB = dict(twist="/twist_controller/commands", goto="/goto_position",
                   goto_result="/goto_position/result",
                   img="/kinova_color", info="/kinova_color_camera_info")   # lab topic name (bag 21.11)


def pose_error_deg(q, name):
    return np.degrees(np.abs(wrap_pi(np.asarray(q) - np.radians(POSES_DEG[name]))))


class LabPyRobot(RobotBase):
    profile = PROFILE_LAB
    streams_twist = True
    fk_only = True               # no TF base frame: FK check replaced by a start-pose check

    def __init__(self, args, core):
        super().__init__(args)
        self.core = core
        self.send = not args.no_send
        self.tw_pub = self.create_publisher(TwistStamped, self.prof["twist"], 10)
        self.goto_pub = self.create_publisher(String, self.prof["goto"], 1)
        self.goto_result = None
        self.create_subscription(Bool, self.prof["goto_result"],
                                 lambda m: setattr(self, "goto_result", bool(m.data)), 1)
        self.n_deadband = 0
        self.n_limit = 0
        mock = bool(getattr(args, "mock", False))
        self.q_offset = np.zeros(6) if mock else JOINT_OFFSET   # the bridge loop adds it to the measured angles
        # contact force limit; the wrench comes from tools/kortex_wrench_pub.py (40 Hz, base frame)
        hi = float(getattr(args, "force_limit", 0.0))
        self.guard = ForceGuard(0.57 * hi, hi, hi + 30.0) if hi > 0 else None
        self._cmd = None             # last commanded (v, w, R, time), re-filtered on every wrench sample
        self._wrench_t = None
        self.fault = None
        if self.guard:
            self.create_subscription(WrenchStamped, "/kinova_tool_wrench", self._on_wrench, 10)

    # ------------------------------------------------- contact force --
    def _now(self):
        return self.sim_t if self.sim_t is not None else time.time()

    def _on_wrench(self, m):
        f = np.array([m.wrench.force.x, m.wrench.force.y, m.wrench.force.z])
        self._wrench_t = self._now()
        if self.guard.bias is None:
            self.guard.tare(f)
            return
        self.guard.update(f)
        if self.guard.tripped and self.fault is None:
            self.fault = f"contact force {np.linalg.norm(self.guard.f):.0f} N >= {self.guard.f_stop:.0f} N"
            self.send_zero()
        elif self.guard.active and self._cmd is not None and self._now() - self._cmd[3] < 0.2:
            with self._lock:         # between policy steps (124 ms) the held twist would keep pushing
                self._send_cmd()

    def start_output(self):
        """Tare the wrench with the arm still. Motion without force data is refused."""
        if self.guard is None or not self.send:
            return True
        self.guard._tare = []
        self.spin_for(1.5)
        if not self.guard.set_bias():
            self.get_logger().error("no /kinova_tool_wrench: start kortex_wrench_pub.py on max1 "
                                    "(or --force-limit 0 to run WITHOUT the force limit)")
            return False
        print(f"[force] limit on: {self.guard.f_lo:.0f}-{self.guard.f_hi:.0f} N slows the push, "
              f"{self.guard.f_stop:.0f} N ends the run; bias {np.round(self.guard.bias, 1)} N")
        return True

    # ------------------------------------------------------- state --
    def wait_ready(self, timeout=15.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.q is not None:
                return True
        return False

    def flange_pose(self):
        """(p, quat xyzw) from the training FK; replaces TF (not published by the lab)."""
        if self.q is None:
            return None
        p, R = self.core.flange_pose_R(self.q)
        return p, _mat2quat(R)

    def nearest_pose(self):
        errs = {n: float(pose_error_deg(self.q, n).max()) for n in POSES_DEG}
        name = min(errs, key=errs.get)
        return name, errs[name]

    # ----------------------------------------------------- homing --
    def goto(self, name, timeout=40.0):
        """Run a saved action and wait for /goto_position/result."""
        self.goto_result = None
        t0 = time.time()
        while self.goto_pub.get_subscription_count() == 0 and time.time() - t0 < 3.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.goto_pub.get_subscription_count() == 0:
            self.get_logger().error(f"nobody subscribes to {self.prof['goto']} (lab driver not running?)")
            return False
        self.goto_pub.publish(String(data=name))
        while self.goto_result is None and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.spin_for(0.3)
        err = pose_error_deg(self.q, name).max()
        ok = bool(self.goto_result) and err < 1.0
        print(f"[route] {name}: result {self.goto_result}, error {err:.2f} deg after {time.time() - t0:.1f} s")
        return ok

    def route_to(self, target):
        """Follow ROUTE from the nearest saved pose to `target` (either direction)."""
        here, err = self.nearest_pose()
        if err > 3.0:
            self.get_logger().error(f"arm is {err:.1f} deg from the nearest saved pose ({here}); "
                                    f"move it to one of {ROUTE} first")
            return False
        i, j = ROUTE.index(here), ROUTE.index(target)
        legs = ROUTE[i + 1:j + 1] if j > i else ROUTE[j:i][::-1]
        print(f"[route] at {here} ({err:.1f} deg), legs: {legs or 'none'}")
        if not self.send:
            print("[route] --no-send: not moving")
            return err < 3.0 and here == target
        for leg in legs:
            if not self.goto(leg):
                return False
        return True

    def home(self, qpos, duration=None, quiet=False):
        """Start pose = the saved action equal to the scene's init_qpos (rl_start or Home)."""
        errs = {n: float(pose_error_deg(qpos, n).max()) for n in POSES_DEG}
        name = min(errs, key=errs.get)
        assert errs[name] < 0.5, f"scene init_qpos is not a saved action (nearest {name}, {errs[name]:.2f} deg)"
        return self.route_to(name)

    # ----------------------------------------------------- output --
    def output(self, v_base, w_base, q):
        """v_base/w_base refer to the grip point in the base frame."""
        with self._lock:
            # keep j2/j3/j5 out of their last 1.5 deg: Kortex stops the whole arm at a joint limit
            v_base, w_base, frozen = self.core.limit_twist(q - self.q_offset, v_base, w_base, 1.0 / self.args.rate)
            self.n_limit += int(bool(frozen))
            _, Rf = self.core.flange_pose_R(q)
            R = Rf @ R_FLANGE_TOOL           # firmware TOOL frame
            if self.guard and self.send and self._now() - (self._wrench_t or 0.0) > 0.5:
                self.fault = self.fault or "no /kinova_tool_wrench for 0.5 s"
            self._cmd = (v_base, w_base, R, self._now())
            db, pushed = self._send_cmd()
            self.n_deadband += int(db)
            self._sent()
        return ((f"limit j{frozen} " if frozen else "") + ("deadband " if db else "")
                + (f"clipped: force {np.linalg.norm(self.guard.f):.0f} N " if pushed else "")
                + ("" if self.send else "dry"))

    def _send_cmd(self):
        """Publish the last command through the force guard (lock held). Returns (deadband, force-limited)."""
        v, w, R, _ = self._cmd
        pushed = False
        if self.guard and self.guard.bias is not None:
            v, w, pushed = self.guard.limit(v, w)
        if self.fault:
            v, w = np.zeros(3), np.zeros(3)
        # driver controls the Web App TCP, the policy the grip point
        v, w = shift_point(v, w, (WEBAPP_TCP_Z - self.core.grip_offset) * R[:, 2])
        v_t, w_t = base_to_tool(v, w, R)
        msg = np.r_[v_t, w_t] / DRIVER_SCALE
        if self.send:
            self._publish(msg)
        return bool(np.all(np.abs(msg) < DEAD_BAND) and np.any(msg != 0)), pushed

    def output_status(self):
        return "" if self.send else "  (--no-send: computed, not published)"

    def _publish(self, msg6):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "tool"
        (m.twist.linear.x, m.twist.linear.y, m.twist.linear.z,
         m.twist.angular.x, m.twist.angular.y, m.twist.angular.z) = map(float, msg6)
        self.tw_pub.publish(m)

    def _send_zero_locked(self):
        # all-zero message = the driver's stop path (zero twist, no 0.2 s coast)
        if self.send:
            self._publish(np.zeros(6))


def _mat2quat(R):
    """xyzw from a rotation matrix (Shepperd)."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = s / 4
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q
