#!/usr/bin/env python3
"""
Read-only Kortex feedback -> ROS: tool external wrench and joint torques (docs 6.87).

The lab driver (kortex_ros2_python) publishes joint positions only. This node opens its OWN
Kortex session and only calls BaseCyclic.RefreshFeedback(): no commands, the lab code untouched.
Purpose: press detection from the axial tool force (straight press) and its threshold.

  /kinova_tool_wrench    geometry_msgs/WrenchStamped, frame "base" (Kortex estimate; a straight press
                         along tool z showed up on base x, lab 27.11)
  /kinova_joint_torques  sensor_msgs/JointState (effort = actuator torque [Nm], position [rad])

  # max1, system python (kortex_api of the lab driver), own tmux window:
  python3 ros2_bridge/tools/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40
  # laptop test without the robot:
  python3 ros2_bridge/tools/kortex_wrench_pub.py --fake --seconds 3
"""

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import WrenchStamped
from sensor_msgs.msg import JointState

JOINTS = [f"joint_{i}" for i in range(1, 7)]


class KortexReader:
    """Minimal session: TCP for the session, UDP for BaseCyclic (as the lab driver)."""

    def __init__(self, ip, user, password):
        from kortex_api.RouterClient import RouterClient
        from kortex_api.TCPTransport import TCPTransport
        from kortex_api.UDPTransport import UDPTransport
        from kortex_api.SessionManager import SessionManager
        from kortex_api.autogen.messages import Session_pb2
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        self.tcp, self.udp = TCPTransport(), UDPTransport()
        self.r_tcp = RouterClient(self.tcp, RouterClient.basicErrorCallback)
        self.r_udp = RouterClient(self.udp, RouterClient.basicErrorCallback)
        self.tcp.connect(ip, 10000)
        self.udp.connect(ip, 10001)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = user, password
        info.session_inactivity_timeout = 30000
        info.connection_inactivity_timeout = 30000
        self.s_tcp, self.s_udp = SessionManager(self.r_tcp), SessionManager(self.r_udp)
        self.s_tcp.CreateSession(info)
        self.s_udp.CreateSession(info)
        self.cyc = BaseCyclicClient(self.r_udp)

    def read(self):
        fb = self.cyc.RefreshFeedback()
        b = fb.base
        f = (b.tool_external_wrench_force_x, b.tool_external_wrench_force_y, b.tool_external_wrench_force_z)
        t = (b.tool_external_wrench_torque_x, b.tool_external_wrench_torque_y, b.tool_external_wrench_torque_z)
        q = [math.radians(fb.actuators[i].position) for i in range(6)]
        tau = [fb.actuators[i].torque for i in range(6)]
        return f, t, q, tau

    def close(self):
        for s in (self.s_tcp, self.s_udp):
            try:
                s.CloseSession()
            except Exception:
                pass
        for tr in (self.tcp, self.udp):
            try:
                tr.disconnect()
            except Exception:
                pass


class FakeReader:
    """Synthetic press: axial force ramps to 20 N, drops to 5 N at the latch, releases."""

    def __init__(self):
        self.t0 = time.time()

    def read(self):
        t = (time.time() - self.t0) % 3.0
        fz = 20.0 * t if t < 1.0 else (5.0 if t < 2.0 else 0.0)
        return (0.0, 0.0, fz), (0.0, 0.0, 0.0), [0.0] * 6, [0.0] * 6

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="192.168.50.9")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin")
    ap.add_argument("--rate", type=float, default=40.0)
    ap.add_argument("--fake", action="store_true", help="synthetic data, no robot")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this time (0 = run)")
    a = ap.parse_args()

    rd = FakeReader() if a.fake else KortexReader(a.ip, a.user, a.password)
    rclpy.init()
    node = Node("kortex_wrench_pub")
    pw = node.create_publisher(WrenchStamped, "/kinova_tool_wrench", 10)
    pj = node.create_publisher(JointState, "/kinova_joint_torques", 10)
    n, errs, t_end = 0, 0, (time.time() + a.seconds if a.seconds > 0 else None)

    def tick():
        nonlocal n, errs
        try:
            f, t, q, tau = rd.read()
        except Exception as e:          # keep running; report the first errors
            errs += 1
            if errs <= 3:
                node.get_logger().warn(f"RefreshFeedback failed: {e}")
            return
        st = node.get_clock().now().to_msg()
        w = WrenchStamped()
        w.header.stamp, w.header.frame_id = st, "base"
        w.wrench.force.x, w.wrench.force.y, w.wrench.force.z = map(float, f)
        w.wrench.torque.x, w.wrench.torque.y, w.wrench.torque.z = map(float, t)
        pw.publish(w)
        j = JointState()
        j.header.stamp, j.name = st, JOINTS
        j.position, j.effort = [float(x) for x in q], [float(x) for x in tau]
        pj.publish(j)
        n += 1
        if t_end is not None and time.time() > t_end:
            raise SystemExit

    node.create_timer(1.0 / a.rate, tick)
    node.get_logger().info(f"publishing /kinova_tool_wrench, /kinova_joint_torques at {a.rate:.0f} Hz"
                           + (" (FAKE)" if a.fake else f" from {a.ip}, read-only"))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.get_logger().info(f"{n} samples, {errs} read errors")
        rd.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
