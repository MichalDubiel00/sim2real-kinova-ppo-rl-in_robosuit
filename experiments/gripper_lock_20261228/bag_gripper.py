#!/usr/bin/env python3
"""Gripper joint positions vs tool force in a lab bag (system ROS Python):
    /usr/bin/python3 bag_gripper.py <bag dir>"""
import sys, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
r.set_filter(rosbag2_py.StorageFilter(topics=["/joint_states", "/kinova_tool_wrench"]))
G, W = [], []
while r.has_next():
    tp, d, t = r.read_next(); t *= 1e-9
    if tp == "/joint_states":
        m = deserialize_message(d, JointState)
        if len(m.position) == 12:
            G.append([t] + list(m.position[6:12]))
    else:
        f = deserialize_message(d, WrenchStamped).wrench.force
        W.append((t, np.linalg.norm([f.x, f.y, f.z])))
G, W = np.array(G), np.array(W); fj = G[:, 1]
print(f"{len(G)} samples, {G[-1,0]-G[0,0]:.0f} s; finger_joint {fj.min():.5f}..{fj.max():.5f}, "
      f"distinct {len(np.unique(np.round(fj, 5)))}")
print("max | |mimic| - |finger_joint| | = %.6f rad" % np.abs(np.abs(G[:, 2:]) - np.abs(G[:, [1]])).max())
F = np.interp(G[:, 0], W[:, 0], W[:, 1])
for lo, hi in ((0, 5), (5, 20), (20, 40), (40, 60), (60, 200)):
    s = (F >= lo) & (F < hi)
    if s.any():
        print(f"|F| {lo}-{hi} N: n {s.sum()}, finger_joint {fj[s].min():.5f}..{fj[s].max():.5f}")
print("max |F| %.1f N" % W[:, 1].max())
