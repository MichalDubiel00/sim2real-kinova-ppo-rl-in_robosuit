#!/usr/bin/env python3
"""
Bridge run CSVs rebuilt from a bag, for runs started without --log-csv. System ROS Python:

    source /opt/ros/humble/setup.bash
    /usr/bin/python3 ros2_bridge/tools/bag_to_csv.py <bag dir> logs/hw/<date>/<name>

One CSV per bridge run (<name>_r<n>_b<target>.csv), one row per /rl_supervisor/status message (= control step).
Columns as the bridge CSV where the bag has them: t, krok, cel, q0..q5 (RAW /joint_states angles, not
unwrapped), dystans, align_st, wiek_js_ms, ik (status flags), operator; plus cmd_* = last
/twist_controller/commands message as sent (TOOL frame, before the driver's x0.5), v, w (status norms).
Policy actions a0..a5 are not in the bag.
"""

import csv
import json
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import String

JOINTS = [f"joint_{i}" for i in range(1, 7)]
TOPICS = ["/joint_states", "/twist_controller/commands", "/rl_supervisor/status", "/rl_supervisor/cmd"]


def arm_q(m):
    idx = {}
    for i, n in enumerate(m.name):
        for j in JOINTS:
            if n == j or n.endswith("/" + j) or n.endswith("_" + j):
                idx[j] = i
    return [m.position[idx[j]] for j in JOINTS] if len(idx) == 6 else None


def main(bag, prefix):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))
    q = cmd = None
    runs, cur, op = [], None, None
    while r.has_next():
        topic, data, t = r.read_next()
        t = t * 1e-9
        if topic == "/joint_states":
            v = arm_q(deserialize_message(data, JointState))
            q = v if v is not None else q
        elif topic == "/twist_controller/commands":
            m = deserialize_message(data, TwistStamped).twist
            cmd = [m.linear.x, m.linear.y, m.linear.z, m.angular.x, m.angular.y, m.angular.z]
        elif topic == "/rl_supervisor/cmd":
            op = deserialize_message(data, String).data
            if cur:                                   # the run ends right after the operator's key
                cur[-1]["operator"], op = op, None
        else:
            s = json.loads(deserialize_message(data, String).data)
            if s.get("state") != "running":
                cur = None
                continue
            if cur is None or s["step"] < cur[-1]["krok"]:
                cur = []
                runs.append(cur)
            cur.append(dict(t=t, krok=s["step"], cel=s.get("target"),
                            **{f"q{i}": (round(q[i], 5) if q else "") for i in range(6)},
                            **{f"cmd_{k}": (round(cmd[i], 4) if cmd else "") for i, k in enumerate(
                                ("vx", "vy", "vz", "wx", "wy", "wz"))},
                            v=s.get("v"), w=s.get("w"), dystans=s.get("dist"), align_st=s.get("align"),
                            wiek_js_ms=s.get("age_ms"), ik=s.get("flags", ""), operator=op or ""))
            op = None
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    for n, rows in enumerate(runs):
        t0 = rows[0]["t"]
        for row in rows:
            row["t"] = round(row["t"] - t0, 4)
        path = f"{prefix}_r{n}_b{rows[0]['cel']}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        d = np.array([x["dystans"] for x in rows], dtype=float)
        print(f"{path}: {len(rows)} steps, {rows[-1]['t']:.1f} s, min dist {1000 * np.nanmin(d):.0f} mm")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
