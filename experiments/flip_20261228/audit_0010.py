"""Read the finalized 0010 SQLite bag without creating ROS metadata or journals."""
import argparse
import json
import math
import sqlite3
from pathlib import Path

from geometry_msgs.msg import WrenchStamped
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from std_msgs.msg import String


def audit(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    types = {'/joint_states': JointState, '/kinova_tool_wrench': WrenchStamped,
             '/rl_supervisor/cmd': String, '/rl_supervisor/status': String}
    topics = {i: name for i, name in db.execute('SELECT id,name FROM topics') if name in types}
    assert set(topics.values()) == set(types)
    names = ('finger_joint', 'right_knuckle_joint', 'left_inner_knuckle_joint',
             'right_inner_knuckle_joint', 'left_finger_tip_joint', 'right_finger_tip_joint')
    counts, statuses, commands = {}, [], []
    mismatch, peak, first, last = 0., 0., None, None
    peak_t, force_count = None, 0
    query = 'SELECT topic_id,timestamp,data FROM messages WHERE topic_id IN (?,?,?,?)'
    for i, t, data in db.execute(query, tuple(topics)):
        topic = topics[i]
        msg = deserialize_message(data, types[topic])
        if topic == '/joint_states':
            assert tuple(msg.name[6:]) == names and len(msg.position) == 12
            first = min(t, first) if first is not None else t
            last = max(t, last) if last is not None else t
            q = msg.position[6]
            counts[q] = counts.get(q, 0) + 1
            mismatch = max(mismatch, *(abs(abs(p) - abs(q)) for p in msg.position[7:]))
        elif topic == '/kinova_tool_wrench':
            f = msg.wrench.force
            norm = math.hypot(f.x, f.y, f.z)
            if norm > peak:
                peak, peak_t = norm, t
            force_count += 1
        elif topic == '/rl_supervisor/cmd':
            commands.append((t, msg.data))
        else:
            status = json.loads(msg.data)
            if 'dist' in status and 'target' in status:
                statuses.append((t, status))
    db.close()
    print('joint_states', sum(counts.values()), 'duration_s', (last-first)/1e9,
          'distinct', len(counts), 'min/max_rad', min(counts), max(counts),
          'mimic_error_rad', mismatch)
    print('wrenches', force_count, 'peak_N', peak, 'time_s', (peak_t-first)/1e9)
    statuses.sort(key=lambda pair: pair[0])
    for t, cmd in sorted(commands):
        j = next((j for j, (stamp, _) in enumerate(statuses) if stamp >= t), len(statuses))
        print(cmd, round((t-first)/1e9, 3), [(round((s-t)/1e6, 2), r['target'],
              r.get('state'), round(1000*r['dist'], 1)) for s,r in statuses[max(0,j-1):j+2]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('db3', type=Path)
    audit(parser.parse_args().db3)
