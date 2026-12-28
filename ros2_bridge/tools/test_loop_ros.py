"""Local ROS transport integration. Synthetic camera and joints, no twist or goto permitted."""
import os
import sys
import json
import subprocess
import threading
import tempfile
from pathlib import Path

os.environ.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID="183", RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
from test_loop_worker import request, K, cb, lab, bridge, PROFILE
from sensor_msgs.msg import CameraInfo, Image, JointState
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import String
import rclpy


def test_transport():
    core = bridge.ObsCore(bridge.SCENES['p85gl'])
    q = bridge.np.radians(bridge.at_pose(PROFILE).degrees)
    camera = cb.compose(core.flange_pose_R(q+lab.JOINT_OFFSET), lab.flange_cam())
    frame = cb.render_synthetic(K, cb.compose(cb.inv(*camera), core.posture_board_pose(.2)),
                                lab.blob_points(core), (640,480))
    core.env.close()
    rclpy.init()
    node = rclpy.create_node('synthetic_loop')
    js = JointState(name=[f'joint_{i+1}' for i in range(6)], position=q.tolist(), velocity=[0.]*6)
    image = Image(width=640, height=480, step=1920, encoding='bgr8', data=frame.tobytes())
    info = CameraInfo(width=640, height=480, k=K.ravel().tolist(), d=[0.]*5)
    pub = [(node.create_publisher(type(m), topic, 2), m) for topic,m in
           [('/joint_states', js), ('/kinova_color_camera_info', info), ('/kinova_color',image)]]
    cmd = node.create_publisher(String, '/rl_supervisor/cmd', 5)
    motions = []
    node.create_subscription(TwistStamped, '/twist_controller/commands', motions.append, 10)
    node.create_subscription(String, '/goto_position', motions.append, 10)

    def publish():
        for p,m in pub:
            m.header.stamp = node.get_clock().now().to_msg()
            p.publish(m)

    def respond(message):
        state = json.loads(message.data)
        if state['state'] == 'running':
            cmd.publish(String(data='pressed' if state['attempt_id'] == 1 else 'skipped'))

    node.create_subscription(String, '/rl_supervisor/status', respond, 10)
    node.create_timer(.05, publish)
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp)/'trace.jsonl')
            with subprocess.Popen([sys.executable,'-u','ros2_bridge/loop_worker.py'],
                                  stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as proc:
                for i in (1,2):
                    board = None
                    for phase in ('measure','bridge'):
                        msg = request(path, i, 3, board)
                        if phase == 'bridge':
                            msg['args'] += ['--steps','30']
                        print(json.dumps(msg), file=proc.stdin, flush=True)
                        for line in proc.stdout:
                            print(line.rstrip(), flush=True)
                            if line.startswith('--board ') and '#' not in line:
                                board = line.split()[1]
                            if line.startswith('@loop-end '):
                                assert line.strip() == f'@loop-end {phase} {i} 0'
                                break
                        else:
                            raise RuntimeError('worker exited early')
                        assert board
                proc.stdin.close()
                assert proc.wait(timeout=15) == 0
            events = list(map(json.loads, Path(path).read_text().splitlines()))
            assert [e['decision'] for e in events if e['event']=='operator_received'] == ['pressed','skipped']
            for name in ('core_start','ppo_start','core_reused','ppo_reused'):
                assert sum(e['event']==name for e in events) == 1
            assert not motions
            print('PASS: two ROS attempts, one core, one PPO, no twist or goto')
    finally:
        rclpy.shutdown()
        thread.join(2)
        node.destroy_node()


if __name__ == '__main__':
    test_transport()
