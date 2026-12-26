"""Offline loop regression. Real MuJoCo FK, cap detector, PPO and RefPlant. No ROS transport."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loop_worker as worker
from search_flip import K, cb, lab

bridge = worker.bridge
probe = worker.cap_probe
PROFILE = 'rl_start_flip_20'


def request(path, attempt, target, board=None):
    args = ['--scene', 'p85gl', '--flip-profile', PROFILE]
    if board is None:
        args += ['--prior', '0.83,0,0.47']
    else:
        args += ['--board', board, '--sequence', str(target), '--backend', 'labpy',
                 '--operator-topic', '--no-send', '--retreat', '0.10', '--track']
    return dict(phase='bridge' if board is not None else 'measure',
                args=args, path=path, attempt=attempt, target=target)


class WorkerTest(unittest.TestCase):
    def test_retreat_requires_fresh_settled_feedback(self):
        for final, fresh, speed, fault, ok in [
            (.095, True, 0., None, True), (.079, True, 0., None, False),
            (.095, False, 0., None, False), (.095, True, .07, None, False),
            (.095, True, 0., 'force', False),
        ]:
            node = Mock(_lock=threading.Lock(), q=np.zeros(6), qd=np.full(6, speed),
                        q_offset=np.zeros(6), js_stamp=1., fault=fault)
            def feedback(_):
                if fresh:
                    node.js_stamp += .025
                    node.q[0] = -final
            node.spin_for.side_effect = feedback
            core = Mock()
            core.grip_pose.side_effect = lambda q: (q[:3], np.eye(3))
            with patch.object(bridge.time, 'monotonic', side_effect=np.arange(0.,2.,.0125)):
                result = bridge.settled_retreat(node, core, np.zeros(3), np.eye(3)[0], .1, Mock())
            self.assertEqual(result, ok)
            node.output.assert_not_called()
            self.assertIsNone(node._cmd)

    def test_latched_geometry(self):
        s = worker.Session()
        s.done = {1, 3}
        s.core = SimpleNamespace(btn_normals=np.tile([-1.,0.,0.],(5,1)),
                                 env=SimpleNamespace(button_estop_profile={'x_stroke':.006}))
        points = np.zeros((5,3))
        corrected = s.latched_points(points)
        np.testing.assert_array_equal(corrected[:,0], [0.,.006,0.,.006,0.])
        self.assertFalse(points.any())
        s.trace = worker.Timeline('test', 1, 0)
        s.profile, s.board = PROFILE, 'old'
        with self.assertRaisesRegex(ValueError, 'latched buttons changed'):
            s.run(request('test',1,0,'old'))

    def test_refuse_unpaired(self):
        for attempt, target, board in [(2, 0, 'old'), (1, 1, 'old'), (1, 0, 'wrong')]:
            s = worker.Session()
            s.trace = worker.Timeline('test', 1, 0)
            s.core, s.profile, s.board = Mock(), PROFILE, 'old'
            with self.assertRaises(ValueError):
                s.run(request('test', attempt, target, board))
            with self.assertRaises(ValueError):
                s.run(request('test', 1, 0, 'old'))

    def test_attempts(self):
        info = SimpleNamespace(k=K.ravel(), d=np.zeros(5))
        observations, actions, commands = [], [], []
        decision = bridge.OP.PRESSED
        offset = 0.

        def camera(args, measure):
            core = measure.core
            q = core.init_qpos
            p, R = core.posture_board_pose(.2)
            camera = cb.compose(core.flange_pose_R(q+lab.JOINT_OFFSET), lab.flange_cam())
            image = cb.render_synthetic(K, cb.compose(cb.inv(*camera), (p+[0,offset,0], R)),
                                        lab.blob_points(core), (640,480))
            for _ in range(args.frames):
                self.assertNotIn('fail', measure.frame(image, info, q))

        def robot(args, core):
            self.assertTrue(args.no_send)
            node = Mock(q=core.init_qpos.copy(), qd=np.zeros(6), sim_t=None, js_stamp=time.time(),
                        cam_info=info, img=None, img_t=None, q_offset=np.zeros(6),
                        _cam_node=None, streams_twist=False, fk_only=True, send=False, fault=None)
            def capture(v, w, q):
                commands.append(np.r_[v,w])
                return 'dry'
            node.output.side_effect = capture
            return node

        from stable_baselines3 import PPO
        predict = PPO.predict
        def record(model, flat, **kw):
            observations.append(flat.copy())
            action, state = predict(model, flat, **kw)
            actions.append(action.copy())
            return action, state

        with tempfile.TemporaryDirectory() as folder, patch.object(probe, 'run_live', camera), \
                patch.object(bridge, 'make_robot', robot), patch.object(bridge, 'rclpy'), \
                patch.object(bridge.OP, 'TopicOperator') as operator, patch.object(PPO, 'predict', record):
            operator.return_value.poll.side_effect = lambda: (decision, time.time())
            path = str(Path(folder)/'trace.jsonl')
            s = worker.Session()
            self.addCleanup(lambda: s.core.env.close())
            for attempt, target in [(1,0),(2,3)]:
                offset = (attempt-1)*.01
                t = time.monotonic()
                self.assertEqual(s.run(request(path, attempt, target)), 0)
                board = s.board
                self.assertEqual(s.run(request(path, attempt, target, board)), 0)
                self.assertIsNone(s.board)
                print(f'pair {attempt}: {time.monotonic()-t:.3f}s')
                if attempt == 1:
                    model, core, first = s.model, s.core, board
            self.assertNotEqual(first, board)
            self.assertIs(s.model, model)
            self.assertIs(s.core, core)
            # Same inputs in an independent cold bridge invocation.
            args = bridge.parse_args(request(path, 2, 3, board)['args'])
            self.assertEqual(bridge.main(args), 0)
            for values in (observations, actions, commands):
                np.testing.assert_allclose(values[1], values[2], atol=1e-7, rtol=0)
            decision = bridge.OP.STOP
            self.assertEqual(s.run(request(path, 3, 4)), 0)
            self.assertEqual(s.run(request(path, 3, 4, s.board)), 1)
            with self.assertRaises(ValueError):
                s.run(request(path, 4, 4))


if __name__ == '__main__':
    unittest.main()
