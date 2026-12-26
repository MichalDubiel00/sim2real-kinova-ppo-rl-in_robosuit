"""Small offline regression checks. Run with python -m training.test_flip_abcd."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from training.flip_train import settings, steps, BASE
from training.flip_env import FlipBoard, base


class Stages(unittest.TestCase):
    def test_schedule(self):
        self.assertGreater(steps(BASE), 0)
        configs = [settings(s) for s in 'ABCD']
        self.assertEqual([x['total_timesteps'] for x in configs],
                         [6000000, 16000000, 12000000, 16000000])
        for i, cfg in enumerate(configs):
            exp = cfg['experiment']
            self.assertEqual('contact' in exp, i >= 1)
            self.assertEqual(exp['penalize_stagnation'], i >= 2)
            self.assertEqual('disturbances' in exp, i == 3)
            self.assertEqual(cfg['force_guard']['stop'], 80.)
            self.assertTrue(cfg['finger_press_gate'])

    def fixture(self, stage):
        e = FlipBoard.__new__(FlipBoard)
        e.exp = settings(stage)['experiment']
        e._target_btn = lambda: 0
        e._press_axis_err_deg = lambda _: 0.
        e._pressed = [False]*5
        e.robots = [SimpleNamespace(arms=['a'], eef_site_id={'a':0})]
        e.sim = SimpleNamespace(data=SimpleNamespace(site_xpos=np.zeros((2,3))))
        e._btn_top_ids = [1]
        e.reward_scale, e._loop_k, e.timestep = 1., 0, 1
        e._force_trip, e.horizon, e.loop_reset = False, 2000, dict(btn_steps=400)
        e.attempts = []
        e._begin()
        return e

    @patch.object(base.ButtonBoardEnv, 'reward', return_value=1.)
    def test_contact_and_reset(self, _):
        for stage in 'ABCD':
            e = self.fixture(stage)
            e.metrics.update(finger_ns=1., cap_ns=2., radial_m_ns=.022)
            e._pressed[0] = True
            r = e.reward()
            self.assertAlmostEqual(r, 1. if stage=='A' else 1.-3./e.REWARD_NORM)
            self.assertEqual(e.attempts[0]['radial_mm'], 11.)
            self.assertEqual(e.metrics['cap_ns'], 0.)

    @patch.object(base.ButtonBoardEnv, 'reward', return_value=1.)
    def test_stagnation(self, _):
        for stage in 'ABCD':
            e = self.fixture(stage)
            e.reward()
            e.sim.data.site_xpos[0,0] = .05
            for _step in range(45):
                r = e.reward()
            self.assertEqual(e.metrics['excursions'], 1)
            self.assertEqual(e.metrics['idle_steps'], 5)
            self.assertEqual(r < 1., stage in 'CD')


if __name__ == '__main__':
    unittest.main()
