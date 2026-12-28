"""Offline FLIP F checks including a hard reset and a deterministic fixed-order replay."""
import hashlib
import unittest

import numpy as np
from training.flip_train import E2, settings
from training.flip_f import plan, FixedEval, PROFILES, stage_at
from training.flip_e import precision_cost
from training.flip_tool import check_tool
from training.train_board import env_kwargs_from_cfg


class ClosedTool(unittest.TestCase):
    def test_parent(self):
        self.assertEqual(hashlib.sha256(E2.read_bytes()).hexdigest(), plan()['parent_sha256'])

    def test_schedule(self):
        spec = plan()['stages']['F']
        phases = spec['schedule']
        self.assertEqual([stage_at(phases, step)['radius_mm']
                          for step in (0, 1999999, 2000000, 3999999, 4000000)], [20, 20, 15, 15, 10])
        a = dict(pressed=True, fresh_latch=True, latch_radius_mm=10., tip_pad_share=0.)
        for phase in phases:
            cfg = dict(spec['precision'], **phase)
            centred = precision_cost(a, cfg)
            self.assertLess(centred, precision_cost(dict(a, latch_radius_mm=22.), cfg))
            self.assertEqual(centred - precision_cost(dict(a, tip_pad_share=1.), cfg), phase['tip_weight'])
            self.assertEqual(precision_cost(dict(a, fresh_latch=False), cfg), 18.)
            self.assertEqual(precision_cost(dict(a, pressed=False), cfg), 0.)

    def test_fixed(self):
        cfg = settings('C')
        cfg['experiment']['closed_tool'] = plan()['stages']['F']['closed_tool']
        env = FixedEval(env_kwargs_from_cfg(cfg), cfg['experiment'], PROFILES[1])
        try:
            obs, _ = env.reset()
            self.assertEqual((obs.shape, env.action_space.shape), ((120,), (7,)))
            e = env._env
            self.assertEqual(e._order, list(range(5)))
            self.assertEqual(e._base_z, .40)
            self.assertEqual(e._delay_d, 0)
            check_tool(e)
            for _ in range(5):
                env.step(np.zeros(7))
            check_tool(e)
            env.restart_eval()
            again, _ = env.reset()
            np.testing.assert_allclose(obs, again, atol=1e-6)
            check_tool(e)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
