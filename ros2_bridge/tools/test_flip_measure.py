"""Offline five-cap acceptance checks, using the robosuite Python environment."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import cap_probe as probe


class MeasurementTests(unittest.TestCase):
    def test_require_all_caps_and_correct_pose(self):
        measure = probe.Measure.__new__(probe.Measure)
        measure.profile = probe.PROFILES[0]
        measure.core = Mock()
        measure.args = SimpleNamespace(gate=120, max_err=8)
        measure.q_prev = measure.points = measure.prior = None
        measure.poses, measure.errs = [], []
        q = np.radians(measure.profile.degrees)
        info = SimpleNamespace(k=np.eye(3), d=[])
        self.assertIn("fail", measure.frame(None, info, q + .1))
        with patch.object(probe.CB, "compose"), patch.object(probe.LC, "too_far", return_value=None), \
                patch.object(probe.CB, "board_from_image") as detector:
            for n, err in [(4, 0), (5, 9), (5, 1)]:
                detector.return_value = dict(caps=list(range(n)), err_px=np.full(n, err),
                                             T_base_board=(np.zeros(3), np.eye(3)))
                result = measure.frame(None, info, q)
                self.assertEqual(detector.call_args.kwargs["min_caps"], 5)
                self.assertEqual("fail" in result, n < 5 or err > 8)
            self.assertEqual(len(measure.poses), 1)


if __name__ == "__main__":
    unittest.main()
