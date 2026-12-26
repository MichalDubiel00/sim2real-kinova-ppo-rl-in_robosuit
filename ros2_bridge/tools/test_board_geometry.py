"""Offline regression for the board layout shared by Measure, the bridge and mock."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.obs_core import ObsCore, SCENES


class BoardGeometryTest(unittest.TestCase):
    def test_nominal_layout_across_scenes(self):
        reference = None
        for scene in ("p85g", "p85g_flip", "p85gf2", "p85gl", "p85gl"):
            with self.subTest(scene=scene):
                core = ObsCore(SCENES[scene])
                try:
                    self.assertIsNone(core.env.board_rot_noise)
                    np.testing.assert_allclose(core.env._board_R, np.eye(3), atol=1e-8)
                    layout = np.column_stack((core.btn_offsets, core.btn_normals))
                    if reference is None:
                        reference = layout
                    np.testing.assert_allclose(layout, reference, rtol=0, atol=1e-6)
                finally:
                    core.env.close()


if __name__ == "__main__":
    unittest.main()
