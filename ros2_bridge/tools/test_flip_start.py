"""Offline checks for the optional single-pose loop, no ROS node or robot."""
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.flip_start import PROFILES, select
from tools import supervisor_gui as gui


class TestSinglePose(unittest.TestCase):
    def test_select(self):
        for height, pose in zip([.195, .4, .62], PROFILES):
            self.assertEqual(select(height), pose)
            self.assertTrue(pose.matches(np.radians(pose.degrees) + 2*np.pi))
            self.assertFalse(pose.matches(np.radians([0,-31.9,-143.3,180,-11.5,270])))
            self.assertFalse(pose.matches(None))
            self.assertEqual(pose.moves(False), ["MEASURE","BRIDGE"])
            self.assertEqual(pose.moves(True), [pose.name,"MEASURE","BRIDGE"])
        for height in (.1, .3, .50, .7, float('nan')):
            with self.assertRaises(ValueError):
                select(height)

    def test_gui(self):
        app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
        ros = Mock(q=None)
        window = gui.Window(ros)
        window.timer.stop()
        self.assertEqual(window.flip_height.value(), 0)
        self.assertEqual(window._loop_moves(False), ["MEASURE","rl_look_flip","BRIDGE"])
        with patch.object(gui.QtWidgets.QMessageBox, 'question', return_value=gui.QtWidgets.QMessageBox.Yes), \
                patch.object(gui, 'Timeline'), patch.object(window, '_auto_next'):
            for profile in PROFILES:
                ros.q = np.radians(profile.degrees)
                window.flip_height.setValue(profile.height)
                ros.joint_time = 0.
                window.loop_start()
                self.assertIsNone(window.loop)
                ros.joint_time = time.monotonic()
                window.loop_start()
                self.assertEqual(window.auto, ["MEASURE", "BRIDGE"])
                self.assertEqual(window.loop["profile"], profile)
                window.loop.update(last=(0, "skipped"), retry=True)
                window._bridge_exited(0, gui.QtCore.QProcess.NormalExit)
                self.assertEqual(window.auto, profile.moves(True))
                self.assertEqual(window.loop["todo"][0], 0)
                window.loop['dry'] = True
                window._bridge_exited(0, gui.QtCore.QProcess.NormalExit)
                self.assertIsNone(window.loop)
                self.assertIsNone(window.auto)
        ros.goto.assert_not_called()
        window.deleteLater()
        app.processEvents()


if __name__ == '__main__':
    unittest.main()
