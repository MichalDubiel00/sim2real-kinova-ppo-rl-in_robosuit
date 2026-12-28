"""Offline checks. Run under the system Python with ROS Humble sourced."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.run_timing import Timeline
from tools import supervisor_gui as gui
from tools.replay_stagnation import alarm
from tools.summarize_loop import summarize


class LoopTests(unittest.TestCase):
    def test_timing_and_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = Timeline.start(folder)
            trace.next_attempt(3)
            window = Mock()
            window.running.return_value = False
            window.meas = None
            window.loop_pose.currentText.return_value = "rl_look_flip"
            window._loop_moves = gui.Window._loop_moves.__get__(window)
            window.scene.currentText.return_value = "p85gl"
            for field in ("board", "wallx", "twall", "pwall", "flim"):
                getattr(window, field).text.return_value = "0"
            window.loop = dict(timeline=trace, last=(3, "skipped"), retry=True, todo=[3], done=[])
            window._event = gui.Window._event.__get__(window)
            window.csv.text.return_value = str(Path(folder) / "policy.csv")
            window.nosend.isChecked.return_value = True
            for index in (1, 2):
                with patch.object(gui.QtCore, "QProcess"):
                    gui.Window.start_bridge(window, loop_t=3)
                env = window.proc.setProcessEnvironment.call_args.args[0]
                with patch.dict(os.environ, {k: env.value(k) for k in trace.environment()}):
                    child = Timeline.child()
                self.assertEqual(child.attempt, index)
                self.assertEqual(child.path, trace.path)
                child.emit("first_output", send=False)
                trace.emit("operator_cmd", decision="retry" if index == 1 else "pressed")
                child.emit("operator_received", decision="skipped" if index == 1 else "pressed")
                if index == 2:
                    window.loop["last"] = (3, "pressed")
                gui.Window._bridge_exited(window, 0, None)
            events = list(map(json.loads, trace.path.read_text().splitlines()))
            self.assertEqual(len({e["csv"] for e in events if "csv" in e}), 2)
            rows = list(summarize(events))
            self.assertEqual([r["result"] for r in rows], ["skipped", "pressed"])
            for row in rows:
                self.assertAlmostEqual(row["total_s"], sum(v for k, v in row.items()
                                                           if k.endswith("_s") and k != "total_s"))

    def test_incomplete(self):
        rows = list(summarize([dict(sequence="a", attempt=1, target=0, mono_ns=0, event="attempt_start")]))
        self.assertEqual(rows[0]["result"], "incomplete")

    def test_stagnation(self):
        self.assertIsNone(alarm([(t, 400-t) for t in range(60)]))
        self.assertIsNone(alarm([(t, 60) for t in range(60)]))
        self.assertEqual(alarm([(t, 60+80*(t%2)) for t in range(60)], window=20), 20)


if __name__ == "__main__":
    unittest.main()
