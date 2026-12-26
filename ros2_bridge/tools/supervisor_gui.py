#!/usr/bin/env python3
"""
Supervisor GUI for hardware runs with the lab driver (docs 6.84).

Wrist camera, bridge state, target switching (pressed / skipped / pick a target), STOP,
saved poses along the route, gripper. The bridge runs as a child process (conda Python) with
--operator-topic; this window uses the system Python (PyQt5 + ROS Humble):

  source /opt/ros/humble/setup.bash
  /usr/bin/python3 ros2_bridge/tools/supervisor_gui.py

Keys: Space = pressed, N = skipped, R = retry (loop), Esc = STOP. STOP ends the bridge loop with a zero twist;
it is not an emergency stop.
"""

import json
import os
import re
import signal
import sys
import time

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, String
from PyQt5 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core.run_timing import Timeline
from tools.loop_client import LoopClient
from core.flip_start import select as select_flip
from robots.labpy import POSES_DEG, ROUTE, LOOP_LEGS, pose_error_deg   # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CONDA_PY = os.path.expanduser("~/miniconda3/envs/robosuite/bin/python")
JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
# legs whose sweep passes ~3.5 cm from the centre cap at the trained stand-off (docs 6.82)
TIGHT_LEGS = {("rl_via", "rl_start"), ("rl_start", "rl_via")}
N_BTN = 5
FLIP_SCENES = ("p85gl", "p85gf2", "p85g_flip")     # policy start pose rl_look_flip


class RosSide(Node):
    def __init__(self):
        super().__init__("rl_supervisor_gui")
        self.q = None
        self.joint_time = 0.0
        self.image = None
        self.status = None
        self.goto_result = None
        self.create_subscription(JointState, "/joint_states", self._js, 10)
        self.create_subscription(Image, "/kinova_color", self._img, 1)
        self.create_subscription(String, "/rl_supervisor/status", self._st, 10)
        self.create_subscription(Bool, "/goto_position/result", lambda m: setattr(self, "goto_result", m.data), 1)
        self.cmd_pub = self.create_publisher(String, "/rl_supervisor/cmd", 10)
        self.goto_pub = self.create_publisher(String, "/goto_position", 1)
        self.grip = None
        try:
            from control_msgs.action import GripperCommand
            self.GripperCommand = GripperCommand
            self.grip = ActionClient(self, GripperCommand, "/robotiq_gripper_controller/gripper_cmd")
        except ImportError:
            pass

    def _js(self, m):
        try:
            idx = [list(m.name).index(j) for j in JOINTS]
        except ValueError:
            return
        self.q = np.array([m.position[i] for i in idx])
        self.joint_time = time.monotonic()

    def _img(self, m):
        self.image = m

    def _st(self, m):
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass

    def cmd(self, text):
        self.cmd_pub.publish(String(data=text))

    def goto(self, name):
        self.goto_result = None
        self.goto_pub.publish(String(data=name))

    def gripper(self, pos):
        if self.grip is None or not self.grip.server_is_ready():
            return False
        g = self.GripperCommand.Goal()
        g.command.position = float(pos)
        g.command.max_effort = 50.0
        self.grip.send_goal_async(g)
        return True


def to_qimage(m):
    """sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) -> QImage (copy)."""
    enc = m.encoding.lower()
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if ch is None:
        return None
    a = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step)[:, :m.width * ch]
    a = a.reshape(m.height, m.width, ch)
    if enc.startswith("bgr"):
        a = a[..., [2, 1, 0] + ([3] if ch == 4 else [])]
    a = np.ascontiguousarray(a[..., :3] if ch == 4 else a)
    fmt = QtGui.QImage.Format_Grayscale8 if ch == 1 else QtGui.QImage.Format_RGB888
    return QtGui.QImage(a.data, m.width, m.height, a.strides[0], fmt).copy()


class Window(QtWidgets.QWidget):
    def __init__(self, ros):
        super().__init__()
        self.ros = ros
        self.worker = None
        self.proc = None
        self.meas = None
        self.goto_target = None
        self.goto_t0 = 0.0
        self.auto = None            # remaining saved poses of Auto start, None = off
        self.loop = None            # measure-between-buttons loop: dict(todo, done, last), None = off
        self.setWindowTitle("RL supervisor")
        self._build()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(40)
        for key, fn in (("Space", self.pressed), ("N", self.skipped), ("R", self.retry), ("Escape", self.stop)):
            QtWidgets.QShortcut(QtGui.QKeySequence(key), self, activated=fn)

    # ---------------------------------------------------------- layout --
    def _build(self):
        root = QtWidgets.QHBoxLayout(self)
        self.cam = QtWidgets.QLabel("no image on /kinova_color")
        self.cam.setMinimumSize(640, 480)
        self.cam.setAlignment(QtCore.Qt.AlignCenter)
        self.cam.setStyleSheet("background:#111; color:#aaa")
        root.addWidget(self.cam, 3)
        side = QtWidgets.QVBoxLayout()
        root.addLayout(side, 2)

        # bridge parameters
        g = QtWidgets.QGroupBox("Bridge")
        f = QtWidgets.QFormLayout(g)
        self.scene = QtWidgets.QComboBox()
        self.scene.addItems(["p85gl", "p85g", "p85g_flip", "p85gf2", "p85f", "p85b", "p85s", "p85", "ps"])
        self.board = QtWidgets.QLineEdit("0.81,-0.03,0.46")
        self.seq = QtWidgets.QLineEdit("0,1,2,3,4")
        self.wallx = QtWidgets.QLineEdit("-0.015")
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(10, 20000)
        self.steps.setValue(2400)
        self.nosend = QtWidgets.QCheckBox("--no-send (compute only)")
        self.csv = QtWidgets.QLineEdit("")
        self.csv.setPlaceholderText("empty = logs/hw/<date>/<scene>_<time>.csv")
        f.addRow("scene", self.scene)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.board, 1)
        self.b_meas = QtWidgets.QPushButton("Measure (caps)")
        self.b_meas.setToolTip("cap_probe.py from the current arm pose, field = prior; caps must be in view\n"
                               "(lying Spot: Home, then ~25 cm back; not from rl_start)")
        self.b_meas.clicked.connect(self.measure_board)
        hb.addWidget(self.b_meas)
        f.addRow("board x,y,z[,rx,ry,rz]", hb)
        self.range = QtWidgets.QLabel()
        self.range.setWordWrap(True)
        f.addRow("placement", self.range)
        self._range(None, "not measured")
        f.addRow("sequence", self.seq)
        f.addRow("wall x [m]", self.wallx)
        self.twall = QtWidgets.QLineEdit("0.02")
        self.twall.setToolTip("fingers stay this far behind the target cap at most; 0 = off")
        f.addRow("target wall [m]", self.twall)
        self.pwall = QtWidgets.QLineEdit("0.04")
        self.pwall.setToolTip("a latched cap within this lateral distance stops motion inward (docs 6.102); 0 = off")
        f.addRow("pressed wall [m]", self.pwall)
        self.flim = QtWidgets.QLineEdit("50")
        self.flim.setToolTip("contact force [N]: slows from 0.57x, no push at the limit, run ends at limit+30; 0 = off")
        f.addRow("force limit [N]", self.flim)
        self.track = QtWidgets.QCheckBox("--track (camera follows the board while moving)")
        self.track.setChecked(True)           # lab 11.12: btn0 4/4 with it, 1/4 without
        f.addRow("", self.track)
        f.addRow("steps", self.steps)
        f.addRow("", self.nosend)
        f.addRow("csv", self.csv)
        hb = QtWidgets.QHBoxLayout()
        self.b_start = QtWidgets.QPushButton("Start bridge")
        self.b_start.clicked.connect(self.start_bridge)
        self.b_stop = QtWidgets.QPushButton("STOP (Esc)")
        self.b_stop.setStyleSheet("background:#c62828; color:white; font-weight:bold")
        self.b_stop.clicked.connect(self.stop)
        hb.addWidget(self.b_start)
        hb.addWidget(self.b_stop)
        f.addRow(hb)
        side.addWidget(g)

        # supervisor
        g = QtWidgets.QGroupBox("Supervisor")
        v = QtWidgets.QVBoxLayout(g)
        self.state = QtWidgets.QLabel("bridge not running")
        self.state.setStyleSheet("font-family:monospace")
        v.addWidget(self.state)
        hb = QtWidgets.QHBoxLayout()
        self.b_btn = []
        for i in range(N_BTN):
            b = QtWidgets.QPushButton(f"btn{i}")
            b.setToolTip("click: make this the current target")
            b.clicked.connect(lambda _, i=i: self.ros.cmd(f"target {i}"))
            hb.addWidget(b)
            self.b_btn.append(b)
        v.addLayout(hb)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("PRESSED (Space)")
        b.setStyleSheet("background:#2e7d32; color:white; font-weight:bold; padding:10px")
        b.clicked.connect(self.pressed)
        hb.addWidget(b)
        b = QtWidgets.QPushButton("Skip (N)")
        b.clicked.connect(self.skipped)
        hb.addWidget(b)
        b = QtWidgets.QPushButton("Retry (R)")
        b.setToolTip("loop only: back to rl_look, Measure, the same button again (as after 400 steps in P85GL training)")
        b.clicked.connect(self.retry)
        hb.addWidget(b)
        v.addLayout(hb)
        side.addWidget(g)

        # poses and gripper
        g = QtWidgets.QGroupBox("Saved poses / gripper")
        v = QtWidgets.QVBoxLayout(g)
        self.pose = QtWidgets.QLabel("pose: no /joint_states")
        v.addWidget(self.pose)
        hb = QtWidgets.QHBoxLayout()
        self.b_pose = {}
        for n in ROUTE + ["rl_s", "rl_look_flip"]:
            b = QtWidgets.QPushButton(n)
            b.clicked.connect(lambda _, n=n: self.goto(n))
            hb.addWidget(b)
            self.b_pose[n] = b
        v.addLayout(hb)
        self.b_auto = QtWidgets.QPushButton("Auto start: rl_look -> Measure -> start pose of the scene")
        self.b_auto.setToolTip("from nuc / Home (via rl_look) or rl_look; from elsewhere: caps in view, <= 45 deg from Home;\n"
                               "stops on a failed or NOT OK measurement, a failed goto or a 60 s timeout")
        self.b_auto.setStyleSheet("font-weight:bold; padding:6px")
        self.b_auto.clicked.connect(self.auto_start)
        v.addWidget(self.b_auto)
        self.loop_pose = QtWidgets.QComboBox()
        self.loop_pose.addItems(["rl_start", "rl_look_flip", "rl_s"])
        self.flip_height = QtWidgets.QDoubleSpinBox()
        self.flip_height.setRange(0, .65)
        self.flip_height.setDecimals(3)
        self.flip_height.setSingleStep(.01)
        self.flip_height.setSpecialValueText("off (via rl_look)")
        self.flip_height.setPrefix("Single pose | Kinova base [m] ")
        self.flip_height.setToolTip("P85GL Loop only. Experimental. Arm base height 0.20 / 0.40 / 0.62 m (±5 mm). "
                                   "Requires a verified saved Kortex action and return path. Start at that pose.")
        self.scene.currentTextChanged.connect(self._scene_changed)
        self.loop_pose.setToolTip("policy start pose of the loop; sim P85G n=100 base 0.20 (docs 6.104): rl_start 94/100, "
                                  "rl_s 49/100, no loop 77/100; rl_look_flip (scene p85g_flip, docs 6.108): sim 50/56; scene p85gl (docs 6.109): sim loop 93/84/74; measure at rl_look, start the policy at rl_look_flip")
        v.addWidget(self.loop_pose)
        v.addWidget(self.flip_height)
        self.reuse = QtWidgets.QCheckBox("P85GL Loop: keep PPO and ObsCore loaded (experimental)")
        self.reuse.setToolTip("One process per loop. Fresh Measure and control state for each attempt.")
        v.addWidget(self.reuse)
        self._scene_changed(self.scene.currentText())
        self.latched = QtWidgets.QLineEdit("")
        self.latched.setPlaceholderText("latched before the loop, e.g. 0,1 (continue an aborted run)")
        v.addWidget(self.latched)
        self.b_loop = QtWidgets.QPushButton("Loop: Measure -> press -> return")
        self.b_loop.setToolTip("Default from rl_look, single pose from the selected saved action; the sequence field gives the order; one bridge run per button\n"
                               "with --done and --retreat 0.10; Esc aborts (a running goto: E-stop)")
        self.b_loop.setStyleSheet("font-weight:bold; padding:6px")
        self.b_loop.clicked.connect(self.loop_start)
        v.addWidget(self.b_loop)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Close gripper")
        b.clicked.connect(lambda: self._grip(0.8))
        hb.addWidget(b)
        b = QtWidgets.QPushButton("Open gripper")
        b.clicked.connect(lambda: self._grip(0.0))
        hb.addWidget(b)
        v.addLayout(hb)
        side.addWidget(g)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setStyleSheet("font-family:monospace; font-size:9pt")
        side.addWidget(self.log, 1)

    # ---------------------------------------------------------- bridge --
    def _finish_loop(self):
        self.loop = None
        if self.worker:
            self.worker.shutdown()
            self.worker = None

    def running(self):
        if self.worker:
            return self.worker.phase == "bridge"
        return self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning

    def _profile_ready(self, profile):
        return (self.scene.currentText() == "p85gl" and time.monotonic() - self.ros.joint_time < .5
                and profile.matches(self.ros.q))

    def _event(self, event, **details):
        if self.loop is not None:
            self.loop["timeline"].emit(event, **details)

    def start_bridge(self, *_, loop_t=None):
        if self.running() or (self.meas is not None and self.meas.state() != QtCore.QProcess.NotRunning):
            return
        args = ["ros2_bridge/bridge_node.py", "--scene", self.scene.currentText(), "--backend", "labpy",
                "--board", self.board.text().strip(),
                "--sequence", self.seq.text().strip() if loop_t is None else str(loop_t),
                "--operator-topic", "--wall-x", self.wallx.text().strip(),
                "--target-wall", self.twall.text().strip() or "0", "--steps", str(self.steps.value()),
                "--pressed-wall", self.pwall.text().strip() or "0",
                "--force-limit", self.flim.text().strip() or "50"]
        if self.track.isChecked():
            args.append("--track")
        dry = self.nosend.isChecked()
        if loop_t is not None and self.loop.get("profile"):
            dry = self.loop["dry"]
        if dry:
            args.append("--no-send")
        if loop_t is not None:
            profile = self.loop.get("profile")
            if profile:
                if not self._profile_ready(profile):
                    self._auto_abort("wrong scene or arm moved after Measure")
                    return
                args += ["--flip-profile", profile.name]
            args += ["--retreat", "0.10"]
            if self.loop["done"]:
                args += ["--done", ",".join(str(t) for t in self.loop["done"])]
        csv = self.csv.text().strip()
        if not csv:   # always keep a CSV: one timestamp per loop, per run otherwise
            stamp = self.loop.setdefault("stamp", time.strftime("%H%M%S")) if loop_t is not None \
                else time.strftime("%H%M%S")
            csv = f"logs/hw/{time.strftime('%F')}/{self.scene.currentText()}_{stamp}.csv"
        if csv:
            if loop_t is not None:
                root, ext = os.path.splitext(csv)
                trace = self.loop["timeline"]
                csv = f"{root}_{trace.path.stem}_a{trace.attempt:02d}_b{loop_t}{ext or '.csv'}"
            os.makedirs(os.path.dirname(os.path.join(REPO, csv)) or REPO, exist_ok=True)
            args += ["--log-csv", csv]
        if loop_t is not None and self.loop.get("persistent"):
            self.ros.status = None
            self._event("bridge_start", csv=csv, dry=dry)
            self.worker.request("bridge", args, self.loop["timeline"])
            return
        self.proc = QtCore.QProcess(self)
        self.proc.setWorkingDirectory(REPO)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._bridge_exited)
        self._say("[gui] " + " ".join([CONDA_PY] + args))
        self.ros.status = None
        if not self.nosend.isChecked():
            self._range(None, "measure again after this run (Spot may have moved)")
        if loop_t is not None:
            env = QtCore.QProcessEnvironment.systemEnvironment()
            for key, value in self.loop["timeline"].environment().items():
                env.insert(key, value)
            self.proc.setProcessEnvironment(env)
            self._event("bridge_start", csv=csv, dry=dry)
        self.proc.start(CONDA_PY, args)

    def _range(self, ok, text):
        """Board placement against the training range: True green, False red, None grey."""
        self.range.setText({True: "OK  ", False: "NOT OK  ", None: ""}[ok] + text)
        self.range.setStyleSheet("color:white; font-weight:bold; padding:6px; background:"
                                 + {True: "#2e7d32", False: "#c62828", None: "#757575"}[ok])

    def measure_board(self):
        if self.running() or (self.meas is not None and self.meas.state() != QtCore.QProcess.NotRunning):
            return
        day = time.strftime("%Y-%m-%d")
        os.makedirs(os.path.join(REPO, "logs/hw", day), exist_ok=True)
        img = f"logs/hw/{day}/caps_{time.strftime('%H%M%S')}.png"
        args = ["ros2_bridge/tools/cap_probe.py", "--scene", self.scene.currentText(),
                "--prior", self.board.text().strip(), "--save", img]
        if self.loop and self.loop.get("profile"):
            profile = self.loop["profile"]
            if not self._profile_ready(profile):
                self._auto_abort(f"arm not at {profile.name}")
                return
            args += ["--flip-profile", profile.name]
        if self.worker:
            self.b_meas.setEnabled(False)
            self._range(None, "measuring...")
            self._event("measure_start", image=img)
            self.worker.request("measure", args, self.loop["timeline"])
            return
        self.meas = QtCore.QProcess(self)
        self.meas.setWorkingDirectory(REPO)
        self.meas.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.meas.finished.connect(self._measured)
        self._say("[gui] " + " ".join([CONDA_PY] + args))
        self.b_meas.setEnabled(False)
        self._range(None, "measuring...")
        self._event("measure_start", image=img)
        self.meas.start(CONDA_PY, args)

    def _measured(self, code, _status, out=None):
        self._event("measure_end", code=code)
        self.b_meas.setEnabled(True)
        if out is None:
            out = bytes(self.meas.readAllStandardOutput()).decode(errors="replace")
        board = rng = None
        for line in out.splitlines():
            if "robosuite" in line:
                continue
            self._say(line)
            if line.startswith("--board ") and "#" not in line:
                board = line.split()[1]
            if line.startswith("[range] "):
                rng = line[8:].split(": ", 1)
        if code == 0 and board:
            self.board.setText(board)
            if rng:
                self._range(rng[0] == "OK", rng[1])
            self._say(f"[gui] board field <- {board} (check the saved image before Start)")
        else:
            self._say("[gui] measurement failed: board field unchanged")
            self._range(False, "measurement failed, see the log")
        if self.auto is not None:
            if code == 0 and board and rng and rng[0] == "OK":
                self._auto_next()
            else:
                self._auto_abort("measurement failed or placement NOT OK")

    def _read(self, txt=None):
        if txt is None:
            txt = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        for line in txt.rstrip().splitlines():
            if "robosuite" not in line:
                self._say(line)
            if self.loop is not None:
                m = re.match(r"\[operator\] btn(\d): (PRESSED|SKIPPED)", line)
                if m:
                    self.loop["last"] = (int(m.group(1)), m.group(2).lower())

    def _bridge_exited(self, code, _status):
        self._event("bridge_end", code=code)
        self._say(f"[gui] bridge exited ({code})")
        if self.loop is None:
            return
        t, last = self.loop["todo"][0], self.loop["last"]
        if (self.loop.get("profile") or self.loop.get("persistent")) and self.loop["dry"]:
            self._auto_abort("dry run finished, no return command")
            return
        if (self.loop.get("profile") or self.loop.get("persistent")) and (code != 0 or _status != QtCore.QProcess.NormalExit):
            self._auto_abort("bridge failed")
            return
        # the exit code is not checked: zenoh may fail to close the session after a finished run (lab 11.12)
        if last is None or last[0] != t:
            self._say(f"[gui] loop STOPPED at btn{t}: no PRESSED/SKIPPED from the bridge (exit {code})")
            self._finish_loop()
            return
        again = self.loop.pop("retry", False) and last[1] != "pressed"
        if not again:
            self.loop["todo"].pop(0)
        if last[1] == "pressed":
            self.loop["done"].append(t)
        self._say(f"[gui] loop: btn{t} {'RETRY' if again else last[1]}; latched {self.loop['done']}, left {self.loop['todo']}")
        if not self.loop["todo"]:
            self._say(f"[gui] loop finished: {len(self.loop['done'])} pressed ({self.loop['done']})")
            self._finish_loop()
            return
        self.loop["last"] = None
        self.loop["timeline"].next_attempt(self.loop["todo"][0])
        # after --retreat the arm is between poses: straight back to the start pose, then measure again
        self.auto = self._loop_moves(back=True, profile=self.loop.get("profile"))
        self._say("[gui] loop: " + " -> ".join(self.auto))
        self._auto_next()

    def _loop_moves(self, back, profile=None):
        """Saved-pose moves of one loop step; back: first from the retreat point to the start pose and up to rl_look."""
        if profile:
            return profile.moves(back)
        lp = self.loop_pose.currentText()
        if lp in ("rl_s", "rl_look_flip"):
            return ([lp, "rl_look"] if back else []) + ["MEASURE", lp, "BRIDGE"]
        up = ["rl_start", "rl_via", "Home", "rl_look"]
        return (up if back else []) + ["MEASURE", "Home", "rl_via", "rl_start", "BRIDGE"]

    def loop_start(self):
        busy = self.meas is not None and self.meas.state() != QtCore.QProcess.NotRunning
        if self.running() or busy or self.goto_target or self.auto is not None or self.loop is not None:
            return
        try:
            todo = [int(x) for x in self.seq.text().split(",") if x.strip()]
        except ValueError:
            self._say("[gui] loop: sequence must be like 0,1,2,3,4")
            return
        here, err = self.nearest()
        profile = None
        if self.flip_height.value():
            if self.scene.currentText() != "p85gl":
                self._say("[gui] single pose requires p85gl")
                return
            try:
                profile = select_flip(self.flip_height.value())
            except ValueError as exc:
                self._say(f"[gui] {exc}")
                return
            if not self._profile_ready(profile):
                self._say(f"[gui] start at verified saved action {profile.name} (within 1 deg)")
                return
        elif here != "rl_look" or err > 3.0:
            self._say(f"[gui] loop: start at rl_look (now {here}, {err:.0f} deg)")
            return
        if not profile and (self.loop_pose.currentText() == "rl_look_flip") != (self.scene.currentText() in FLIP_SCENES):
            self._say("[gui] loop: start pose rl_look_flip goes with scenes p85gl / p85gf2 / p85g_flip only (and back)")
            return
        persistent = self.reuse.isChecked() and self.scene.currentText() == "p85gl"
        if persistent and self.nosend.isChecked() and not profile:
            self._say("[gui] dry run blocked: this route needs saved-pose moves")
            return
        if persistent and any(t not in range(N_BTN) for t in todo):
            self._say("[gui] target outside 0..4")
            return
        moves = self._loop_moves(back=False, profile=profile)
        note = (f"Experimental {profile.name}. Saved action and retreat-to-start path verified?\n"
                if profile else "")
        r = QtWidgets.QMessageBox.question(
            self, "Loop", ("Shared process, fresh Measure each time.\n" if persistent else "") + note + f"buttons {todo} (latched {self.latched.text() or 'none'}), each: " + " -> ".join(moves) + "\nthen retreat 10 cm -> "
            + " -> ".join(self._loop_moves(back=True, profile=profile)[:-1]) + ("\nrl_via <-> rl_start passes ~3.5 cm from the centre cap.\n"
               if self.loop_pose.currentText() == "rl_start" else "\n") +
            "Moves run WITHOUT further questions. Path clear? E-stop in hand? Deck locked? (Esc aborts)")
        if r != QtWidgets.QMessageBox.Yes:
            return
        try:
            done0 = [int(x) for x in self.latched.text().split(",") if x.strip()]
        except ValueError:
            self._say("[gui] loop: latched must be like 0,1")
            return
        todo = [t for t in todo if t not in done0]
        if not todo:
            self._say("[gui] no remaining targets")
            return
        trace = Timeline.start(os.path.join(REPO, "logs/hw", time.strftime("%F")))
        self.loop = dict(todo=todo, done=done0, last=None, timeline=trace, profile=profile,
                         dry=self.nosend.isChecked(), persistent=persistent)
        if persistent:
            self.worker = LoopClient(self, REPO, CONDA_PY)
            self._say("[gui] one process for this P85GL loop")
        if profile:
            self._say(f"[gui] single pose {profile.name}, five caps required")
        self._say(f"[timing] {trace.path}")
        trace.next_attempt(todo[0])
        self.auto = moves
        self._say("[gui] loop: " + " -> ".join(moves))
        self._auto_next()

    # ------------------------------------------------------ auto start --
    def auto_start(self):
        busy = self.meas is not None and self.meas.state() != QtCore.QProcess.NotRunning
        if self.running() or busy or self.goto_target or self.auto is not None:
            return
        here, err = self.nearest()
        if here is None:
            self._say("[gui] no /joint_states")
            return
        flip = self.scene.currentText() in FLIP_SCENES
        if flip and (err > 3.0 or here not in ("nuc", "rl_look", "Home")):
            self._say(f"[gui] auto: {err:.0f} deg from {here}; start from nuc, rl_look or Home")
            return
        if flip:
            moves = ([] if here == "rl_look" else ["rl_look"]) + ["MEASURE", "rl_look_flip"]
        elif err <= 3.0:
            if here not in ("nuc", "rl_look", "Home"):
                self._say(f"[gui] auto: at {here}; start from nuc, rl_look or Home")
                return
            # saved poses: drive to rl_look, measure there, then on to rl_start
            moves = ([] if here == "rl_look" else ["rl_look"]) + ["MEASURE", "Home", "rl_via", "rl_start"]
        else:
            e_home = float(pose_error_deg(self.ros.q, "Home").max())
            if e_home > 45.0:
                self._say(f"[gui] auto: {e_home:.0f} deg from Home (max 45): move closer or use a saved pose")
                return
            moves = ["MEASURE", "Home", "rl_via", "rl_start"]
        r = QtWidgets.QMessageBox.question(
            self, "Auto start", " -> ".join(moves) + "\n(MEASURE = cap_probe from that pose)\n"
            + ("" if flip else "rl_via -> rl_start passes ~3.5 cm from the centre cap; Spot moved back ~5 cm?\n") +
            "Path clear? E-stop in hand? (Esc aborts the sequence, not a running goto)")
        if r != QtWidgets.QMessageBox.Yes:
            return
        self.auto = moves
        self._say("[gui] auto: " + " -> ".join(moves))
        self._auto_next()

    def _auto_next(self):
        if not self.auto:
            self.auto = None
            self._say("[gui] auto: at the start pose - check the caps image, then Start bridge")
            return
        name = self.auto.pop(0)
        if name == "BRIDGE":
            self.auto = None
            if self.loop is None:
                return
            self._say(f"[gui] loop: bridge for btn{self.loop['todo'][0]} (latched {self.loop['done']})")
            self.start_bridge(loop_t=self.loop["todo"][0])
            return
        if name == "MEASURE":
            # let the arm settle after a goto before taking frames
            moves = self.auto
            QtCore.QTimer.singleShot(1000, lambda: self.auto is moves and self.measure_board())
            return
        self.goto_target, self.goto_t0 = name, time.time()
        self._event("goto_start", pose=name)
        self.ros.goto(name)
        self._say(f"[gui] auto: goto {name}")

    def _auto_abort(self, why):
        self._event("abort", reason=why)
        self.auto = None
        if self.loop is not None:
            self._say(f"[gui] loop ABORTED (latched {self.loop['done']})")
            self._finish_loop()
        self._say(f"[gui] auto ABORTED: {why}")

    def stop(self):
        if self.worker:
            worker = self.worker
            if worker.phase == "bridge":
                self.ros.cmd("stop")
            self._auto_abort("Esc (a running goto still needs E-stop)")
            if worker.phase and worker.processId() > 0:
                try:
                    os.kill(worker.processId(), signal.SIGINT)
                except ProcessLookupError:
                    pass
            return
        self._event("abort", reason="stop")
        if self.loop is not None:
            self._say(f"[gui] loop ABORTED (latched {self.loop['done']})")
            self._finish_loop()
        if self.auto is not None:
            self._auto_abort("Esc (a running goto is not stopped by the GUI: E-stop)")
        if self.running():
            self.ros.cmd("stop")
            pid = self.proc.processId()
            # SIGINT if the loop does not end by itself (still homing, etc.): the bridge zeroes on exit
            QtCore.QTimer.singleShot(1500, lambda: self.running() and os.kill(pid, signal.SIGINT))
            self._say("[gui] STOP sent")

    def pressed(self):
        if self.running():
            self.ros.cmd("pressed")
            self._event("operator_cmd", decision="pressed")

    def skipped(self):
        if self.running():
            if self.loop is not None:
                self.loop.pop("retry", None)
            self.ros.cmd("skipped")
            self._event("operator_cmd", decision="skipped")

    def retry(self):
        """Loop: end this bridge run without a press, keep the button first in the list."""
        if self.running() and self.loop is not None:
            self.loop["retry"] = True
            self.ros.cmd("skipped")
            self._event("operator_cmd", decision="retry")

    def _scene_changed(self, scene):
        """Start pose that belongs to the scene (the bridge refuses any other)."""
        self.reuse.setEnabled(scene == "p85gl")
        self.flip_height.setEnabled(scene == "p85gl")
        if scene != "p85gl":
            self.flip_height.setValue(0)
        flip = scene in FLIP_SCENES
        if flip or self.loop_pose.currentText() == "rl_look_flip":
            self.loop_pose.setCurrentText("rl_look_flip" if flip else "rl_start")

    # ----------------------------------------------------------- poses --
    def nearest(self):
        if self.ros.q is None:
            return None, None
        errs = {n: float(pose_error_deg(self.ros.q, n).max()) for n in POSES_DEG}
        n = min(errs, key=errs.get)
        return n, errs[n]

    def goto(self, name):
        if self.running():
            self._say("[gui] bridge running: no saved-pose moves")
            return
        here, err = self.nearest()
        if here is None:
            self._say("[gui] no /joint_states")
            return
        if err > 3.0:
            # between poses (after a run: rl_start; after the cap measurement ~40 deg from Home: Home),
            # straight in joint space
            ok = {"rl_start", "rl_s", "rl_look_flip"} | ({here} if err <= 45.0 else set())
            if name not in ok:
                self._say(f"[gui] arm between poses ({err:.0f} deg from {here}): only {sorted(ok)} allowed")
                return
            r = QtWidgets.QMessageBox.question(
                self, f"Back to {name}", f"The arm is not at a saved pose. {name} is reached by a straight "
                                         "joint-space move, which may sweep near the board.\nPath clear? "
                                         "E-stop in hand?")
            if r != QtWidgets.QMessageBox.Yes:
                return
            self.goto_target, self.goto_t0 = name, time.time()
            self.ros.goto(name)
            self._say(f"[gui] goto {name} (from between poses, {err:.0f} deg from {here})")
            return
        if here == name or (here, name) in LOOP_LEGS:   # same pose: settle the last degrees
            self.goto_target, self.goto_t0 = name, time.time()
            self.ros.goto(name)
            self._say(f"[gui] goto {name}")
            return
        if here not in ROUTE or name not in ROUTE:
            self._say(f"[gui] {here} -> {name} not allowed (rl_s only to/from rl_look)")
            return
        i, j = ROUTE.index(here), ROUTE.index(name)
        if abs(i - j) != 1:
            self._say(f"[gui] {here} -> {name} not allowed: route {' -> '.join(ROUTE)}, one leg at a time")
            return
        if (here, name) in TIGHT_LEGS:
            r = QtWidgets.QMessageBox.question(
                self, "Tight leg", f"{here} -> {name} passes ~3.5 cm from the centre cap.\n"
                                   "Spot moved back ~5 cm? E-stop in hand?")
            if r != QtWidgets.QMessageBox.Yes:
                return
        self.goto_target, self.goto_t0 = name, time.time()
        self.ros.goto(name)
        self._say(f"[gui] goto {name}")

    def _grip(self, pos):
        if not self.ros.gripper(pos):
            self._say("[gui] gripper action server not available")

    # ------------------------------------------------------------ tick --
    def _tick(self):
        rclpy.spin_once(self.ros, timeout_sec=0.0)
        m = self.ros.image
        if m is not None:
            qi = to_qimage(m)
            if qi is not None:
                self.cam.setPixmap(QtGui.QPixmap.fromImage(qi).scaled(
                    self.cam.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
            else:
                self.cam.setText(f"image encoding {m.encoding!r} not supported")
            self.ros.image = None
        here, err = self.nearest()
        if here is not None:
            self.pose.setText(f"pose: nearest {here} ({err:.1f} deg)" + ("" if err < 3 else "  - between poses"))
        if self.flip_height.value():
            try:
                profile = select_flip(self.flip_height.value())
                ready = "ready" if self._profile_ready(profile) else "check joints / joint data"
                self.pose.setText(f"Loop: {profile.name} ({ready})")
            except ValueError:
                self.pose.setText("Loop: unsupported height, use 0.20 / 0.40 / 0.62 m")
        if self.goto_target and self.ros.goto_result is not None:
            self._say(f"[gui] goto {self.goto_target}: result {self.ros.goto_result} "
                      f"after {time.time() - self.goto_t0:.1f} s")
            ok = self.ros.goto_result
            self._event("goto_end", pose=self.goto_target, ok=ok)
            self.goto_target = None
            if self.auto is not None:
                self._auto_next() if ok else self._auto_abort("goto failed")
        elif self.goto_target and self.auto is not None and time.time() - self.goto_t0 > 60.0:
            self._auto_abort(f"goto {self.goto_target}: no result after 60 s")
            self.goto_target = None
        moving = self.running()
        single = bool(self.loop and (self.loop.get("profile") or self.loop.get("persistent")))
        self.reuse.setEnabled(self.loop is None and self.auto is None and self.scene.currentText() == "p85gl")
        self.scene.setEnabled(not single)
        self.nosend.setEnabled(not single)
        self.flip_height.setEnabled(self.loop is None and self.auto is None and self.scene.currentText() == "p85gl")
        requested = self.flip_height.value() > 0 or self.worker is not None
        self.loop_pose.setEnabled(not requested and self.loop is None)
        measuring = self.meas is not None and self.meas.state() != QtCore.QProcess.NotRunning
        self.b_meas.setEnabled(not measuring and not requested and self.auto is None and not moving)
        for b in self.b_pose.values():
            b.setEnabled(not single and not moving and self.goto_target is None)
        self.b_start.setEnabled(not requested and not moving and self.auto is None)
        self.b_auto.setEnabled(not requested and not moving and self.auto is None and self.goto_target is None)
        self.b_loop.setEnabled(not moving and self.auto is None and self.goto_target is None and self.loop is None)
        s = self.ros.status
        if s is None:
            self.state.setText("bridge running, waiting for state" if moving else "bridge not running")
            for b in self.b_btn:
                b.setStyleSheet("")
            return
        done = s.get("done", {})
        cur = s.get("target") if s.get("state") == "running" else None
        for i, b in enumerate(self.b_btn):
            r = done.get(str(i))
            b.setStyleSheet("background:#2e7d32;color:white" if r == "pressed" else
                            "background:#757575;color:white" if r == "skipped" else
                            "background:#f9a825;font-weight:bold" if i == cur else "")
        if s.get("state") == "running":
            self.state.setText(f"step {s['step']:5d}  target btn{s['target']}  ({s['k_tgt']} st.)\n"
                               f"dist {1000 * s['dist']:5.0f} mm  align {s['align']:5.1f} deg\n"
                               f"|v| {s['v']:.3f} m/s  |w| {s['w']:.3f} rad/s  js {s['age_ms']:.0f} ms\n"
                               f"{s.get('flags', '')}")
        else:
            res = ", ".join(f"btn{t} {'OK' if o else '--'}" for t, o, _ in s.get("result", []))
            self.state.setText(f"ended: {res or 'no targets finished'}")

    def _say(self, text):
        self.log.appendPlainText(text)
        if not hasattr(self, "_log_path"):   # whole session log on disk, next to the run CSVs
            self._log_path = os.path.join(REPO, "logs", "hw", time.strftime("%F"), f"gui_{time.strftime('%H%M%S')}.log")
            os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        with open(self._log_path, "a") as fh:
            fh.write(text + "\n")

    def closeEvent(self, e):
        if self.worker:
            worker = self.worker
            self.stop()
            worker.waitForFinished(3000)
        elif self.running():
            self.stop()
            self.proc.waitForFinished(3000)
        e.accept()


def main():
    rclpy.init()
    ros = RosSide()
    app = QtWidgets.QApplication(sys.argv)
    w = Window(ros)
    w.resize(1280, 760)
    w.show()
    rc = app.exec_()
    ros.destroy_node()
    try:
        rclpy.shutdown()
    except RuntimeError as e:      # zenoh: "Failed to close the session" (lab 11.12)
        print(f"[ros] shutdown: {e}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
