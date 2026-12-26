"""Qt transport for the private loop worker. Never queue a second motion."""
import json
from PyQt5 import QtCore


class LoopClient(QtCore.QProcess):
    def __init__(self, window, directory, python):
        super().__init__(window)
        self.window = window
        self.python = python
        self.phase = None
        self.buffer = bytearray()
        self.closed = False
        self.setWorkingDirectory(directory)
        self.setProcessChannelMode(self.MergedChannels)
        self.readyReadStandardOutput.connect(self.drain)
        self.finished.connect(self.exited)
        self.errorOccurred.connect(self.error_event)

    def request(self, phase, args, trace):
        if self.phase or self.closed:
            self.window._auto_abort("loop process busy or closed")
            return
        self.phase = phase
        self.attempt = trace.attempt
        self.lines = []
        if self.state() == self.NotRunning:
            self.start(self.python, ["-u", "ros2_bridge/loop_worker.py"])
        msg = dict(phase=phase, args=args[1:], path=str(trace.path),
                   attempt=trace.attempt, target=trace.target, done=list(self.window.loop["done"]))
        data = (json.dumps(msg) + "\n").encode()
        if self.write(data) != len(data):
            self.window._auto_abort("cannot send loop request")

    def drain(self):
        self.buffer.extend(bytes(self.readAllStandardOutput()))
        while b"\n" in self.buffer:
            raw, _, self.buffer = self.buffer.partition(b"\n")
            if self.closed:
                continue
            line = raw.decode(errors="replace").rstrip()
            if line.startswith("@loop-end "):
                prefix = f"@loop-end {self.phase} {self.attempt} "
                if line not in (prefix+"0", prefix+"1"):
                    self.window._auto_abort("unexpected loop response")
                    return
                phase, self.phase = self.phase, None
                if phase == "measure":
                    self.window._measured(int(line[-1]), self.NormalExit, "\n".join(self.lines))
                else:
                    self.window._bridge_exited(int(line[-1]), self.NormalExit)
            elif self.phase == "measure":
                self.lines.append(line)
            elif self.phase == "bridge":
                self.window._read(line)

    def shutdown(self):
        self.closed = True
        self.closeWriteChannel()

    def exited(self, *_):
        self.drain()
        if not self.closed:
            for line in getattr(self, "lines", [])[-10:]:
                self.window._say(line)
            self.window._auto_abort("loop process exited unexpectedly")
        self.deleteLater()

    def error_event(self, error):
        if error == self.FailedToStart and not self.closed:
            self.window._auto_abort("loop process failed to start")
