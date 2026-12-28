"""One private stdin/stdout worker per P85GL GUI loop. No ROS services between attempts."""
import json
import sys
import traceback

import bridge_node as bridge
from core.run_timing import Timeline
from tools import cap_probe


class Session:
    def __init__(self):
        self.core = self.model = self.board = None
        self.trace = Timeline()
        self.profile = None
        self.failed = False

    def latched_points(self, points):
        # The board remains fixed when an E-stop latches. Only the cap moves.
        adjusted = points.copy()
        stroke = self.core.env.button_estop_profile["x_stroke"]
        for i in self.done:
            adjusted[i] -= self.core.btn_normals[i] * stroke
        return adjusted

    def resources(self, args):
        if self.model is None:
            from stable_baselines3 import PPO
            self.trace.emit("ppo_start")
            self.model = PPO.load(bridge.scene_for(args)["model"], device="cpu")
            self.trace.emit("ppo_end")
        else:
            self.trace.emit("ppo_reused")
        return self.core, self.model

    def run(self, msg):
        if self.failed:
            raise ValueError("aborted session")
        self.failed = True
        trace = Timeline(msg["path"], msg["attempt"], msg["target"])
        if not trace.path or trace.target not in range(5):
            raise ValueError("missing timeline or invalid target")
        phase = msg["phase"]
        if phase not in ("measure", "bridge"):
            raise ValueError("invalid loop phase")
        tool = cap_probe if phase == "measure" else bridge
        args = tool.parse_args(msg["args"])
        if args.scene != "p85gl" or (self.core is not None and
                (self.trace.path != trace.path or self.profile != args.flip_profile)):
            raise ValueError("scene, sequence or start changed")
        if phase == "measure":
            if self.board is not None or trace.attempt != self.trace.attempt + 1 or args.bag or args.frames != 20:
                raise ValueError("expected next live measurement")
            self.trace = trace
            if self.core is None:
                self.profile = args.flip_profile
                trace.emit("core_start")
                self.core = bridge.ObsCore(bridge.scene_for(args))
                trace.emit("core_end")
            else:
                trace.emit("core_reused")
            self.done = frozenset(msg.get("done", []))
            if not self.done.issubset(range(5)) or trace.target in self.done:
                raise ValueError("invalid latched targets")
            trace.emit("measure_latched", buttons=sorted(self.done))
            rc = cap_probe.main(args, self)
            if not self.board:
                return 1
        else:
            if (not self.board or args.board != self.board or trace.attempt != self.trace.attempt
                    or trace.target != self.trace.target or args.sequence != str(trace.target)
                    or args.backend != "labpy" or not args.operator_topic or args.model
                    or args.home or args.home_safe or args.skip_check or args.step_test
                    or args.no_wall or args.force_limit <= 0 or args.retreat != .1):
                raise ValueError("expected matching measured board and single checked target")
            if frozenset(map(int, filter(None, args.done.split(",")))) != self.done:
                raise ValueError("latched buttons changed after Measure")
            self.board = None
            rc = bridge.main(args, self)
        self.failed = bool(rc)
        return rc


def main():
    session = Session()
    try:
        for line in sys.stdin:
            msg = json.loads(line)
            rc = session.run(msg)
            print(f"\n@loop-end {msg['phase']} {msg['attempt']} {rc}", flush=True)
            if rc:
                return rc
    except (Exception, KeyboardInterrupt):
        traceback.print_exc()
        return 1
    finally:
        if session.core is not None:
            session.core.env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
