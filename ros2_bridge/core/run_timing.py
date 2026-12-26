"""One local JSONL timeline per GUI loop. Both processes use the host monotonic clock."""
import json
import os
import time
import uuid
from pathlib import Path


class Timeline:
    def __init__(self, path=None, attempt=0, target=None):
        self.path = Path(path) if path else None
        self.attempt = attempt
        self.target = target

    @classmethod
    def start(cls, directory):
        path = Path(directory) / f"loop_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        return cls(path)

    def next_attempt(self, target):
        self.attempt += 1
        self.target = target
        self.emit("attempt_start")

    def environment(self):
        return {"P85_TIMELINE": str(self.path), "P85_ATTEMPT": str(self.attempt),
                "P85_TARGET": str(self.target)}

    @classmethod
    def child(cls):
        if not os.getenv("P85_TIMELINE"):
            return cls()
        return cls(os.environ["P85_TIMELINE"], int(os.environ["P85_ATTEMPT"]),
                   int(os.environ["P85_TARGET"]))

    def emit(self, event, **details):
        if self.path is None:
            return
        entry = dict(mono_ns=time.monotonic_ns(), wall_ns=time.time_ns(), sequence=self.path.stem,
                     attempt=self.attempt, target=self.target, event=event, **details)
        try:
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry) + "\n")
        except OSError as exc:
            print(f"[timing] {exc}", flush=True)
