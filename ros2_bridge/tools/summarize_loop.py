"""Summarize the per-loop JSONL. Durations are exclusive except for total_s."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


PHASES = {
    "goto_start": "goto", "measure_start": "measure", "bridge_start": "startup",
    "core_start": "core", "ppo_start": "ppo", "ppo_end": "startup",
    "first_output": "policy_to_key", "operator_cmd": "key_to_poll",
    "retreat_start": "retreat", "operator_received": "other",
    "measure_end": "other", "goto_end": "other", "core_end": "other",
    "retreat_end": "other", "attempt_start": "other",
}


def summarize(events):
    groups = defaultdict(list)
    for e in events:
        groups[e["sequence"], e["attempt"], e["target"]].append(e)
    for key, group in sorted(groups.items()):
        group.sort(key=lambda e: e["mono_ns"])
        times = dict.fromkeys(PHASES.values(), 0)
        after_core = "other"
        phase, result = "other", "incomplete"
        previous = group[0]["mono_ns"]
        for e in group:
            times[phase] += e["mono_ns"] - previous
            previous = e["mono_ns"]
            event = e["event"]
            if event == "abort":
                result = "abort"
            if event == "operator_received" and e["decision"] in ("pressed", "skipped"):
                result = e["decision"]
            # Shared ObsCore is now built inside the first Measure.
            if event == "core_start":
                after_core = phase
            phase = after_core if event == "core_end" else PHASES.get(event, phase)
        if group[-1]["event"] != "bridge_end" and result != "abort":
            result = "incomplete"
        total = previous - group[0]["mono_ns"]
        check = next((e for e in group if e["event"] == "retreat_check"), {})
        end = next((e for e in group if e["event"] == "bridge_end"), {})
        yield dict(bridge_exit=end.get("code"), retreat_ok=check.get("ok"),
                   retreat_mm=round(1000*check["final_m"], 2) if check else None,
                   sequence=key[0], attempt=key[1], target=key[2], result=result,
                   total_s=total/1e9, **{k+"_s": v/1e9 for k, v in times.items()})


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        rows = list(summarize(json.loads(line) for line in f))
    if not rows:
        raise SystemExit("Empty timeline")
    output = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    output.writeheader()
    output.writerows(rows)
