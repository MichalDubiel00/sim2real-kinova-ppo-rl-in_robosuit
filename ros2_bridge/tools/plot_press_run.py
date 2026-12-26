"""Export a single tracked five-target hardware sequence. See docs/thesis_notes_en.md."""
import argparse
import csv
import json
import re
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from geometry_msgs.msg import WrenchStamped
from rclpy.serialization import deserialize_message
from std_msgs.msg import String


def read_bag(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True)
    t0 = db.execute("SELECT min(timestamp) FROM messages").fetchone()[0]
    topics = dict(db.execute("SELECT id,name FROM topics"))
    wanted = [i for i, name in topics.items() if name in
              ("/rl_supervisor/status", "/rl_supervisor/cmd", "/kinova_tool_wrench")]
    if len(wanted) != 3:
        raise ValueError("Missing status, operator or wrench topic")
    events, force = [], []
    for i, stamp, data in db.execute(
            "SELECT topic_id,timestamp,data FROM messages WHERE topic_id IN (?,?,?)", wanted):
        t = (stamp - t0) * 1e-9
        if topics[i] == "/kinova_tool_wrench":
            f = deserialize_message(data, WrenchStamped).wrench.force
            force.append((t, np.linalg.norm([f.x, f.y, f.z])))
        else:
            events.append((t, topics[i], deserialize_message(data, String).data))
    db.close()
    runs, rows = [], []
    for t, topic, text in sorted(events):
        if topic.endswith("/cmd"):
            if not rows or text not in ("pressed", "skipped"):
                raise ValueError(f"Review operator event {text} at {t}")
            runs.append((target, text, t, np.array(rows)))
            rows = []
            continue
        a = json.loads(text)
        if a["state"] != "running":
            continue
        if a["step"] == 0:
            if rows:
                raise ValueError("Attempt without operator decision")
            target = a["target"]
        elif not rows:  # last status after the operator key
            continue
        if a["target"] != target:
            raise ValueError("Expected one target per attempt")
        trk = re.search(r"trk (\[.*?\])mm", a["flags"])
        if not trk:
            raise ValueError("Expected tracking flags")
        rows.append([t, 1000*a["dist"], *json.loads(trk[1])])
    if rows or not runs or not force:
        raise ValueError("Incomplete recording")
    return runs, np.array(sorted(force))


def export(runs, force, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    overview, (progress, times) = plt.subplots(2, 1, figsize=(8, 5), constrained_layout=True)
    traces, axes = plt.subplots(len(runs), 3, figsize=(10, 1.55*len(runs)),
                              squeeze=False, constrained_layout=True)
    seen, confirmed = {}, set()
    end, labels, counts, stops, gaps, durations = 0, [], [0], [0], [], []
    with (out / "attempts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("attempt,decision,start_s,stop_s,preceding_gap_s,attempt_s,status_count,min_distance_mm,peak_raw_N,peak_initial_z_mm".split(","))
        for i, (target, decision, stop, x) in enumerate(runs):
            seen[target] = seen.get(target, 0) + 1
            label = f"B{target}.{seen[target]}"
            labels.append(label)
            if decision == "pressed":
                confirmed.add(target)
            counts.append(len(confirmed))
            stops.append(stop)
            start = x[0, 0]
            t = x[:, 0] - start
            gaps.append(start-end)
            durations.append(stop-start)
            end = stop
            f = force[(force[:, 0] >= start) & (force[:, 0] <= stop)]
            writer.writerow([label, decision, *np.round([start, stop, gaps[-1], durations[-1]], 3),
                             len(t), round(x[:, 1].min(), 1), round(f[:, 1].max(), 1),
                             x[t < 2, 4].max()])
            left, middle, right = axes[i]
            left.plot(t, x[:, 1], color="#175a91")
            left.set_ylabel(label, weight="bold")
            middle.plot(f[:, 0]-start, f[:, 1], lw=1, color="#bd4834")
            for j, color in enumerate(["#7346a1", "#087e73", "#cf7000"]):
                right.plot(t, x[:, j+2], label="XYZ"[j], color=color)
            for ax in axes[i]:
                ax.set_xlim(0, stop-start)
                ax.grid(alpha=.2)
    progress.step(stops, counts, where="post", color="#175a91", lw=2)
    for label, stop, n, run in zip(labels, stops[1:], counts[1:], runs):
        ok = run[1] == "pressed"
        progress.scatter(stop, n, marker="o" if ok else "x", color="#087e73" if ok else "#bd4834")
        progress.annotate(label if ok else label+" skipped", (stop, n),
                          xytext=(0, 7), textcoords="offset points", ha="center")
    progress.set(xlabel="Time since recording began [s]", ylabel="Distinct targets confirmed",
                 ylim=(-.2, 5.9), yticks=range(6))
    times.barh(labels, gaps, color="#c6d3e1", label="Before attempt")
    times.barh(labels, durations, left=gaps, color="#175a91", label="Attempt")
    times.invert_yaxis()
    times.set_xlabel("Duration [s]")
    times.legend(loc="upper right", frameon=False)
    for i, (gap, duration) in enumerate(zip(gaps, durations)):
        times.text(gap/2, i, f"{gap:.1f}", va="center", ha="center")
        times.text(gap+duration+1, i, f"{duration:.1f}", va="center")
    times.set_xlim(0, max(np.add(gaps, durations))*1.13)
    for col, title in enumerate(["Estimated distance [mm]", "Raw force magnitude [N]", "Tracker correction [mm]"]):
        axes[0, col].set_title(title)
        axes[-1, col].set_xlabel("Time since attempt start [s]")
        limits = [a.get_ylim() for a in axes[:, col]]
        for a in axes[:, col]:
            a.set_ylim(min(lo for lo, hi in limits), max(hi for lo, hi in limits))
    axes[0, 2].legend(ncol=3, loc="lower right", fontsize=7, frameon=False)
    for fig, name in [(overview, "completion"), (traces, "telemetry")]:
        for suffix in ("pdf", "png"):
            fig.savefig(out / f"{name}.{suffix}", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db3", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(*read_bag(args.db3), args.output)
