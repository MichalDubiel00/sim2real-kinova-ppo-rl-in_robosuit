"""Offline screening only. Reads a per-status telemetry CSV or the 0010 results ZIP."""
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


def alarm(samples, window=15, improvement=10, excursion=45, cycles=3):
    """First completed window without a new best approach and with repeated withdrawals."""
    best = float("inf")
    history = []
    for t, d in samples:
        if d <= best - improvement:
            best, history = d, []
        history.append((t, d))
        if t - history[0][0] < window:
            continue
        recent = [dist for stamp, dist in history if stamp >= t-window]
        low, high, count = recent[0], None, 0
        for dist in recent:
            if high is None:
                low = min(low, dist)
                if dist-low >= excursion:
                    high = dist
            else:
                high = max(high, dist)
                if high-dist >= excursion:
                    count += 1
                    low, high = dist, None
        if count >= cycles:
            return t
    return None


def replay(file):
    trials = defaultdict(list)
    for row in csv.DictReader(file):
        trials[row["trial"]].append((float(row["trial_s"]), float(row["dist_mm"])))
    output = csv.writer(sys.stdout, lineterminator="\n")
    variants = [(15, 3), (15, 5), (20, 3)]
    output.writerow(["trial", "samples", "last_status_s"] +
                    [f"alarm_{window}s_{cycles}cycles_s" for window, cycles in variants])
    for trial, samples in trials.items():
        output.writerow([trial, len(samples), samples[-1][0]] +
                        [alarm(samples, window=window, cycles=cycles) for window, cycles in variants])


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            with io.TextIOWrapper(archive.open("P85GL_0010.csv")) as f:
                replay(f)
    else:
        with path.open() as f:
            replay(f)
