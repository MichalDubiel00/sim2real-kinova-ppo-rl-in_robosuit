"""Rebuild the FLIP figures from the published CSVs. Use --events for original logs."""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/img/flip_ef"
LOG = ROOT / "logs/experiments"
PILOT = LOG / "flip_p85gl_20261228"
STAGES = ("A", "B", "C", "D", "E0", "E1", "E2", "F10")
BATCH = 16384
TAGS = ("rollout/success_rate", "rollout/ep_rew_mean", "loop/btn_steps_median",
        "loop/btn_steps_p90", "eval/success_rate", "eval/mean_reward")
INK, TEAL, ORANGE, GRID = "#172F46", "#007779", "#B74917", "#DFE7EC"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": GRID})


def export():
    sys.modules.setdefault("tensorflow", None)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    roots = (LOG / "flip_abcd_20261226/pc/train", LOG / "flip_e_20261228/tensorboard",
             PILOT / "laptop/pilot/train")
    rows = []
    for stage in STAGES:
        base = roots[0 if len(stage) == 1 else 1 if stage.startswith("E") else 2]
        paths = list((base / stage / "tb").glob("flip_*_0/events.out.tfevents.*"))
        # A was restarted after a single batch. Keep only the completed run.
        if stage == "A":
            paths = [p for p in paths if "1797977194." in p.name]
        if len(paths) != 1:
            raise ValueError(f"{stage}: expected one completed event file in {base}")
        events = EventAccumulator(str(paths[0]), size_guidance={"scalars": 0}).Reload()
        by_step = {}
        for tag in TAGS:
            if stage == "F10" and tag.startswith("eval/"):
                continue
            for event in events.Scalars(tag):
                by_step.setdefault(event.step, {})[tag] = event.value
        for step, values in sorted(by_step.items()):
            rows.append(dict(stage=stage, step=step, **values))
    with (OUT / "tensorboard.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("stage", "step", *TAGS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(PILOT / "contacts.csv", OUT / "contacts.csv")


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def axis(ax, limits, ticks):
    ax.set_ylim(limits)
    ax.set_yticks(ticks)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def smooth(ax, x, y, color, window=20):
    ax.plot(x, y, linewidth=.7, color=color, alpha=.22)
    avg = np.convolve(y, np.ones(window) / window, "valid")
    ax.plot(x[window-1:], avg, color=color, linewidth=1.9)


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def history(data):
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 6), sharex=True)
    fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.14, hspace=.23)
    fig.text(.04, .935, "Od P85GL do D", fontsize=18, weight="bold")
    fig.text(.04, .88, "TensorBoard   /   cienka linia — zapis PPO     •     gruba linia — średnia z 20 kolejnych zapisów")
    descriptions = ["Start", "Kontakt", "Stagnacja", "Zaburzenia"]
    start = data["A"][0, 0] - BATCH
    axis(axes[0], (65, 101), [70, 80, 90, 100])
    axis(axes[1], (20, 170), [40, 80, 120, 160])
    for i, stage in enumerate("ABCD"):
        step, rate, _, median, p90 = data[stage].T
        x = (step - start) / 1e6
        left = x[0] - BATCH / 1e6
        for ax in axes:
            if i % 2:
                ax.axvspan(left, x[-1], color="#F1F6F8", zorder=-1)
            if i:
                ax.axvline(left, color="#A1B3BF", linestyle="--", linewidth=1)
        axes[0].text((left+x[-1])/2, 104, f"{stage}  {descriptions[i]}", ha="center",
                     fontsize=10, weight="bold")
        smooth(axes[0], x, 100*rate, TEAL)
        smooth(axes[1], x, median, TEAL)
        smooth(axes[1], x, p90, ORANGE)
    axes[0].set_ylabel("Epizody 5/5 [%]")
    axes[1].set_ylabel("Kroki na przycisk")
    axes[1].legend([Line2D([], [], color=c, lw=2) for c in (TEAL, ORANGE)],
                   ["Mediana", "90. percentyl"], frameon=False, loc="upper right", ncol=2)
    axes[1].set_xlim(0, x[-1])
    axes[1].set_xlabel("Dodatkowe kroki PPO od P85GL [mln]", labelpad=8)
    save(fig, "tb_abcd")


def precision(data, checks):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex="col", sharey="row",
                             gridspec_kw={"width_ratios": [4, 4, 6]})
    fig.subplots_adjust(left=.085, right=.975, top=.765, bottom=.14, hspace=.21, wspace=.1)
    fig.text(.04, .93, "Etap E   /   skuteczność i nagroda", fontsize=18, weight="bold")
    handles = [Line2D([], [], color=TEAL, alpha=.4), Line2D([], [], color=TEAL, lw=2),
               Line2D([], [], color=ORANGE, marker="o", linestyle="none")]
    fig.legend(handles, ["Zapis PPO", "Średnia z 20 zapisów", "Ocena okresowa (20 epizodów)"],
               frameon=False, loc="upper left", bbox_to_anchor=(.03, .905), ncol=3)
    titles = ["E0   /   kontrola od C", "E1   /   kontakt od C", "E2   /   kąt i środek od E1"]
    for i, stage in enumerate(("E0", "E1", "E2")):
        step, rate, reward, *_ = data[stage].T
        eval_step, eval_rate, eval_reward = checks[stage].T
        start = step[0] - BATCH
        axes[0, i].set_title(titles[i], fontsize=11, weight="bold", pad=10)
        for j, (train, test) in enumerate(((rate*100, eval_rate*100), (reward, eval_reward))):
            ax = axes[j, i]
            axis(ax, (72, 102) if not j else (.30, .93), [75, 85, 95, 100] if not j else [.3, .5, .7, .9])
            smooth(ax, (step-start)/1e6, train, TEAL)
            ax.scatter((eval_step-start)/1e6, test, s=22, color=ORANGE, edgecolor="white", lw=.6, zorder=4)
            ax.set_xlim(-.04, (step[-1]-start)/1e6+.07)
            ax.set_xticks(range(7 if i == 2 else 5))
    axes[0, 0].set_ylabel("Epizody 5/5 [%]")
    axes[1, 0].set_ylabel("Nagroda za epizod")
    fig.text(.52, .035, "Kroki PPO od początku danego etapu [mln]", ha="center")
    save(fig, "tb_e")


def contacts():
    records = {(r["model"], r["button"]): r for r in read("contacts.csv") if r["mode"] == "fixed"}
    labels = STAGES[2:7]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    fig.subplots_adjust(left=.065, right=.98, top=.70, bottom=.08, wspace=.18)
    fig.text(.035, .91, "Gdzie i czym naciska chwytak?", fontsize=18, weight="bold")
    fig.text(.035, .83, "Stała kolejność B0–B4   /   odsetek świeżo zaliczonych wciśnięć danego przycisku")
    for ax, key, title, vmax in zip(axes, ["tip_pad", "tip_pad_10mm"],
                                    ["Przewaga końcówki i opuszki  ·  0–100%", "Przewaga i odchyłka ≤ 10 mm  ·  0–15%"], [100, 15]):
        pct = np.array([[100*int(records[m, str(b)][key])/int(records[m, str(b)]["fresh"])
                         for b in range(5)] for m in labels])
        ax.imshow(pct, cmap="Blues" if key == "tip_pad" else "BuGn", vmin=0, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=12, weight="bold", pad=10)
        ax.set_xticks(range(5), [f"B{b}" for b in range(5)])
        ax.set_yticks(range(5), labels)
        ax.tick_params(length=0, pad=6)
        for (r, c), v in np.ndenumerate(pct):
            ax.text(c, r, f"{v:.1f}%".replace(".", ","), ha="center", va="center",
                    color="white" if v > .63*vmax else INK, weight="bold" if c == 3 else "normal")
    save(fig, "contact_fixed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--events", action="store_true", help="Refresh CSVs from the original experiment logs")
    OUT.mkdir(parents=True, exist_ok=True)
    if cli.parse_args().events:
        export()
    records = read("tensorboard.csv")
    train, checks = {}, {}
    for stage in STAGES:
        for table, tags in ((train, TAGS[:4]), (checks, TAGS[4:])):
            table[stage] = np.array([[int(r["step"]), *(float(r[k]) for k in tags)] for r in records
                                     if r["stage"] == stage and r[tags[0]]])
        assert np.all(np.diff(train[stage][:, 0]) == BATCH)
        print(stage, len(train[stage]), "rollouts,", len(checks[stage]), "evaluations")
    history(train)
    precision(train, checks)
    contacts()
