"""Generate English thesis figures from audit_flip_results.py CSV files."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(root, out):
    with (root/'summary.csv').open() as f:
        summary = {(r['mode'], r['view'], r['model']): r for r in csv.DictReader(f) if r['seed']=='14000'}
    with (root/'buttons.csv').open() as f:
        buttons = {(r['model'], int(r['button'])): r for r in csv.DictReader(f) if r['mode']=='fixed'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
    for ax, title, labels in zip(axes, ['A   Five-button completion', 'B   Fingertip or pad majority'],
                                [['20 cm', '40 cm', '62 cm'], [f'B{i}' for i in range(5)]]):
        ax.set_title(title, loc='left', pad=16, size=13, weight='bold')
        ax.set(ylim=(0,112), yticks=range(0,101,20), xticks=range(len(labels)), xticklabels=labels)
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y', color='#dde5eb')
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    for i, (s, label, c) in enumerate([('base','P85GL','#64748b'), ('C','Stage C','#06796a'), ('D','Stage D','#bf5516')]):
        a = [int(summary['normal','new'+h,s]['success']) for h in ('20','40','62')]
        b = [100*int(buttons[s,t]['distal_majority'])/int(buttons[s,t]['pressed']) for t in range(5)]
        for ax, vals in zip(axes, [a,b]):
            bars = ax.bar(np.arange(len(vals))+(i-1)*.26, vals, .235, color=c, label=label)
            ax.bar_label(bars, fmt='%.0f', padding=3, fontsize=8)
    axes[0].set_ylabel('Completed sequences (%)')
    axes[1].set_ylabel('Share of successful presses (%)')
    axes[0].set_xlabel('Base height, 100 trials per model and height')
    axes[1].set_xlabel('Fixed order at 20 cm, 50 sequences per model')
    axes[0].legend(loc='lower left', framealpha=1, ncol=3, fontsize=9)
    out.mkdir(exist_ok=True, parents=True)
    for ext in ('pdf','png'):
        fig.savefig(out/f'completion_contact.{ext}', dpi=180)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
