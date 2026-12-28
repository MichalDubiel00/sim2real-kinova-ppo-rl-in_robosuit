"""Plot the paired pre-training screen from the compact CSV, or export it from --source."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2]/'docs/img/flip_ef'
DATA = OUT/'f_contact_pairs.csv'


def export(path):
    with path.open() as stream:
        rows = [dict(model=r['model'], seed=r['seed'], height_cm=round(100*r['height']),
                     damping=r['damping'], success=int(r['success']), trip=int(r['trip']),
                     peak_N=round(r['peak'], 5)) for r in map(json.loads, stream)]
    assert len(rows) == 96
    with DATA.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot():
    with DATA.open() as stream:
        rows = {(r['model'], int(r['height_cm']), int(r['seed']), float(r['damping'])): r
                for r in csv.DictReader(stream)}
    assert len(rows) == 96
    ink, old, new, stop = '#172F46', '#8C6272', '#007779', '#AE4914'
    plt.rcParams.update({'text.color':ink, 'axes.labelcolor':ink, 'xtick.color':ink, 'ytick.color':ink,
                         'font.size':10, 'pdf.fonttype':42})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.3), sharex=True)
    fig.subplots_adjust(left=.095, right=.965, bottom=.14, top=.825, hspace=.45)
    fig.text(.055,.94,'Closed gripper   /   Peak contact forces before fine-tuning', weight='bold', size=16)
    fig.text(.055,.89,'Finger contact damping ratio',size=11)
    fig.text(.34,.89,'●  0.25',color=old,weight='bold',size=11)
    fig.text(.45,.89,'●  1.00',color=new,weight='bold',size=11)
    fig.text(.59,.89,'Each line connects the same scene.',size=10)
    for ax, model in zip(axes, ('P85GL','E2')):
        ax.set_title(model, weight='bold', loc='left', color=ink, pad=9)
        stats = []
        for ratio, offset, color in ((.25,-.135,old), (1.,.135,new)):
            group = [rows[model,h,s,ratio] for h in (20,40,62) for s in range(19000,19008)]
            peaks = [float(r['peak_N']) for r in group]
            stats.append(f"{sum(int(r['success']) for r in group)}/24 complete, median {median(peaks):.1f} N")
            for x, y in enumerate(peaks):
                ax.scatter(x+offset,y,c=color,s=34,edgecolors='white',linewidths=.55,zorder=4)
                if ratio == 1:
                    ax.plot([x-.135,x+.135],[before[x],y],c='#80939D',lw=1.1,zorder=2)
            before = peaks
        for pos, summary, c in zip((.20,.61),stats,(old,new)):
            ax.text(pos,1.05,summary,transform=ax.transAxes,color=c,weight='bold')
        ax.set_ylabel('Episode peak [N]')
        ax.set_ylim(0,310 if model=='P85GL' else 120)
        ax.set_xlim(-.6,23.6)
        ax.set_yticks(range(0,301,50) if model=='P85GL' else range(0,121,20))
        ax.grid(axis='y',linewidth=.65,color='#DCE4E9')
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.axhline(80,c=stop,ls='--',lw=1)
        for x in (7.5,15.5):
            ax.axvline(x,color='#B8C6CE')
    axes[-1].set_xticks([3.5,11.5,19.5],['20 cm','40 cm','62 cm'])
    fig.text(.095,.037,'Base height    •    Eight seeds per height    •    Dashed line at 80 N    •    Simulated forces, different vertical scales',size=10)
    for ext in ('.png','.pdf'):
        fig.savefig(OUT/('f_contact'+ext),dpi=170)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    if args.source:
        export(args.source)
    plot()
