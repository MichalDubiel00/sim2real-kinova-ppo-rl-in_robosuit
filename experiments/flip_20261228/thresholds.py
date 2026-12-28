"""Count each fresh credited latch once. The historical JSONLs contain no grip-axis error."""
import csv
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2] / "logs/experiments"
out = root / "flip_grip_20261228"
out.mkdir(exist_ok=True)
data = []
for path in sorted((root / "flip_e_20261228/results").glob("*_*.jsonl")):
    model, order = path.stem.split("_")
    with path.open() as stream:
        for record in map(json.loads, stream):
            for i, a in enumerate(record["attempts"]):
                if a["fresh_latch"] and a["pressed"]:
                    data.append((model, order, a["target"], i, a["latch_radius_mm"],
                                 a["tip_pad_share"] > .5, a["latch_axis_deg"]))
assert len(data)==10565
m, order, target, attempt, r, tip, angle = map(np.array,zip(*data))
def count(mask, label):
    values = dict(group=label, n=int(mask.sum()), tip=int(tip[mask].sum()),
                  median_mm=round(np.median(r[mask]),3))
    for radius in (20,15,10):
        within = mask & (r <= radius)
        values[f"radius_{radius}"] = int(within.sum())
        values[f"both_{radius}"] = int((within & tip).sum())
    return values

rows=[count(r>=0,"all")]
for model in ["all","C","D","E0","E1","E2"]:
    for mode in ["all","fixed","random"]:
        group=((m==model)|(model=="all")) & ((order==mode)|(mode=="all"))
        for b in ["all",0,1,2,3,4]:
            if (model,mode,b)==("all","all","all"):
                continue
            rows.append(count(group & ((target==b) if b!="all" else True), f"{model}_{mode}_{b}"))
for a,b in [(0,15),(15,30),(30,45),(45,60),(60,90)]:
    rows.append(count((angle>=a) & ((angle<b) if b!=90 else (angle<=b)), f"degrees_{a}_{b}"))
with (out/"thresholds.csv").open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("Pearson",np.corrcoef(r,angle)[0,1])
print("p40 radius",np.percentile(r,40),"both p40",np.quantile(r[tip],.4/tip.mean()))
