"""After E training, compare all five checkpoints using only the isolated mock."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from summarize_loop import summarize


def run(root, stage, height, repeat):
    out = root/'mock'/f'{stage}_{height}_{repeat}'
    out.mkdir(exist_ok=True)
    checkpoint = (Path(f'models/arm_p85gl_flip_{stage}.zip') if stage in ('C','D')
                  else root/'train'/stage/'ppo_board_final.zip')
    result = out/'result.json'
    if result.exists():
        return json.loads(result.read_text())
    folder = out/str(time.time_ns())
    command = ['timeout','-k','15','760',sys.executable,'-u','ros2_bridge/tools/dummy_loop.py',
               str(folder),'--domain','187','--retry','--route','single','--height',str(height/100),
               '--model',str(checkpoint)]
    with folder.with_suffix('.log').open('w') as f:
        rc = subprocess.run(command,stdout=f,stderr=subprocess.STDOUT).returncode
    events = []
    for path in folder.glob('loop_*.jsonl'):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                if rc == 0:
                    raise
    attempts = list(summarize(events))
    latches = [e for e in events if e['event']=='physical_latch']
    valid = [a for a in attempts if a['result']=='pressed' and a['retreat_ok'] and a['bridge_exit']==0]
    complete = (rc==0 and [a['target'] for a in valid]==list(range(5))
                and [e['button'] for e in latches if e['intended']]==list(range(5)))
    row = dict(model=stage,height_cm=height,repeat=repeat,rc=rc,attempts=len(attempts),
               latched=len(latches),confirmed_retreats=len(valid),complete=complete,
               tip_majority=sum(e['intended'] and (e['tip_pad_share'] or 0.)>.5 for e in latches),
               near_normal_15=sum(e['intended'] and e['axis_deg']<=15. for e in latches),
               elapsed_s=round((events[-1]['mono_ns']-events[0]['mono_ns'])/1e9,3) if events else None,
               log=str(folder.with_suffix('.log').relative_to(root)))
    tmp = result.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(result)
    return row


if __name__ == '__main__':
    if os.getenv('ROS_LOCALHOST_ONLY')!='1' or os.getenv('ROS_DOMAIN_ID')!='187':
        raise RuntimeError('Isolated local fixture required')
    root = Path(sys.argv[1])
    stages = ['C','D','E0','E1','E2']
    with (root/'mock'/'summary.csv').open('w') as f:
        writer = None
        for rep in (1,2):
            for height in (20,40,62):
                for stage in (stages if rep==1 else stages[::-1]):
                    row = run(root,stage,height,rep)
                    print(row,flush=True)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row,lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    if not row['attempts']:
                        raise RuntimeError('Fixture failed before the first attempt, see ' + row['log'])
