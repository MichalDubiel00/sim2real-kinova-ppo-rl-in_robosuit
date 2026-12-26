"""eval_flip_starts with only one stage-D disturbance. argv: shift|bias, then the usual arguments."""
import sys
from pathlib import Path
root = Path.home()/'flip_abcd.wE4Xer'
sys.path.insert(0, str(root))
import training.flip_train as ft
import training.eval_flip_starts as ev
kind, original = sys.argv.pop(1), ft.settings
def settings(stage):
    cfg = original(stage)
    if stage == 'D':
        d = cfg['experiment']['disturbances']
        if kind == 'shift': d['max_bias_m'] = 0.025          # nominal P85GL value
        else: d['max_return_shift_m'] = 0.015                # nominal P85GL value
    return cfg
ft.settings = settings
ev.main()
