"""Run one stage in its own process. Invoke via python -m training.flip_train."""
import argparse
import fcntl
import json
import sys
sys.modules["tensorflow"] = None
import zipfile
from functools import partial
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'training/configs'
BASE = ROOT/'models/arm_p85gl.zip'
E2 = ROOT/'models/arm_p85gl_flip_E2.zip'


def steps(path):
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read('data'))['num_timesteps'])


def settings(stage):
    cfg = yaml.safe_load((CONFIG/'arm_p85gl.yaml').read_text())
    plan = yaml.safe_load((CONFIG/'flip_abcd.yaml').read_text())
    stages = plan.pop('stages')
    for key in 'ABCD':
        plan.update(stages[key])
        if key == stage:
            break
    cfg['learning_rate'] = plan.pop('learning_rate')
    cfg['force_guard'].update(lo=28.5, hi=50., stop=80.)
    cfg.pop('force_stop_adaptive', None)
    cfg['total_timesteps'] = plan.pop('steps')
    cfg['experiment'] = dict(plan, sample_starts=True,
                             stagnation=stages['C']['stagnation'], penalize_stagnation=stage in 'CD')
    return cfg


def main(experiment=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=list('ABCD') if experiment is None else list(experiment['stages']))
    folder = 'flip_abcd' if experiment is None else experiment.get('root', 'flip_e')
    parser.add_argument('--root', type=Path, default=ROOT/'logs'/folder)
    parser.add_argument('--envs', type=int, default=8, choices=[1,2,4,8,16])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    stage = args.stage
    root = args.root.resolve()/('smoke' if args.smoke else 'train')
    out = root/stage
    out.mkdir(parents=True, exist_ok=True)
    lock = (root/'active.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'STOPPED').exists():
        raise SystemExit((out/'STOPPED').read_text())
    if experiment is None:
        parent = BASE if stage == 'A' else root/chr(ord(stage)-1)/'ppo_board_final.zip'
        cfg = settings(stage)
    else:
        import hashlib
        spec = experiment['stages'][stage]
        parents = {'C': ROOT/'models/arm_p85gl_flip_C.zip', 'E2': E2}
        parent = parents.get(spec['parent'], root/spec['parent']/'ppo_board_final.zip')
        cfg = settings('C')
        if 'closed_tool' in spec:
            cfg.update(n_eval_envs=3, n_eval_episodes=60, dense_align_coef=0.)
            cfg['experiment']['contact']['alignment'] = 0.
            cfg['experiment'].update(closed_tool=spec['closed_tool'], schedule=spec['schedule'])
        cfg.update(total_timesteps=spec['steps'], learning_rate=spec['learning_rate'])
        cfg['experiment']['precision'] = spec['precision']
        cfg['parent_sha256'] = hashlib.sha256(parent.read_bytes()).hexdigest()
        if spec['parent'] in parents and cfg['parent_sha256'] != experiment['parent_sha256']:
            raise RuntimeError(f"Unexpected {spec['parent']} checkpoint")
    if not parent.exists():
        raise SystemExit(f'Missing parent {parent}')
    cfg.update(log_dir=str(out), tensorboard_log=str(out/'tb'),
               n_envs=args.envs, n_steps=16384//args.envs)
    if args.smoke:
        cfg.update(n_steps=64, n_envs=1, n_eval_envs=1, horizon=32,
                   total_timesteps=64, n_epochs=1, checkpoint_freq=64, eval_freq=64, n_eval_episodes=1)
    target = steps(parent)+cfg['total_timesteps']
    cfg.update(parent=str(parent), target_step=target)
    run = out/f'flip_{stage}.yaml'
    if run.exists() and yaml.safe_load(run.read_text()) != cfg:
        raise SystemExit('Configuration changed. Use a new --root to avoid mixing experiments.')
    run.write_text(yaml.safe_dump(cfg))
    final = out/'ppo_board_final.zip'
    if final.exists():
        if steps(final) < target:
            raise SystemExit('Incomplete final model')
        print(stage, 'complete', steps(final))
        return
    checkpoint = parent
    for p in (out/'checkpoints').glob('ppo_board_*_steps.zip'):
        try:
            if steps(p) > steps(checkpoint) and steps(p) < target:
                checkpoint = p
        except (zipfile.BadZipFile, KeyError, ValueError):
            print('Skipping incomplete checkpoint', p)
    remaining = target-steps(checkpoint)
    print(stage, checkpoint, 'remaining steps', remaining, flush=True)
    from training import train_board as trainer
    from training.flip_env import factory
    options = {}
    if 'closed_tool' in cfg['experiment']:
        from training.flip_f import factory, Control
        options['eval_callback'] = partial(Control, config=cfg)
    trainer.make_env = partial(factory, experiment=cfg['experiment'], log_dir=str(out))
    sys.argv = ['train_board', '--config', str(run), '--resume', str(checkpoint),
                '--timesteps', str(remaining)]
    trainer.main(**options)
    assert steps(final) >= target


if __name__ == '__main__':
    main()
