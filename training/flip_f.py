"""E2 to F. Fixed tool, soft precision curriculum and separate fixed-order evaluations."""
import json
from pathlib import Path

import numpy as np
import yaml

from training.flip_train import CONFIG, main
from training.flip_env import LoggedGym, Monitor, PROFILES
from stable_baselines3.common.callbacks import EvalCallback


def plan():
    return yaml.safe_load((CONFIG/'flip_f.yaml').read_text())


class FixedEval(LoggedGym):
    """Restart at the same 20 seeds per height for every regression check."""
    def __init__(self, kwargs, experiment, profile):
        self.profile = profile
        self.restart_eval()
        super().__init__(dict(kwargs, random_order=False, action_delay_steps=0),
                         dict(experiment, sample_starts=False, precision={}))

    def restart_eval(self):
        self.seed_number = 20000

    def reset(self, **kwargs):
        self._env.base_z_range = (self.profile.height, self.profile.height)
        self._env.init_qpos = np.radians(self.profile.degrees)
        self._env.start_name = self.profile.name
        kwargs['seed'] = self.seed_number
        self.seed_number += 1
        return super().reset(**kwargs)


class CurriculumGym(LoggedGym):
    def set_precision(self, radius, tip_weight):
        self._env.precision.update(radius_mm=radius, tip_weight=tip_weight)


def factory(kwargs, rank, experiment, log_dir):
    def create():
        if rank >= 99:
            return Monitor(FixedEval(kwargs, experiment, PROFILES[rank-99]))
        return Monitor(CurriculumGym(kwargs, experiment, str(Path(log_dir)/f'episodes_{rank}.jsonl')))
    return create


def stage_at(schedule, steps):
    return next(s for s in reversed(schedule) if steps >= s['start'])


class Control(EvalCallback):
    def __init__(self, *args, config, **kwargs):
        super().__init__(*args, **kwargs)
        self.origin = config['target_step'] - config['total_timesteps']
        self.schedule = config['experiment']['schedule']
        self.folder = Path(config['log_dir'])
        self.history = self.folder/'control.jsonl'
        self.current = None
        self.previous_low = False

    def _on_training_start(self):
        super()._on_training_start()
        if self.history.exists():
            past = [json.loads(s) for s in self.history.read_text().splitlines()]
            past = [r for r in past if r['step'] <= self.num_timesteps]
            if past:
                self.previous_low = past[-1]['success'] < 45
        self._apply_schedule()

    def _apply_schedule(self):
        phase = stage_at(self.schedule, self.num_timesteps-self.origin)
        if self.current != phase:
            self.training_env.env_method('set_precision', phase['radius_mm'], phase['tip_weight'])
            self.current = phase
            print('F curriculum', self.num_timesteps, phase, flush=True)

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)
        if locals_['done']:
            info = locals_['info']
            self.trips += int(info['force_trip'])
            self.presses.extend(a for a in info['attempts'] if a['pressed'] and a['fresh_latch'])

    def _on_step(self):
        self._apply_schedule()
        if not self.eval_freq or self.n_calls % self.eval_freq:
            return True
        self.eval_env.env_method('restart_eval')
        self.presses, self.trips = [], 0
        keep = super()._on_step()
        assert len(self._is_success_buffer) == self.n_eval_episodes
        a = self.presses
        good = [p for p in a if p['latch_radius_mm'] <= 10 and p['tip_pad_share'] > .5]
        row = dict(step=self.num_timesteps, success=int(sum(self._is_success_buffer)),
                   n=self.n_eval_episodes, trips=self.trips, fresh=len(a), precise=len(good),
                   b3=sum(p['target']==3 for p in a), b3_precise=sum(p['target']==3 for p in good),
                   radius=self.current['radius_mm'], tip_weight=self.current['tip_weight'])
        with self.history.open('a') as f:
            print(json.dumps(row), file=f)
        print('F control', row, flush=True)
        for key in ('trips','fresh','precise','b3','b3_precise','radius','tip_weight'):
            self.logger.record('flip_f/'+key, row[key])
        self.logger.record('flip_f/precision_rate', len(good)/max(1,len(a)))
        self.logger.dump(self.num_timesteps)
        low = row['n'] == 60 and row['success'] < 45
        if low and self.previous_low:
            self.model.save(self.folder/'stopped')
            (self.folder/'STOPPED').write_text('Two consecutive checks below 45/60. Review before resuming.\n')
            raise RuntimeError('F regression stop, model saved as stopped.zip')
        self.previous_low = low
        return keep


if __name__ == '__main__':
    main(plan())
