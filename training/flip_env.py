"""Isolated P85GL fine-tuning environment. No change to deployment observations."""
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from training import train_board as base
from stable_baselines3.common.monitor import Monitor
from ros2_bridge.core.flip_start import PROFILES


class FlipBoard(base.ButtonBoardEnv):
    def __init__(self, *, experiment, **kwargs):
        self.exp = experiment
        self.original = np.array(kwargs['init_qpos'])
        self.normal_bias = kwargs['percep_pos_bias']
        self.normal_shift = list(kwargs['loop_reset']['shift'])
        self.metrics = None
        super().__init__(**kwargs)

    def _load_model(self):
        if self.exp.get('sample_starts'):
            profile = PROFILES[np.random.randint(len(PROFILES))]
            j = self.exp['height_jitter_m']
            self.base_z_range = (profile.height-j, profile.height+j)
            keep = np.random.rand() < self.exp['original_probability']
            self.init_qpos = self.original.copy() if keep else np.radians(profile.degrees)
            self.start_name = 'original' if keep else profile.name
        d = self.exp.get('disturbances')
        self.stress = bool(d and np.random.rand() < d['probability'])
        self.percep_pos_bias = d['max_bias_m'] if self.stress else self.normal_bias
        shift = [0., d['max_return_shift_m']] if self.stress else self.normal_shift
        self.loop_reset = dict(self.loop_reset, shift=shift)
        super()._load_model()

    def _reset_internal(self):
        self.metrics = None
        super()._reset_internal()
        self.attempts = []
        self._begin()

    def _begin(self):
        self.metrics = dict(steps=0, finger_ns=0., cap_ns=0., support_ns=0.,
                            radial_m_ns=0., lateral_mm=0., excursions=0, idle_steps=0,
                            peak_n=0., support_steps=0)
        self.best = np.inf
        self.age = 0
        self.away = False
        self.previous = None
        self.side = self.support = 0.

    def _update_force(self):
        super()._update_force()
        if self.metrics is None or not self.sim.data.ncon:
            self.previous = None
            return
        m, d = self.sim.model._model, self.sim.data._data
        t = self._target_btn()
        axis = -np.asarray(self.BUTTON_FACES[t][1])
        cap = self._cap_geom_ids[t]
        f = np.empty(6)
        total = support = 0.
        moment = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            if self._rob_geom[a] == self._rob_geom[b]:
                continue
            robot, other = (a,b) if self._rob_geom[a] else (b,a)
            if other not in self._btn_geom_ids and not self._board_geom[other]:
                continue
            mujoco.mj_contactForce(m, d, i, f)
            force = c.frame.reshape(3,3).T @ f[:3] * (1 if robot == a else -1)
            finger = robot in self._finger_geom_ids
            if not finger:
                support += np.linalg.norm(force)
            if other != cap:
                continue
            axial = max(0., float(force @ axis))
            impulse = axial * self.model_timestep
            total += axial
            self.metrics['cap_ns'] += impulse
            if finger:
                self.metrics['finger_ns'] += impulse
            delta = c.pos - d.site_xpos[self._btn_top_ids[t]]
            moment += impulse * (delta - axis*(delta @ axis))
        # Sum contact moments before taking the norm: symmetric loading is centred.
        self.metrics['radial_m_ns'] += np.linalg.norm(moment)
        self.support = max(self.support, support)
        self.metrics['support_ns'] += support * self.model_timestep
        self.metrics['peak_n'] = max(self.metrics['peak_n'], total)
        if total >= 5.:
            arm = self.robots[0]
            rel = d.site_xpos[arm.eef_site_id[arm.arms[0]]] - d.site_xpos[self._btn_top_ids[t]]
            if self.previous is not None:
                delta = rel - self.previous
                self.side += np.linalg.norm(delta - axis*(delta @ axis))
            self.previous = rel
        else:
            self.previous = None

    def reward(self, action=None):
        t = self._target_btn()
        s = self.metrics
        s['steps'] += 1
        s['lateral_mm'] += self.side * 1000
        s['support_steps'] += int(self.support >= 5.)
        c = self.exp.get('contact')
        cost = 0.
        if c:
            cost += c['support_per_step'] * (self.support >= 5.) + c['lateral_per_cm'] * self.side * 100
        self.side = self.support = 0.
        arm = self.robots[0]
        d = self.sim.data
        dist = np.linalg.norm(d.site_xpos[arm.eef_site_id[arm.arms[0]]] - d.site_xpos[self._btn_top_ids[t]])
        g = self.exp['stagnation']
        if dist < self.best - g['progress_m']:
            self.best, self.age = dist, 0
        else:
            self.age += 1
        if dist <= self.best + g['progress_m']:
            self.away = False
        excursion = not self.away and dist > self.best + g['excursion_m']
        self.away |= bool(excursion)
        idle = self.age > g['grace_steps']
        s['excursions'] += int(excursion)
        s['idle_steps'] += int(idle)
        if self.exp.get('penalize_stagnation'):
            cost += g['idle_per_step'] * idle + g['excursion_cost'] * excursion
        value = super().reward(action)
        pressed = bool(self._pressed[t])
        if pressed or self._loop_k + 1 >= self.loop_reset['btn_steps'] or self._force_trip or self.timestep >= self.horizon:
            impulse = s['cap_ns']
            share = s['finger_ns']/impulse if impulse else 0.
            radial = 1000*s['radial_m_ns']/impulse if impulse else None
            angle = self._press_axis_err_deg(t)
            s.update(target=int(t), pressed=pressed, finger_share=share, radial_mm=radial, axis_deg=angle)
            self.attempts.append(s.copy())
            if pressed and c:
                cost += c['finger_share']*(1-share)
                cost += c['centre']*min(1., radial/22 if radial is not None else 1.)
                cost += c['alignment']*min(1., angle/45.)
            self._begin()
        return value - cost*self.reward_scale/self.REWARD_NORM

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        if done:
            info['attempts'] = self.attempts
        return reward, done, info


class LoggedGym(base.RobosuiteGymWrapper):
    def __init__(self, kwargs, experiment, path=None):
        self.path = path
        # The upstream wrapper constructs its environment directly. Scoped to one worker.
        with patch.object(base, 'ButtonBoardEnv', lambda **kw: FlipBoard(experiment=experiment, **kw)):
            super().__init__(kwargs)

    def step(self, action):
        result = super().step(action)
        info = result[-1]
        if self.path and 'attempts' in info:
            e = self._env
            row = dict(height=e._base_z, start=e.start_name, stress=e.stress,
                       success=info['is_success'], trip=info['force_trip'], attempts=e.attempts)
            with Path(self.path).open('a') as f:
                print(json.dumps(row, allow_nan=False), file=f)
        return result


def factory(kwargs, rank, experiment, log_dir):
    def create():
        return Monitor(LoggedGym(kwargs, experiment, str(Path(log_dir)/f'episodes_{rank}.jsonl')))
    return create
