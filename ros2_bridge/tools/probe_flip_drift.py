"""Offline servo stress test on saved poses, without ROS transport or policy.
Run from the flip experiment tree with ros2_bridge on PYTHONPATH.
The command sequence is synthetic. Only the starting posture comes from plant.csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from mock_labpy import ObsCore, SCENES, SimPlant
from core.flip_start import select


def probe(plant, core, q, duration, ki):
    # Reset physics and both servo memories before each half of a pair.
    plant.mj.mj_resetData(plant.m, plant.d)
    plant.d.qpos[plant.f_q] = plant.f_q0
    plant.env._btn_latched = [False] * 5
    plant.pressed.clear()
    plant.force[:] = 0.
    plant.f_max = 0.
    plant.ki = ki
    plant.set_q(q)

    def move(speed, seconds):
        velocity = np.array([speed, 0., 0., 0., 0., 0.])
        for _ in range(round(seconds / plant.dt)):
            plant.step(velocity)
        return core.grip_pose(plant.q())[0].copy()

    contact = move(.04, duration)
    stop = move(-.1, 1.)
    end = move(0., .65)
    return dict(push_s=duration, ki=ki, withdrawal_mm=round(1000*(contact[0]-end[0]), 2),
                drift_mm=round(1000*np.linalg.norm(end-stop), 2),
                max_abs_qd=round(max(abs(plant.qd())), 5), peak_n=round(plant.f_max, 2))


def rows(folder):
    core = ObsCore(SCENES['p85gl'])
    for run in ['D_20_1', 'E2_40_1', 'E0_62_1']:
        height = int(run.split('_')[1])/100
        path = next((folder / run).glob('*/plant.csv'))
        samples = np.genfromtxt(path, delimiter=',', skip_header=1)
        plant = SimPlant(SCENES['p85gl'], height, np.radians(select(height).degrees))
        plant.m.dof_armature[plant.f_v] = 1000.
        plant.g_ctrl[:] = 0.
        for index in (np.flatnonzero(samples[:, 4] > 1.)[0]-1, np.argmax(samples[:, 4])):
            for duration in (1., 3.4):
                for ki in (4000., 0.):
                    result = probe(plant, core, samples[index, 11:17], duration, ki)
                    yield dict(run=run, sample_s=samples[index, 0], **result)
        plant.env.close()
    core.env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plants', type=Path)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    data = list(rows(args.plants))
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
