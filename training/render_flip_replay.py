"""Render three verified robosuite trajectories, aligning each attempt at its start.

MUJOCO_GL=osmesa python -m training.render_flip_replay REPLAY_DIR OUT.mp4 14000 14063
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import mujoco as mj
import numpy as np

W, H, FPS = 480, 320, 12.5
STRIDE = int(500 / FPS)
STAGES = ['base', 'C', 'D']
COLORS = [(246, 190, 94), (162, 228, 89), (96, 188, 255)]


def label(img, msg, x, y, color=(240, 240, 240), size=.56):
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def view(m, d, renderer, cam, trajectory, i, title, color):
    r = trajectory
    d.qpos[:] = r['q'][i]
    m.body_pos[r['bodies']] = r['body0'] + r['slip'][i]
    m.geom_pos[r['geoms']] = r['geom0'] + r['slip'][i]
    mj.mj_forward(m, d)
    tops, t = r['tops'][i], r['target'][i]
    frame = np.full((2*H+124, W, 3), (36, 24, 16), dtype=np.uint8)
    label(frame, title, 14, 26, color, .68)
    label(frame, f"B{t}     force {r['force'][i]:4.1f} N", 242, 25)
    for k, (az, el, dist, center) in enumerate([
            (32, -18, 1.32, tops.mean(0) - [.24, 0, .03]),
            (-78 if t in (1, 3) else 78, -13 if t <= 2 else 7, .48, tops[t] - [.065, 0, 0])]):
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = center
        renderer.update_scene(d, cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        y = 40+k*H
        frame[y:y+H] = renderer.render()[:, :, ::-1]
    return frame


def sequence(root, seed, stream, start, buttons):
    tag = f'rl_start_flip_20_{seed}'
    m = mj.MjModel.from_binary_path(str(root/f'{tag}.mjb'))
    m.vis.quality.offsamples = 0
    m.vis.headlight.ambient[:] = .54
    for geom in range(m.ngeom):
        if '_cap' in m.geom(geom).name:
            m.geom_rgba[geom, :3] = [.97, .29, .12]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    data = [dict(np.load(root/f'{s}_{tag}.npz')) for s in STAGES]
    rows = [json.loads((root/f'{s}_{tag}.json').read_text())['row'] for s in STAGES]
    order = [a['target'] for a in rows[0]['attempts']]
    if any([a['target'] for a in r['attempts']] != order or r['layout'] != rows[0]['layout'] for r in rows):
        raise ValueError('Different attempts or layouts. Select a matched replay.')
    with mj.Renderer(m, H, W) as renderer:
        for j, t in enumerate(order):
            if buttons and t not in buttons:
                continue
            idx = [np.flatnonzero(r['attempt'] == j) for r in data]
            ticks = [r['ticks'][ix] - sum(a['steps'] for a in row['attempts'][:j])*62
                     for ix, r, row in zip(idx, data, rows)]
            last = [None]*3
            length = max(times[-1] for times in ticks)
            print(seed, t, round(start/FPS, 2), [round(times[-1]/500, 3) for times in ticks], flush=True)
            for tick in range(STRIDE, length + 801, STRIDE):
                panels = []
                for n, (r, times, indices, row) in enumerate(zip(data, ticks, idx, rows)):
                    done = tick >= times[-1]
                    a = row['attempts'][j]
                    if last[n] is None or not done:
                        i = indices[np.argmin(abs(times - tick))]
                        last[n] = view(m, d, renderer, cam, r, i, ['P85GL', 'Stage C', 'Stage D'][n], COLORS[n])
                    if done and tick < times[-1] + STRIDE:
                        last[n] = view(m, d, renderer, cam, r, indices[-1], ['P85GL', 'Stage C', 'Stage D'][n], COLORS[n])
                    panel = last[n].copy()
                    elapsed = min(tick, times[-1])/500
                    status = ('PRESSED' if a['pressed'] else 'STOP') if done else 'moving'
                    label(panel, f'{elapsed:4.2f} s   {status}', 14, 704, COLORS[n])
                    if done:
                        label(panel, f"Finger impulse {a['finger_share']:.0%}    Support steps {a['support_steps']}", 14, 730)
                        label(panel, f"Offset {a['radial_mm']:.1f} mm    Axis {a['axis_deg']:.0f} deg    Slide {a['lateral_mm']:.1f} mm", 14, 752, size=.49)
                    panels.append(panel)
                canvas = np.concatenate(panels, 1)
                footer = np.full((46, W*3, 3), (49, 37, 28), dtype=np.uint8)
                label(footer, f'robosuite   /   20 cm   /   rl_start_flip_20   /   seed {seed}   /   B{t}     |     1x speed    -    aligned starts, returns omitted, final frames held', 18, 29)
                stream.write(np.vstack([canvas, footer]).tobytes())
                start += 1
    return start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('seeds', type=int, nargs='+')
    parser.add_argument('--buttons', type=int, nargs='+')
    args = parser.parse_args()
    cmd = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W*3}x{2*H+170}',
           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-threads', '3', '-preset', 'veryfast',
           '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(args.out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        with p.stdin:
            start = 0
            for seed in args.seeds:
                start = sequence(args.root, seed, p.stdin, start, args.buttons)
        if p.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    main()
