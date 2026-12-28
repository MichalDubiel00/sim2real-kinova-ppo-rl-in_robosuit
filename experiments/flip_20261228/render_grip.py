"""Render E2's first physical latch on B3, fixed-order seed 17000 at 20 cm."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from training import render_flip_replay as replay


def render(root, out):
    r = dict(np.load(root/'latch.npz'))
    m = mj.MjModel.from_binary_path(str(root/'latch.mjb'))
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    replay.H, replay.W = 820, 1120
    m.vis.global_.offwidth, m.vis.global_.offheight = replay.W, replay.H
    m.vis.global_.fovy = 25.
    m.vis.headlight.ambient[:] = .54
    for g in range(m.ngeom):
        if '_cap' in m.geom(g).name:
            m.geom_rgba[g,:3] = [.97,.29,.12]
    # The binary model already includes the board shift at this substep.
    track = {k:r[k][None] for k in ('q','target','tops','force')}
    track.update(bodies=[],geoms=[],body0=np.empty((0,3)),geom0=np.empty((0,3)),slip=np.zeros((1,3)))
    with mj.Renderer(m, replay.H, replay.W) as renderer:
        frame = replay.view(m,d,renderer,cam,track,0,"E2",(255,255,255))
        start = 40+replay.H
        close = frame[start:start+replay.H,:,::-1]
    site = int(r['site'])
    tip = 1000*(d.geom_xpos[r['tips']]-d.site_xpos[site]) @ d.site_xmat[site].reshape(3,3)
    np.testing.assert_allclose(tip,r['tip_xyz'],atol=1e-6)
    np.testing.assert_allclose(d.site_xpos[site],r['grip'],atol=1e-9)
    contacts = [c for c in d.contact if m.geom('btn3_cap_collision').id in c.geom]
    assert int(r['target']) == 3 and contacts
    for c in contacts:
        print([m.geom(g).name for g in c.geom],c.pos)
    ink='#172F46'
    fig = plt.figure(figsize=(11.6,6),facecolor='white')
    fig.text(.04,.93,'E2   /   B3 w chwili zatrzaśnięcia',fontsize=18,color=ink,weight='bold')
    fig.text(.04,.87,'MuJoCo     •     20 cm     •     ziarno 17000     •     swobodny mechanizm palców',fontsize=12,color=ink)
    ax=fig.add_axes([.03,.095,.535,.735])
    ax.imshow(close)
    ax.axis('off')
    ax=fig.add_axes([.64,.225,.32,.535])
    ax.set_title('Środki końcówek w układzie chwytu',fontsize=12,weight='bold',pad=14,color=ink)
    ax.set_xlim(-19,19)
    ax.set_ylim(-23,6)
    ax.set_aspect('equal')
    ax.set_xlabel('x  [mm]')
    ax.set_ylabel('z  [mm]')
    ax.grid(color='#e1e8ed')
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.scatter(0,0,c=ink,marker='+',s=160,linewidth=2)
    ax.text(0,2,'Punkt chwytu',ha='center',color=ink)
    for (x,_,z),side,color in zip(tip, ('Lewa','Prawa'),('#007779','#A94217')):
        ax.scatter(x,z,s=100,color=color)
        ax.text(x,z+1.6,side,color=color,ha='center',weight='bold')
        ax.text(x,z-2.7,f'{x:+.1f}  /  {z:+.1f}'.replace('.',','),color=color,ha='center')
    fig.text(.58,.095,f"Błąd celowania   {r['aim']:.1f} mm".replace('.',','),fontsize=12,color=ink)
    fig.text(.58,.045,f"Promień nacisku   {r['radius']:.1f} mm".replace('.',','),fontsize=12,color=ink)
    for ext in ('.png','.pdf'):
        fig.savefig(out.with_suffix(ext),dpi=160)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    render(args.logs,args.output)
