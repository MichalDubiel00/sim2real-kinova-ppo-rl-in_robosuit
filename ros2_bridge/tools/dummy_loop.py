"""Full P85GL loop against MockLab. Only local FastDDS, unique remapped actuation topics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

os.environ.update(ROS_LOCALHOST_ONLY='1', RMW_IMPLEMENTATION='rmw_fastrtps_cpp')
import numpy as np
import rclpy
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String, Bool
from mock_labpy import MockLab, POSES_DEG, SCENES
from search_flip import ObsCore, K, cb, lab
from core.flip_start import select
from core.run_timing import Timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--route', choices=['single','classic'], default='single')
    parser.add_argument('--domain', type=int, default=186)
    parser.add_argument('--retry', action='store_true')
    parser.add_argument('--model', type=Path, help='PPO checkpoint for the isolated mock only')
    parser.add_argument('--height', type=float, choices=(.20,.40,.62), default=.20)
    a = parser.parse_args()
    if a.model is not None:
        a.model = a.model.resolve(strict=True)
        print('POLICY', a.model, hashlib.sha256(a.model.read_bytes()).hexdigest(), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    os.environ['ROS_DOMAIN_ID'] = str(a.domain)
    prefix = '/fixture_' + uuid.uuid4().hex[:12]
    remap = ['--ros-args']
    for name in ('twist_controller/commands','goto_position','goto_position/result',
                 'kinova_color','kinova_color_camera_info','joint_states','clock',
                 'kinova_tool_wrench','estop_pressed','rl_supervisor/cmd',
                 'rl_supervisor/status','arm_d_bridge/heartbeat'):
        remap += ['-r', f'/{name}:={prefix}/{name}']
    rclpy.init(args=remap)
    profile = select(a.height)
    single = a.route == 'single'
    POSES_DEG[profile.name] = list(profile.degrees)
    start = profile.name if single else 'rl_look'
    sim = MockLab(SimpleNamespace(scene='p85gl', plant='sim', start=start, base_height=a.height,
                                  dead=.06, tau=.065, v_cap=.2, w_cap=.349))
    core = ObsCore(SCENES['p85gl'])
    p = sim.p
    # SimPlant resets finger q and qd after each step. Lock these same six DOFs
    # inside the solver too, so internal knuckle contacts cannot kick the wrist.
    p.m.dof_armature[p.f_v] = 1000.
    p.g_ctrl[:] = 0.
    p.set_q(p.q())
    start_q = p.q()
    for _ in range(round(1./p.dt)):
        p.hold()
    drift = np.max(np.abs(np.degrees(p.q()-start_q)))
    print('one-second hold drift [deg]',drift,flush=True)
    if drift > .1:
        raise RuntimeError('mock drift at rest')
    p.t = 0.
    center = np.array([p.env.WALL_X,p.env._board_y,p.env._board_z]) - p.base
    print('board',center, 'start',start,flush=True)
    camera = sim.create_publisher(Image,'/kinova_color',1)
    camera_info = sim.create_publisher(CameraInfo,'/kinova_color_camera_info',1)
    info = CameraInfo(width=640,height=480,k=K.ravel().tolist(),d=[0.]*5)
    cmd = sim.create_publisher(String,'/rl_supervisor/cmd',5)
    move = sim.create_publisher(String,'/goto_position',1)
    results = []
    sim.create_subscription(Bool,'/goto_position/result',lambda m: results.append(m.data),1)
    trace = Timeline.start(a.out)
    decision = None
    target = None
    # Integrate at 500 Hz up to the physical latch, including the activation tick.
    # The 24 ms samples in plant.csv can miss a short cap contact.
    impulse = {}
    contact_force = p._contact_force
    def measure_load():
        contact_force()
        if target is None or target in p.pressed or sim.traj is not None:
            return
        axis = -np.asarray(p.env.BUTTON_FACES[target][1])
        cap = p.env._cap_geom_ids[target]
        for i in range(p.d.ncon):
            c = p.d.contact[i]
            g,h = c.geom
            if p.rob_geom[g] == p.rob_geom[h]:
                continue
            if not p.rob_geom[g]:
                g,h = h,g
            if h != cap:
                continue
            f = np.zeros(6)
            p.mj.mj_contactForce(p.m,p.d,i,f)
            force = c.frame.reshape(3,3).T @ f[:3] * (1 if g == c.geom1 else -1)
            name = p.m.geom(g).name
            part = ('tip' if 'fingertip' in name else 'pad' if 'fingerpad' in name
                    else 'side' if g in p.env._finger_geom_ids else 'other')
            impulse[part] = impulse.get(part,0.) + max(0.,float(force @ axis))*p.dt
    p._contact_force = measure_load
    publish_press = p.on_press
    def press(i):
        total = sum(impulse.values())
        intended = i == target and sim.traj is None
        trace.emit('physical_latch', button=int(i), intended=intended,
                   axis_deg=p.env._press_axis_err_deg(i), parts_ns=dict(impulse) if intended else {},
                   tip_pad_share=(impulse.get('tip',0.)+impulse.get('pad',0.))/total
                   if intended and total else None, force_n=float(np.linalg.norm(p.force)))
        print('CONTACT',i,'finger',p.env._finger_on_cap(i),'force',np.linalg.norm(p.force),
              'target',target,'during goto',sim.traj is not None,flush=True)
        publish_press(i)
    p.on_press = press
    def status(msg):
        nonlocal decision
        data = json.loads(msg.data)
        if data['state'] != 'running' or data['attempt_id'] != trace.attempt or decision:
            return
        if data['target'] != target:
            raise RuntimeError('wrong target')
        if target in p.pressed:
            decision = 'pressed'
        elif data['k_tgt'] >= 399:
            decision = 'skipped'
        if decision:
            trace.emit('operator_cmd',decision=decision)
            cmd.publish(String(data=decision))
    sim.create_subscription(String,'/rl_supervisor/status',status,10)
    samples = (a.out/'plant.csv').open('w',newline='')
    writer = csv.writer(samples, lineterminator='\n')
    writer.writerow(['sim_s','attempt','target','goto','force_n','support_n','finger_n','finger_cap',
                     'x','y','z',*[f'q{j}' for j in range(6)],*[f'qd{j}' for j in range(6)]])
    def sample():
        finger = support = 0.
        for i in range(p.d.ncon):
            c = p.d.contact[i]
            g,h = c.geom
            if p.rob_geom[g] == p.rob_geom[h]:
                continue
            if not p.rob_geom[g]:
                g,h = h,g
            if h not in p.env._btn_geom_ids and not p.env._board_geom[h]:
                continue
            f = np.zeros(6)
            p.mj.mj_contactForce(p.m,p.d,i,f)
            if g in p.env._finger_geom_ids:
                finger += f[0]
            else:
                support += f[0]
        xyz = core.grip_pose(p.q())[0]
        writer.writerow([round(p.t,4),trace.attempt,target,int(sim.traj is not None),
                         round(np.linalg.norm(p.force),3),round(support,3),round(finger,3),
                         int(p.env._finger_on_cap(target)),*np.round(np.r_[xyz,p.q(),p.qd()],6)])
    step = 0
    start_wall = time.monotonic()
    def tick():
        nonlocal step
        rclpy.spin_once(sim,timeout_sec=0.)
        sim.step()
        step += 1
        if step % 3 == 0:
            sim.publish()
        if step % 12 == 0:
            sim.publish_wrench()
            sample()
        if step % 30 == 0 and camera.get_subscription_count():
            # Match the perception FK. The mock actuator uses model joints (--mock).
            cam = cb.compose(core.flange_pose_R(p.q()+lab.JOINT_OFFSET),lab.flange_cam())
            points = lab.blob_points(core) - core.btn_normals*p.d.qpos[p.btn_adr,None]
            transform = cb.compose(cb.inv(*cam),(center,np.eye(3)))
            _,z = cb.project(K,np.zeros(5),transform,points)
            frame = (cb.render_synthetic(K,transform,points[z>.04],(640,480))
                     if np.any(z>.04) else np.full((480,640,3),110,np.uint8))
            image = Image(width=640,height=480,step=1920,encoding='bgr8',data=frame.tobytes())
            info.header.stamp.sec = int(p.t)
            info.header.stamp.nanosec = int(p.t%1*1e9)
            image.header = info.header
            camera_info.publish(info)
            camera.publish(image)
        lead = start_wall+p.t-time.monotonic()
        if lead > 0:
            time.sleep(lead)

    def goto(name):
        trace.emit('goto_start',pose=name)
        results.clear()
        move.publish(String(data=name))
        deadline = p.t+30
        while not results and p.t < deadline:
            tick()
        if not results or not results[0]:
            raise RuntimeError('goto failed '+name)
        trace.emit('goto_end',pose=name,ok=True)

    entry = (['ros2_bridge/tools/dummy_policy.py',str(a.model)] if a.model is not None
             else ['ros2_bridge/loop_worker.py'])
    worker = subprocess.Popen([sys.executable,'-u',*entry,*remap],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    lines = queue.Queue()
    def reader():
        for line in worker.stdout:
            lines.put(line.rstrip())
        lines.put(None)
    threading.Thread(target=reader,daemon=True).start()
    def request(phase,args):
        msg = dict(phase=phase,path=str(trace.path),target=target,attempt=trace.attempt,done=done,
                   args=['--scene','p85gl']+(['--flip-profile',start] if single else [])+args)
        trace.emit(phase+'_start')
        print(json.dumps(msg),file=worker.stdin,flush=True)
        board = None
        deadline = time.monotonic()+140
        while time.monotonic()<deadline:
            tick()
            while not lines.empty():
                line = lines.get_nowait()
                if line is None:
                    raise RuntimeError('worker exited')
                if 'robosuite WARNING' not in line:
                    print(line,flush=True)
                if line.startswith('--board ') and '#' not in line:
                    board = line.split()[1]
                if line.startswith('@loop-end '):
                    rc = int(line.split()[-1])
                    trace.emit(phase+'_end',code=rc)
                    if line != f'@loop-end {phase} {trace.attempt} 0':
                        raise RuntimeError('phase failed '+line)
                    return board
        raise RuntimeError('phase timeout')
    done = []
    try:
        for target in range(5):
            for retry in range(2 if a.retry else 1):
                impulse.clear()
                trace.next_attempt(target)
                if trace.attempt>1:
                    if not single:
                        goto('rl_look_flip')
                    goto(start)
                settle = p.t+1.
                while p.t<settle:
                    tick()
                board = request('measure',['--prior',','.join(map(str,center)),
                                          '--save',str(a.out/f'caps_{trace.attempt}.png')])
                if not board or target in p.pressed:
                    raise RuntimeError('missing board or premature press')
                if not single:
                    goto('rl_look_flip')
                decision = None
                request('bridge',['--backend','labpy','--mock','--operator-topic','--track',
                        '--track-topic','/kinova_color','--track-lag','0','--sequence',str(target),'--retreat','0.10',
                        '--board',board,'--steps','430','--force-limit','50','--log-csv',
                        str(a.out/f'a{trace.attempt}_b{target}.csv')]+
                        (['--done',','.join(map(str,done))] if done else []))
                print('RESULT',target,decision,sorted(p.pressed),'time',round(p.t,2),flush=True)
                if decision=='pressed':
                    done.append(target)
                    break
        if len(done)!=5:
            raise RuntimeError('incomplete sequence')
    finally:
        samples.close()
        worker.stdin.close()
        try:
            worker.wait(timeout=8)
        except subprocess.TimeoutExpired:
            worker.terminate()
            worker.wait()
        print('SUMMARY',done,'latched',sorted(p.pressed),'peak',p.f_max,
              'sim',p.t,'wall',time.monotonic()-start_wall,flush=True)
        sim.destroy_node()
        rclpy.shutdown()
        core.env.close()
        p.env.close()


if __name__ == '__main__':
    main()
