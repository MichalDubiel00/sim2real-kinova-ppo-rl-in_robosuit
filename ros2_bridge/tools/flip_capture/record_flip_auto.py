#!/usr/bin/python3
"""Automatic saved-pose ROS 2 Humble recorder for three wrist comparisons and a final reference."""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
import rosbag2_py as bag
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import String, Bool
from rosidl_runtime_py.utilities import get_message

A, B = 'rl_look', 'rl_look_flip'
SEQ = [A, B]*3 + [A]
POSE = {A: [0,328.1,216.7,0,11.5,90], B: [0,328.1,216.7,180,348.5,270]}
JS, INFO, JPEG, RAW = '/joint_states', '/kinova_color_camera_info', '/kinova_color/compressed', '/kinova_color'
MARK = '/flip_test/hold'


def delta(q, target):
    return (np.degrees(q) - target + 180) % 360 - 180


def joints(m):
    idx = {name.split('/')[-1]: i for i, name in enumerate(m.name)}
    result = []
    for j in range(1,7):
        name = f'joint_{j}'
        options = [i for key,i in idx.items() if key == name or key.endswith('_'+name)]
        if len(options) != 1 or options[0] >= len(m.position):
            return None
        result.append(m.position[options[0]])
    q = np.array(result)
    return q if np.isfinite(q).all() else None


class Abort(Exception):
    pass


class Hold:
    def __init__(self):
        self.reset()

    def reset(self):
        self.start = self.last = self.ref = None
        self.frames = 0

    def update(self, now, q, target):
        if q is None or np.max(abs(delta(q, POSE[target]))) > 1:
            self.reset()
            return False
        if self.start is None or now-self.last > .6 or np.max(abs(delta(q, self.ref))) > .20:
            self.reset()
            self.start, self.ref = now, np.degrees(q)
        self.last = now
        self.frames += 1
        return now-self.start >= 10 and self.frames >= 12


def record(node, args, folder, writer):
    state = {}
    created = set()
    hold = Hold()
    index = 0

    def save(topic, typ, msg, ns):
        if topic not in created:
            writer[0].create_topic(bag.TopicMetadata(name=topic, type=typ, serialization_format='cdr'))
            created.add(topic)
        writer[0].write(topic, serialize_message(msg), ns)

    def receive(topic, typ, msg):
        ns = time.time_ns()
        now = time.monotonic()
        if topic == JS:
            q = joints(msg)
            if q is None:
                return
            state['joint'] = (now,q)
        if topic == INFO:
            state['info'] = msg
        if topic == RAW:
            if msg.encoding not in ('rgb8','bgr8'):
                raise ValueError(f'Unsupported image encoding {msg.encoding}')
            frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height,msg.step)[:,:3*msg.width].reshape(msg.height,msg.width,3)
            if msg.encoding == 'rgb8':
                frame = frame[:,:,::-1]
            msg = CompressedImage(header=msg.header, format='jpeg',
                                  data=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,96])[1].tobytes())
            topic, typ = JPEG, 'sensor_msgs/msg/CompressedImage'
        save(topic,typ,msg,ns)
        if topic == JPEG:
            state['frame'] = (now,ns,msg)

    topics = [(JS,JointState),(INFO,CameraInfo),(RAW,Image) if args.raw else (JPEG,CompressedImage)]
    for name, cls in topics:
        typ = 'sensor_msgs/msg/'+cls.__name__
        node.create_subscription(cls,name,lambda m,n=name,t=typ:receive(n,t,m),qos_profile_sensor_data)
    if args.tcp:
        for _ in range(30):
            types = dict(node.get_topic_names_and_types()).get(args.tcp,[])
            if types:
                break
            rclpy.spin_once(node,timeout_sec=.1)
            time.sleep(.05)
        if len(types)!=1:
            raise RuntimeError('Brak tematu TCP. Sprawdź nazwę lub uruchom bez --tcp i zapisz screeny.')
        node.create_subscription(get_message(types[0]),args.tcp,
                                 lambda m: receive(args.tcp,types[0],m),qos_profile_sensor_data)
    print('Zapis:',folder,flush=True)
    goto = node.create_publisher(String, '/goto_position', 1)
    result_topic = '/goto_position/result'
    def result(m):
        save(result_topic, 'std_msgs/msg/Bool', m, time.time_ns())
        if not m.data or state.get('phase') != 'moving':
            raise Abort('Błąd lub nieoczekiwany wynik goto')
        state['phase'] = 'arrived'
        state['arrived'] = time.monotonic()
        state.pop('frame',None)

    def bridge(m):
        if json.loads(m.data).get('state') == 'running':
            raise Abort('Aktywny most RL')

    node.create_subscription(Bool,result_topic,result,1)
    node.create_subscription(String,'/rl_supervisor/status',bridge,10)
    def check_link():
        if goto.get_subscription_count()!=1 or node.count_publishers(result_topic)!=1:
            raise Abort('Wymagany jeden odbiorca goto i jeden nadawca result. Sprawdź sterownik.')
        if node.count_publishers('/goto_position')!=1:
            raise Abort('Inny nadawca goto. Zamknij GUI i inne programy ruchu.')
        if not rclpy.ok():
            raise Abort('ROS wyłączony')

    moves = folder/'moves.csv'
    moves.write_text('leg,source,target,send_ns,confirmed_ns,duration_s,err_deg'+chr(10))
    phase_start = time.monotonic()
    state['phase']='hold'
    print('Początek w rl_look. Postój 10 s. Automatycznie 6 przejazdów.')
    report = 0
    with (folder/'holds.csv').open('w',newline='') as fp:
        table = csv.writer(fp)
        table.writerow(['index','pose','receipt_ns','image_stamp_ns','joint_age_ms','frames','camera_info','tcp_received']+
                       [f'q{i}_rad' for i in range(1,7)])
        while index < len(SEQ) and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.1)
            now = time.monotonic()
            target = SEQ[index]
            jt,q = state.get('joint',(-1,None))
            if now-jt > .3:
                q = None
            phase = state['phase']
            if phase == 'moving':
                if now-sent > 60:
                    raise Abort('Brak wyniku goto przez 60 s')
                if q is None or now-state.get('last_image',-1)>2:
                    raise Abort('Brak aktualnych stawów lub kamery w ruchu')
                if max(abs(delta(q,POSE[SEQ[index-1]])))>5 and max(abs(delta(q,POSE[target])))>5:
                    seen_motion=True
                if 'frame' in state:
                    state['last_image']=state.pop('frame')[0]
                if now-report>=1:
                    report=now
                    print(f'Przejazd {index}/6 do {target}, {now-sent:.1f} s, czekam na wynik')
                continue
            if phase == 'arrived':
                if now-state['arrived']>4:
                    raise Abort('Wynik goto bez potwierdzenia pozycji przez stawy')
                if q is None or jt<=state['arrived'] or max(abs(delta(q,POSE[target])))>1:
                    continue
                if not seen_motion:
                    raise Abort('Brak próbek przejazdu między pozycjami')
                err=max(abs(delta(q,POSE[target])))
                with moves.open('a') as log:
                    print(index,SEQ[index-1],target,sent_ns,time.time_ns(),round(now-sent,3),round(err,3),sep=',',file=log)
                print(f'POTWIERDZONO przejazd {index}/6 do {target} po {now-sent:.1f} s')
                phase_start=now
                state['phase']='hold'
                state.pop('frame',None)
                hold.reset()
                continue
            if now-phase_start > 40:
                raise Abort('Brak stabilnego pomiaru przez 40 s. Sprawdź pozycję i kamerę.')
            if now-report >= 1:
                report = now
                age = now-state.get('last_image',-1)
                elapsed = 0 if hold.start is None else now-hold.start
                print(f'{index+1}/7 {target} | postój {elapsed:.1f}/10 s | '+
                      ('brak stawów' if q is None else f'błąd pozycji {max(abs(delta(q,POSE[target]))):.2f}°')+
                      (' | brak obrazu' if age>1 else '')+(' | brak CameraInfo' if INFO not in created else ''),flush=True)
            if 'frame' not in state:
                continue
            t,ns,msg = state.pop('frame')
            state['last_image'] = t
            if now-t>.3 or abs(jt-t)>.3:
                hold.reset()
                continue
            stamp_pair=(msg.header.stamp.sec,msg.header.stamp.nanosec)
            if stamp_pair==state.get('last_stamp'):
                continue
            state['last_stamp']=stamp_pair
            if not hold.update(t,q,target):
                continue
            img = cv2.imdecode(np.frombuffer(msg.data,np.uint8),cv2.IMREAD_COLOR)
            if img is None:
                hold.reset()
                print('Nie można odczytać obrazu. Sprawdź strumień.')
                continue
            ci = state.get('info')
            valid = ci is not None and (ci.height,ci.width)==img.shape[:2] and ci.k[0]>0
            name = f'{index+1:02d}_{target}'
            (folder/(name+'.jpg')).write_bytes(bytes(msg.data))
            if valid:
                np.savez(folder/(name+'_raw.npz'),bgr=img,K=np.array(ci.k).reshape(3,3),D=np.array(ci.d),q=q)
            stamp = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            table.writerow([index+1,target,ns,stamp,round((t-jt)*1000,2),hold.frames,valid,args.tcp in created,*q])
            fp.flush()
            save(MARK,'std_msgs/msg/String',String(data=json.dumps(dict(name=name,receipt_ns=ns))),ns)
            print('ZAPISANO',name,'|', 'NPZ + JPG' if valid else 'JPG, brak zgodnego CameraInfo',flush=True)
            hold.reset()
            index += 1
            if index < len(SEQ):
                if not valid:
                    raise Abort('Brak zgodnego CameraInfo. Przerywam przed kolejnym ruchem.')
                check_link()
                if time.monotonic()-jt>.3 or max(abs(delta(q,POSE[SEQ[index-1]])))>1:
                    raise Abort('Brak aktualnego potwierdzenia pozycji początkowej')
                command=String(data=SEQ[index])
                sent_ns=time.time_ns()
                sent=time.monotonic()
                seen_motion=False
                state['phase']='moving'
                save('/goto_position','std_msgs/msg/String',command,sent_ns)
                print(f'WYSYŁAM przejazd {index}/6: {SEQ[index-1]} -> {SEQ[index]}')
                goto.publish(command)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',action='store_true',help='Use /kinova_color and compress to JPEG locally')
    parser.add_argument('--tcp',help='Optional published ROS topic with actual TCP pose')
    parser.add_argument('--out',type=Path,default=Path.home()/'Downloads')
    args = parser.parse_args()
    print('AUTO: 3 x rl_look -> rl_look_flip -> rl_look. Start w rl_look.')
    print('Zamknij GUI i most. Sprawdź drogę i dostęp do E-stop. Nie przesuwaj Spota.')
    print('Ctrl+C wyłącza sekwencję, NIE zatrzymuje już wysłanego ruchu.')
    if input('Wpisz START, aby uruchomić całą serię: ').strip() != 'START':
        return
    folder = args.out/datetime.now().strftime('flip_auto_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    rclpy.init(args=[])
    node = Node('flip_observer')
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(folder/'bag'),storage_id='sqlite3'),bag.ConverterOptions('cdr','cdr'))
    try:
        holder = [writer]
        del writer
        n = record(node,args,folder,holder)
        print(f'Zakończono {n}/7.')
    except Abort as e:
        print('PRZERWANO:',e,'Brak kolejnych komend. Wysłany ruch może trwać.')
        raise SystemExit(1)
    except KeyboardInterrupt:
        print('Przerwano. Wysłany ruch może trwać. Zachowuję częściowy zapis.')
    finally:
        holder.clear()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print('Folder:',folder)


if __name__ == '__main__':
    main()
