"""Side-by-side simulation videos of several policies on the same seeds (docs 6.107).
Usage: MUJOCO_GL=egl python training/record_compare.py CONFIG OUT_DIR "0.20,0.40,0.62" "10000,10001,10002" \
       NAME=MODEL.zip@look|start|flip [NAME=...]
Frames every 16 physics substeps (~32 fps at 500 Hz physics), played back in real time. With loop_reset in the
config the return move is not simulated: a 1 s card marks each return to the start pose and new Measure."""
import sys, os, math
sys.modules["tensorflow"] = None
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, R + "/training"]
import multiprocessing as mp, numpy as np, yaml

LOOK = [0.0, -0.5568, -2.5011, 0.0, 0.2007, 1.5708]
STARTS = {"look": LOOK, "start": [0.0, 1.4692, -2.2410, 3.1403, -2.0200, 3.1416],
          "flip": [LOOK[0], LOOK[1], LOOK[2], math.pi, -LOOK[4], LOOK[5] + math.pi]}  # same tool pose, other wrist branch
W, H, EVERY, FPS = 640, 480, 16, 500.0 / 16


def episode(job):
    import torch, mujoco, cv2; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from train_board import env_kwargs_from_cfg, RobosuiteGymWrapper
    cfg, name, model, start, base, seed, out = job
    cfg = dict(cfg, base_z_range=[base] * 2, init_qpos=STARTS[start])
    env = RobosuiteGymWrapper(env_kwargs_from_cfg(cfg)); e = env._env; net = PPO.load(model, device="cpu")
    o, _ = env.reset(seed=seed)
    m, d = e.sim.model._model, e.sim.data._data
    rend = mujoco.Renderer(m, H, W)
    cams = []
    for az, el, dist in ((25, -20, 1.3), (90, -5, 1.4)):         # over the shoulder (robot side), side
        c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.azimuth, c.elevation, c.distance = az, el, dist; cams.append(c)
    path = f"{out}/{name}_{start}_b{base:.2f}_s{seed}.mp4"
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, 2 * H))
    st = {"k": 0, "n": 0, "spot": False, "last": None}  # frames go straight to disk (RAM)

    def grab():
        tops = np.array([d.site_xpos[i] for i in e._btn_top_ids])
        look = 0.5 * (tops.mean(0) + np.array(d.site_xpos[e.robots[0].eef_site_id[e.robots[0].arms[0]]]))
        img = []
        for c in cams:
            c.lookat[:] = look; rend.update_scene(d, c); img.append(rend.render()[:, :, ::-1].copy())
        f = np.concatenate(img, 0)
        F = float(np.linalg.norm(e._force)); col = (0, 0, 255) if F >= e.force_guard["stop"] else (0, 0, 0)
        lines = [f"{name}  start {start}  base {base:.2f} m  seed {seed}",
                 f"t {st['k'] / e.control_freq:5.1f} s  step {st['k']}  pressed {sum(e._pressed)}/5",
                 f"force {F:5.0f} N (stop {e.force_guard['stop']:.0f})" + ("  SPOT CONTACT" if st["spot"] else "")]
        for i, s in enumerate(lines):
            cv2.putText(f, s, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col if i == 2 else (0, 0, 0), 2)
        vw.write(f); st["last"] = f

    orig = e._update_force
    def upd():
        orig(); st["n"] += 1
        if st["n"] % EVERY == 0: grab()
    e._update_force = upd
    grab(); done = False
    while not done:
        a, _ = net.predict(o, deterministic=True); o, _, dn, tr, info = env.step(a); done = dn or tr; st["k"] += 1
        st["spot"] |= bool(e._check_spot_collision())
        if info.get("loop_back", 0) > st.get("back", 0):          # loop_reset: Kortex return + Measure, shown as a 1 s card
            st["back"] = info["loop_back"]; grab(); f = st["last"].copy()
            msg = f"RETRY {info['loop_retry']}: back at start, new Measure" if info["loop_retry"] > st.get("retry", 0) \
                else "latched: back at start, new Measure"
            st["retry"] = info["loop_retry"]
            cv2.putText(f, msg, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (160, 80, 0), 2)
            for _ in range(int(FPS)): vw.write(f)
    res = "SUCCESS" if info["is_success"] else ("FORCE STOP" if info["force_trip"] else "FAIL")
    f = st["last"].copy()                                      # hold the last frame 2 s with the result
    cv2.putText(f, res, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 0) if res == "SUCCESS" else (0, 0, 255), 3)
    for _ in range(int(FPS * 2)): vw.write(f)
    vw.release()
    return name, start, base, seed, res, st["k"], float(info["force_peak"]), st["spot"], path


def side_by_side(paths, out):
    import cv2
    caps = [cv2.VideoCapture(p) for p in paths]; last = [None] * len(caps); vw = None
    while True:
        alive = False
        for i, c in enumerate(caps):
            ok, f = c.read()
            if ok: last[i], alive = f, True
        if not alive: break
        f = np.concatenate(last, 1)
        if vw is None: vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (f.shape[1], f.shape[0]))
        vw.write(f)
    vw.release()


if __name__ == "__main__":
    cfg_path, out, bases, seeds = sys.argv[1:5]
    pols = [(a.split("=")[0], *a.split("=")[1].split("@")) for a in sys.argv[5:]]
    cfg = yaml.safe_load(open(cfg_path))
    cfg.update(action_delay_steps=None, force_guard={"lo": 40.0, "hi": 70.0, "stop": 80.0, "delay": 0.1})
    for k in ("init_qpos_to", "start_curriculum"): cfg.pop(k, None)
    os.makedirs(out + "/single", exist_ok=True)
    jobs = [(cfg, n, m, s, float(b), int(sd), out + "/single") for b in bases.split(",") for sd in seeds.split(",") for n, m, s in pols]
    with mp.get_context("spawn").Pool(min(len(jobs), 8)) as p: res = p.map(episode, jobs)
    with open(out + "/summary.txt", "w") as fh:
        for r in res:
            s = f"{r[0]:8s} {r[1]:5s} base {r[2]:.2f} seed {r[3]}  {r[4]:10s} steps {r[5]:4d}  peak {r[6]:5.0f} N  spot {r[7]}"
            print(s); fh.write(s + "\n")
    for b in bases.split(","):
        for sd in seeds.split(","):
            ps = [r[8] for r in res if r[2] == float(b) and r[3] == int(sd)]
            side_by_side(ps, f"{out}/compare_b{float(b):.2f}_s{sd}.mp4")
    print("done", out)
