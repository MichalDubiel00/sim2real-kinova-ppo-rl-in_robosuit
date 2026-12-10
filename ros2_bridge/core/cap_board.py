#!/usr/bin/env python3
"""
Board pose from the five red E-stop caps (Gen3 wrist camera). Docs 6.85.

T_base_board = T_base_flange (training FK) * T_flange_cam (URDF) * T_cam_board (PnP)
  1. red mask (two hue bands) -> round blobs -> centroids [px]
  2. caps projected from a prior board pose (tape measure) -> blob/cap association
  3. PnP on the known 3D cap layout (ObsCore.btn_offsets, board frame); the centre cap
     sticks out of the corner plane, so 4-5 points are non-coplanar
  4. one outlier dropped when the reprojection error is too large
Colour image + camera_info only; depth is an optional cross-check (depth_check).
Measured once on a still arm, as with ArUco: the board pose is constant per episode.
"""

import numpy as np

try:
    import cv2
except ImportError:          # logic tests without OpenCV
    cv2 = None

try:
    from .aruco_board import compose, inv, average_poses, rot_err_deg  # noqa: F401
except ImportError:          # run as a script / imported from core/ on sys.path
    from aruco_board import compose, inv, average_poses, rot_err_deg  # noqa: F401

# Kortex URDF (kortex_description gen3 6dof, color_module): camera_color_frame in
# end_effector_link; optical axes (z forward, x right, y down).
P_EEL_CAM = np.array([0.0, 0.05639, -0.00305])
R_EEL_CAM = np.diag([-1.0, -1.0, 1.0])            # rpy (pi, pi, 0)
# end_effector_link in the training flange: URDF FK vs training FK (26.11) match to 0.1 mm
# with this rotation; same as labpy.R_FLANGE_TOOL fitted from twists (docs 6.80).
R_FLANGE_EEL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
P_FLANGE_CAM_URDF = R_FLANGE_EEL @ P_EEL_CAM
R_FLANGE_CAM_URDF = R_FLANGE_EEL @ R_EEL_CAM

MAX_TILT_DEG = 30.0           # arm faces an upright board
CAP_RADIUS = 0.020           # visible red disc [m], for the blob size gate
HUE_LO, HUE_HI = 6, 160      # red = H <= HUE_LO or H >= HUE_HI (OpenCV H 0..179); wood is above 6, shaded caps reach 160


def img_to_bgr(m):
    """sensor_msgs/Image or CompressedImage -> BGR uint8 (rgb8, bgr8, rgba8, bgra8, mono8; jpeg/png)."""
    if hasattr(m, "format"):
        return cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(m.encoding)
    if ch is None:
        raise ValueError(f"unsupported encoding {m.encoding}")
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * ch].reshape(m.height, m.width, ch)
    if ch == 1:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    if m.encoding.startswith("rgb"):
        return cv2.cvtColor(np.ascontiguousarray(a[:, :, :3]), cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(a[:, :, :3])


def depth_to_np(m):
    """-> (array, scale to metres)."""
    if m.encoding in ("16UC1", "mono16"):
        return np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, :m.width], 0.001
    if m.encoding == "32FC1":
        return np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, :m.width], 1.0
    raise ValueError(f"unsupported depth encoding {m.encoding}")


def red_mask(bgr, s_min=110, v_min=25):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = (cv2.inRange(hsv, (0, s_min, v_min), (HUE_LO, 255, 255))
         | cv2.inRange(hsv, (HUE_HI, s_min, v_min), (179, 255, 255)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)


def find_blobs(mask, min_area=30, min_circ=0.55, border=2):
    """[(u, v, area, circularity)] of roundish blobs, largest first. Blobs touching the
    image border are dropped: a clipped cap shifts the centroid (8 px in the selftest)."""
    cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    h, w = mask.shape[:2]
    out = []
    for c in cs:
        x, y, bw, bh = cv2.boundingRect(c)
        if x < border or y < border or x + bw > w - border or y + bh > h - border:
            continue
        a = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if a < min_area or per <= 0:
            continue
        circ = 4 * np.pi * a / per ** 2
        if circ < min_circ:
            continue
        mo = cv2.moments(c)
        out.append((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], a, circ))
    return sorted(out, key=lambda b: -b[2])


def project(K, D, T_cam_board, pts_board):
    """Pixels [n,2] and camera depth [n] of board-frame points."""
    p, R = T_cam_board
    pc = pts_board @ R.T + p
    uv, _ = cv2.projectPoints(pts_board, cv2.Rodrigues(R)[0], p, K, D)
    return uv.reshape(-1, 2), pc[:, 2]


def associate(blobs, uv_pred, z_pred, K, gate_px, size_tol=2.5):
    """Greedy nearest blob per cap inside gate_px with a plausible area.
    Returns {cap index: blob index}."""
    f = 0.5 * (K[0, 0] + K[1, 1])
    pairs = []
    for i, (uv, z) in enumerate(zip(uv_pred, z_pred)):
        a_exp = np.pi * (f * CAP_RADIUS / z) ** 2
        for j, b in enumerate(blobs):
            d = np.hypot(b[0] - uv[0], b[1] - uv[1])
            if d <= gate_px and a_exp / size_tol ** 2 <= b[2] <= a_exp * size_tol ** 2:
                pairs.append((d, i, j))
    match, used = {}, set()
    for d, i, j in sorted(pairs):
        if i not in match and j not in used:
            match[i] = j
            used.add(j)
    return match


def _pnp(obj, img, K, D, guess):
    rv, tv = cv2.Rodrigues(guess[1])[0], guess[0].reshape(3, 1).copy()
    ok, rv, tv = cv2.solvePnP(obj, img, K, D, rv, tv, useExtrinsicGuess=True,
                              flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, rv, tv)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    return (tv.ravel(), cv2.Rodrigues(rv)[0]), err


def _search(blobs, offsets, K, D, T_cam_prior, max_err_px, min_caps, n_blobs=8):
    """Prior-free association: every assignment of caps to blobs (>= min_caps caps), SQPnP + LM.
    The cross is symmetric under 90 deg turns, so among fits within max_err_px the one closest
    in rotation to the prior wins. Returns (T_cam_board, err, caps, match) or None."""
    from itertools import combinations, permutations
    bl = list(range(min(len(blobs), n_blobs)))
    best = None
    for k in range(5, min_caps - 1, -1):
        for caps in combinations(range(5), k):
            obj = offsets[list(caps)].astype(np.float64)
            for js in permutations(bl, k):
                img = np.array([blobs[j][:2] for j in js], dtype=np.float64)
                ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
                if not ok:
                    continue
                rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, rv, tv)
                proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
                err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
                if err.max() > max_err_px:
                    continue
                R = cv2.Rodrigues(rv)[0]
                if np.any((obj @ R.T + tv.ravel())[:, 2] <= 0):
                    continue
                d = rot_err_deg(R, T_cam_prior[1])
                if best is None or d < best[0] - 1e-6:
                    best = (d, (tv.ravel(), R), err, list(caps), dict(zip(caps, js)))
        if best is not None:
            break                                  # prefer the most caps
    return None if best is None else best[1:]


def _refine_upright(K, D, T_base_cam, pts, caps, uv, T, sigma_deg, sigma_px=3.0):
    """Pose refined with the prior that the board stands upright facing the arm (R = I within sigma_deg).
    Seen head-on the caps fix the position well but the turn poorly (5-7 deg too much on 2026-12-03)."""
    from scipy.optimize import least_squares
    T_cb = inv(*T_base_cam)
    P = np.asarray(pts, dtype=np.float64)[caps]

    def res(y):
        Tc = compose(T_cb, (y[:3], cv2.Rodrigues(y[3:])[0]))
        pr = cv2.projectPoints(P, cv2.Rodrigues(Tc[1])[0], Tc[0], K, D)[0].reshape(-1, 2)
        return np.r_[(pr - uv).ravel() / sigma_px, y[3:] / np.radians(sigma_deg)]
    y = least_squares(res, np.r_[T[0], cv2.Rodrigues(T[1])[0].ravel()], x_scale="jac").x
    err = np.linalg.norm(res(y)[:2 * len(caps)].reshape(-1, 2) * sigma_px, axis=1)
    return (y[:3], cv2.Rodrigues(y[3:])[0]), err


def board_from_image(bgr, K, D, T_base_cam, offsets, prior, gate_px=120.0,
                     max_err_px=8.0, min_caps=4, upright_deg=None):
    """One frame -> dict(T_base_board, err_px, caps, blobs, uv_pred) or dict(fail=reason).
    offsets: [5,3] cap tops in the board frame; prior: (p, R) board in base."""
    T_cam_base = inv(*T_base_cam)
    T_cam_prior = compose(T_cam_base, prior)
    uv_pred, z_pred = project(K, D, T_cam_prior, offsets)
    blobs = find_blobs(red_mask(bgr))
    res = dict(blobs=blobs, uv_pred=uv_pred)
    match = associate(blobs, uv_pred, z_pred, K, gate_px)
    caps = sorted(match)
    err = np.array([np.inf])
    while len(match) >= min_caps:
        obj = offsets[caps].astype(np.float64)
        img = np.array([blobs[match[i]][:2] for i in caps], dtype=np.float64)
        r = _pnp(obj, img, K, D, T_cam_prior)
        if r is None:
            return dict(res, fail="PnP failed")
        T_cam_board, err = r
        if err.max() <= max_err_px or len(caps) <= min_caps:
            break
        caps.pop(int(np.argmax(err)))            # drop one outlier, re-solve
    if err.max() > max_err_px:
        alt = _search(blobs, offsets, K, D, T_cam_prior, max_err_px, min_caps)
        if alt is None:
            return dict(res, fail=(f"{len(match)}/5 caps matched ({len(blobs)} red blobs)" if len(match) < min_caps
                                   else f"reprojection {err.max():.1f} px > {max_err_px} (caps {caps})"))
        T_cam_board, err, caps, match = alt
        res["searched"] = True
    T = compose(T_base_cam, T_cam_board)
    if upright_deg:
        uv = np.array([blobs[match[i]][:2] for i in caps], dtype=np.float64)
        T, err = _refine_upright(K, D, T_base_cam, offsets, caps, uv, T, upright_deg)
    tilt = rot_err_deg(T[1], np.eye(3))
    if tilt > MAX_TILT_DEG:                      # the cross looks the same every 90 deg
        return dict(res, fail=f"board turned by {tilt:.0f} deg: wrong cap assignment")
    return dict(res, T_base_board=T, err_px=err, caps=caps,
                uv_obs={i: blobs[match[i]][:2] for i in caps})


def depth_check(depth, K, T_cam_board, offsets, caps, win=3, scale=0.001):
    """Measured minus PnP depth [m] per cap (NaN without valid depth). depth must be
    registered to the colour image; uint16 in mm (scale 0.001) or float32 in m (scale 1)."""
    uv, z = project(K, np.zeros(5), T_cam_board, offsets)
    out = {}
    for i in caps:
        u, v = int(round(uv[i, 0])), int(round(uv[i, 1]))
        patch = depth[max(v - win, 0):v + win + 1, max(u - win, 0):u + win + 1].astype(np.float64) * scale
        patch = patch[np.isfinite(patch) & (patch > 0.05)]
        out[i] = float(np.median(patch) - z[i]) if patch.size else float("nan")
    return out


def draw(bgr, res, labels=True):
    """Annotated copy: predicted caps (yellow), blobs (green), matched caps (blue)."""
    im = bgr.copy()
    for b in res.get("blobs", []):
        cv2.circle(im, (int(b[0]), int(b[1])), int(np.sqrt(b[2] / np.pi)) + 2, (0, 255, 0), 1)
    for i, uv in enumerate(res.get("uv_pred", [])):
        cv2.drawMarker(im, (int(uv[0]), int(uv[1])), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
        if labels:
            cv2.putText(im, f"btn{i}", (int(uv[0]) + 6, int(uv[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for i, uv in res.get("uv_obs", {}).items():
        cv2.circle(im, (int(uv[0]), int(uv[1])), 4, (255, 0, 0), -1)
    if "fail" in res:
        cv2.putText(im, res["fail"], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return im


def render_synthetic(K, T_cam_board, offsets, size, distractors=()):
    """Grey scene with yellow housings and red caps (selftest, offline checks)."""
    w, h = size
    im = np.full((h, w, 3), 110, np.uint8)
    f = K[0, 0]
    uv, z = project(K, np.zeros(5), T_cam_board, offsets)
    for (u, v), zi in zip(uv, z):
        s = int(f * 0.035 / zi)
        cv2.rectangle(im, (int(u) - s, int(v) - s), (int(u) + s, int(v) + s), (0, 200, 230), -1)
        cv2.circle(im, (int(u), int(v)), int(f * CAP_RADIUS / zi), (20, 20, 200), -1)
    for (u, v, r) in distractors:
        cv2.circle(im, (int(u), int(v)), int(r), (30, 30, 210), -1)
    return im


HOME_DEG = [0.0, 15.0, 230.0, 0.0, 55.0, 90.0]     # lab saved action "Home"


def view_pose(core, back=0.25, q0_deg=HOME_DEG, steps=40):
    """Joint angles of Home moved `back` metres along base -x (orientation kept): the lying-Spot
    viewing pose, all five caps in view (docs 6.85). DLS on the training FK."""
    q = np.radians(q0_deg)
    for _ in range(steps):
        q = q + core.joint_step(q, [-back / steps, 0, 0], [0, 0, 0], 1.0)
    return q


def selftest():
    """Synthetic chain from the viewing pose, P85B scene, lab 25.11 board: render -> detect -> pose."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from core.obs_core import ObsCore, SCENES
    core = ObsCore(SCENES["p85b"])
    offs = core.btn_offsets
    q = view_pose(core)
    T_bf = core.flange_pose_R(q)
    T_bc = compose(T_bf, (P_FLANGE_CAM_URDF, R_FLANGE_CAM_URDF))
    truth = (np.array([0.81, -0.03, 0.46]), np.eye(3))
    W, H, hfov = 1280, 720, np.radians(65)          # worst case: 65 deg diagonal
    fx = np.hypot(W, H) / 2 / np.tan(hfov / 2)
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]])
    D = np.zeros(5)
    T_cb = compose(inv(*T_bc), truth)
    uv, z = project(K, D, T_cb, offs)
    inside = np.all((uv > 0) & (uv < [W, H]), axis=1)
    print(f"cap_board: view pose {np.round(np.degrees(q), 1).tolist()} deg, board {truth[0]}: camera {np.round(T_bc[0], 3)}, view axis "
          f"{np.round(T_bc[1][:, 2], 2)}; caps at {np.round(z, 3)} m, in a {W}x{H} {np.degrees(hfov):.0f} deg diag. "
          f"view: {inside.sum()}/5, px {np.round(uv).astype(int).tolist()}")
    assert inside.all(), "caps outside the view"
    img = render_synthetic(K, T_cb, offs, (W, H), distractors=[(150, 600, 25), (uv[0, 0] + 200, uv[0, 1], 6)])
    # prior off by 4 cm / 3 deg, as a tape measure might be
    ax = np.radians(3) * np.array([0, 0, 1.0])
    prior = (truth[0] + np.array([0.03, -0.02, 0.015]), cv2.Rodrigues(ax)[0])
    res = board_from_image(img, K, D, T_bc, offs, prior)
    assert "fail" not in res, res.get("fail")
    p, R = res["T_base_board"]
    e_p, e_r = 1000 * np.linalg.norm(p - truth[0]), rot_err_deg(R, truth[1])
    print(f"cap_board: synthetic {len(res['caps'])}/5 caps, reprojection max {res['err_px'].max():.2f} px, "
          f"error {e_p:.1f} mm / {e_r:.2f} deg (prior off 39 mm / 3 deg, 2 red distractors)")
    assert e_p < 5 and e_r < 1.0, (e_p, e_r)
    # one cap hidden (fingers): 4 caps still solve
    img2 = img.copy()
    cv2.circle(img2, tuple(np.round(uv[3]).astype(int)), int(fx * 0.03 / z[3]), (110, 110, 110), -1)
    res2 = board_from_image(img2, K, D, T_bc, offs, prior)
    assert "fail" not in res2, res2.get("fail")
    e2 = 1000 * np.linalg.norm(res2["T_base_board"][0] - truth[0])
    print(f"cap_board: btn3 hidden -> caps {res2['caps']}, error {e2:.1f} mm")
    assert e2 < 8
    return img, res


if __name__ == "__main__":
    import sys
    sys.modules["tensorflow"] = None
    im, r = selftest()
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], draw(im, r))
