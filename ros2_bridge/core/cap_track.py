"""
Live board tracking from the wrist camera while the arm moves (docs 6.101).

The board pose is measured once ("Measure"); afterwards Spot may slide. Each frame, the visible red caps
(often only one or two) correct a translation d of the board in the arm base frame with a Kalman filter;
the rotation stays as measured. A slow drift model (drift=0.008) matters: at 0.02 a single visible cap let
the filter run 5 cm down the viewing ray within 0.3 s. The image arrives about LAG s after the joint state of the moment it was
taken (fitted on bags of 2026-12-04; the header stamp is the publish time), so the camera pose is computed
from the joint angles LAG s earlier.
"""

import numpy as np

import core.cap_board as CB
import core.lab_calib as LC

LAG = 0.24                     # image age vs joint state [s]


class CapTracker:
    def __init__(self, core, board_p, board_R, K, D=None, lag=LAG, sigma_px=8.0, drift=0.008,
                 gate_px=60.0, p0=0.005, axes=(0, 1, 2), max_shift=0.06, gate_max_px=200.0):
        """drift: board speed scale [m/sqrt(s)] (process noise); p0: initial std of the measurement [m].
        gate_max_px: cap on the search radius (lab 9.12: after 7 s blind it grew past 400 px and a lone cap
        was taken for its neighbour, 35 mm jump; 120 px delayed a real 4 cm slide by 2.7 s)."""
        self.core, self.p0, self.R0 = core, np.asarray(board_p, float), np.asarray(board_R, float)
        self.K, self.D = np.asarray(K, float), (np.zeros(5) if D is None else np.asarray(D, float))
        self.lag, self.s2, self.q, self.gate, self.max_shift = lag, sigma_px ** 2, drift ** 2, gate_px, max_shift
        self.gate_max = gate_max_px
        self.pts = LC.blob_points(core)
        self.m = np.zeros(3)
        self.m[list(axes)] = 1.0                       # free axes of d
        self.d, self.P, self.t = np.zeros(3), np.diag(self.m) * p0 ** 2 + np.eye(3) * 1e-10, None
        self.n_used = 0
        self.img_lag = float("nan")      # set by the bridge: image stamp behind the newest joint state [s]

    def board(self):
        return self.p0 + self.d, self.R0

    def _uv(self, T_cam_base, d):
        uv, z = CB.project(self.K, self.D, CB.compose(T_cam_base, (self.p0 + d, self.R0)), self.pts)
        return uv, z

    def _jac(self, T_cb, uv, i):
        """Numeric Jacobian of cap i's pixel w.r.t. d (free axes only)."""
        H = np.zeros((2, 3))
        for k in np.flatnonzero(self.m):
            dd = self.d.copy()
            dd[k] += 1e-4
            H[:, k] = (self._uv(T_cb, dd)[0][i] - uv[i]) / 1e-4
        return H

    def update(self, t, q_img, bgr):
        """t: image time [s]; q_img: joint angles at t - lag; returns the number of caps used."""
        if self.t is not None:
            self.P += np.diag(self.m) * self.q * max(t - self.t, 0.0)
        self.t = t
        T_cb = CB.inv(*CB.compose(self.core.flange_pose_R(q_img + LC.JOINT_OFFSET), LC.flange_cam()))
        uv, z = self._uv(T_cb, self.d)
        blobs = CB.find_blobs(CB.red_mask(bgr), min_area=150)
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        pairs, Hs = [], {}
        for i in range(5):
            if z[i] < 0.08:
                continue
            Hs[i] = self._jac(T_cb, uv, i)
            # search radius grows with the filter's own uncertainty
            gate = min(max(self.gate, 3.0 * np.sqrt(np.trace(Hs[i] @ self.P @ Hs[i].T))), self.gate_max)
            a_exp = np.pi * (f * CB.CAP_RADIUS / z[i]) ** 2
            for j, b in enumerate(blobs):
                e = np.hypot(b[0] - uv[i, 0], b[1] - uv[i, 1])
                if e < gate and a_exp / 6.0 <= b[2] <= a_exp * 6.0:
                    pairs.append((e, i, j))
        used, seen, n = set(), set(), 0
        for e, i, j in sorted(pairs):
            if i in seen or j in used:
                continue
            seen.add(i)
            used.add(j)
            H = self._jac(T_cb, uv, i)
            r = np.array(blobs[j][:2]) - uv[i]
            S = H @ self.P @ H.T + np.eye(2) * self.s2
            if r @ np.linalg.solve(S, r) > 13.8:            # chi2(2) 0.999: wrong blob
                continue
            G = self.P @ H.T @ np.linalg.inv(S)
            self.d = self.d + self.m * (G @ r)
            self.P = (np.eye(3) - G @ H) @ self.P
            uv = self._uv(T_cb, self.d)[0]
            n += 1
        nd = np.linalg.norm(self.d)
        if nd > self.max_shift:              # beyond any slide seen on the lab floor: distrust
            self.d *= self.max_shift / nd
        self.n_used = n
        return n

    def text(self):
        return f"trk {np.round(1000 * self.d).astype(int).tolist()}mm n{self.n_used} lag{self.img_lag:.2f}s"
