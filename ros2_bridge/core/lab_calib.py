"""
Calibration of the lab's Gen3 (docs 6.93), fitted on fingertip touches and wrist-camera images.
JOINT_OFFSET: added to the measured joint angles the training FK matches Kortex to 4-11 mm (27 mm without).
CAM_*: wrist camera pose relative to the URDF mount; CAP_DEPTH: the red blob centre lies this far behind
the cap top. Specific to this arm and camera: not for Webots or the mock.
"""

import numpy as np

JOINT_OFFSET = np.radians([-0.459, 1.047, -0.293, -0.407, 1.448, 0.223])
CAM_ROTVEC = np.array([0.05803, -0.00636, 0.03304])     # camera frame [rad]
CAM_SHIFT = np.array([0.0093, -0.0082, -0.0192])        # flange frame [m]
CAP_DEPTH = 0.0133
UPRIGHT_DEG = 2.0               # the board stands upright facing the arm: prior on its rotation
MAX_DIST = 0.55                 # camera to centre cap [m]: 6-19 mm error up to 0.50, 38 mm at 0.66


def too_far(core, T_base_cam, T_base_board):
    """Reason to reject a measurement taken from too far away, or None."""
    d = float(np.linalg.norm(T_base_board[0] + T_base_board[1] @ core.btn_offsets[0] - T_base_cam[0]))
    return f"camera {100 * d:.0f} cm from the centre cap: move the gripper closer (under {100 * MAX_DIST:.0f} cm)" \
        if d > MAX_DIST else None


def _rot(v):
    th = np.linalg.norm(v)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def flange_cam():
    """(p, R) of the wrist camera in the flange frame. cap_board is imported here, not at the top: it loads
    OpenCV, whose Qt plugins keep the supervisor GUI (which imports robots.labpy) from starting."""
    import core.cap_board as CB
    return CB.P_FLANGE_CAM_URDF + CAM_SHIFT, CB.R_FLANGE_CAM_URDF @ _rot(CAM_ROTVEC)


def blob_points(core):
    """[5,3] points of the red blob centres in the board frame (cap tops moved inward)."""
    n = np.asarray(core.btn_normals, dtype=np.float64)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    if n[0, 0] > 0:
        n = -n                                          # outward = toward the arm (-x) for btn0
    return core.btn_offsets - CAP_DEPTH * n
