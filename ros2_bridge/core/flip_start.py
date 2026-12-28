"""Experimental single-pose loop. Saved Kortex action names, never interpolated commands."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlipStart:
    height: float
    name: str
    degrees: tuple

    def matches(self, q):
        if q is None or np.shape(q) != (6,):
            return False
        err = (np.degrees(q) - self.degrees + 180) % 360 - 180
        return bool(np.max(np.abs(err)) <= 1.0)

    def moves(self, back):
        return ([self.name] if back else []) + ["MEASURE", "BRIDGE"]


PROFILES = (
    FlipStart(.20, "rl_start_flip_20", (0, -41.07, -144, 180, -5, 270)),
    FlipStart(.40, "rl_start_flip_40", (0, -14.43, -133.66, 180, -5, 270)),
    FlipStart(.62, "rl_start_flip_62", (0, 15.6, -124.33, 180, -12.74, 270)),
)


def select(height):
    """Height of the Kinova base above the floor, in metres. Reject untested gaps."""
    for profile in PROFILES:
        if abs(height-profile.height) <= .00500001 and .18 <= height <= .65:
            return profile
    raise ValueError(f"No single-pose start near base height {height:.3f} m")


def at_pose(name):
    for profile in PROFILES:
        if profile.name == name:
            return profile
    raise ValueError(f"Unknown flip profile {name}")
