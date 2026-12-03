"""
Contact force limit for the twist output (docs 6.92). The training arm yields to contact through the
OSC; the lab driver executes the twist stiffly (128 N against an E-stop box on 2026-12-03).
Between f_lo and f_hi the velocity component INTO the contact is scaled to zero, motion away from it
and along it stays; above f_stop the guard trips and everything is zero until the bridge restarts.
"""

import numpy as np


class ForceGuard:
    def __init__(self, f_lo=40.0, f_hi=70.0, f_stop=100.0):
        assert 0 < f_lo < f_hi < f_stop
        self.f_lo, self.f_hi, self.f_stop = f_lo, f_hi, f_stop
        self.bias = None
        self._tare = []
        self.f = np.zeros(3)
        self.peak = 0.0
        self.tripped = False

    def tare(self, f):
        """Samples with the arm still and free; call set_bias() afterwards."""
        self._tare.append(np.asarray(f, dtype=np.float64))

    def set_bias(self, n_min=10):
        if len(self._tare) < n_min:
            return False
        self.bias = np.median(self._tare, axis=0)
        return True

    def update(self, f):
        """Force on the tool in the arm base frame [N]."""
        self.f = np.asarray(f, dtype=np.float64) - self.bias
        m = float(np.linalg.norm(self.f))
        self.peak = max(self.peak, m)
        if m >= self.f_stop:
            self.tripped = True

    @property
    def active(self):
        return self.tripped or float(np.linalg.norm(self.f)) > self.f_lo

    def limit(self, v, w):
        """(v, w, limited) with the motion into the contact reduced."""
        v, w = np.asarray(v, dtype=np.float64), np.asarray(w, dtype=np.float64)
        if self.tripped:
            return np.zeros(3), np.zeros(3), True
        m = float(np.linalg.norm(self.f))
        if m <= self.f_lo:
            return v, w, False
        s = float(np.clip((self.f_hi - m) / (self.f_hi - self.f_lo), 0.0, 1.0))
        n = self.f / m                          # reaction on the tool points out of the contact
        into = min(0.0, float(v @ n))
        return v - (1.0 - s) * into * n, s * w, True
