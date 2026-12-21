"""Optional proposal coordinates for the fixed-sky, fixed-mass-ratio aligned problem."""

from dataclasses import dataclass

import numpy as np


def slope_weights(frequency, power):
    """Fit a time shift in seconds with a free constant phase offset.

    Centering frequency profiles out a phase intercept. A fixed-phase
    projection would use frequency itself in both weighted products.
    """
    f, w = np.asarray(frequency, dtype=float), np.asarray(power, dtype=float)
    if (
        f.ndim != 1
        or f.size < 2
        or f.shape != w.shape
        or not np.isfinite([f, w]).all()
        or np.any(w < 0)
        or not np.any(w > 0)
    ):
        raise ValueError("Invalid phase regression inputs")
    df = f - np.average(f, weights=w)
    variance = w @ (df**2)
    if variance <= 0 or np.unique(f[w > 0]).size < 2:
        raise ValueError("Degenerate phase fit")
    return w * df / (2 * np.pi * variance)


@dataclass(frozen=True)
class ConditionalChart:
    """Map fractional chirp shift, seconds and distance ratio to proposal space.

    Slopes in seconds are tabulated on a symmetric uniform mass grid.
    Tables from slope_weights assume a free phase in the fit, even
    when used as proposal coordinates for a fixed-phase likelihood.
    They do not give the fixed-phase curvature direction in general.
    Physical box support must be imposed in physical coordinates.
    """

    width: float
    slopes: np.ndarray
    shear: bool
    scale_distance: bool

    def __post_init__(self):
        if not 0 < self.width < 1:
            raise ValueError("Invalid chirp interval")
        a = np.array(self.slopes, dtype=float, copy=True)
        if (
            a.ndim != 1
            or a.size < 3
            or a.size % 2 != 1
            or not np.isfinite(a).all()
            or a[a.size // 2] != 0
        ):
            raise ValueError("Expected finite odd-length slopes centred on zero")
        a.flags.writeable = False
        object.__setattr__(self, "slopes", a)

    def _terms(self, m):
        if not np.all(np.isfinite(m) & (np.abs(m) <= self.width)):
            raise ValueError("Chirp outside chart")
        scale = (1 + m) ** (5 / 6) if self.scale_distance else np.ones_like(m)
        grid = np.linspace(-self.width, self.width, self.slopes.size)
        shift = (
            np.clip(np.interp(m, grid, self.slopes), -0.05, 0.05)
            if self.shear
            else np.zeros_like(m)
        )
        return shift, scale

    def forward(self, x):
        """Return chart points and absolute forward Jacobian determinant."""
        m, t, d = np.moveaxis(x, -1, 0)
        shift, scale = self._terms(m)
        return np.stack((m, t - shift, d / scale), axis=-1), 1 / scale

    def inverse(self, y):
        """Restore physical coordinates before testing physical prior support."""
        m, t, d = np.moveaxis(y, -1, 0)
        shift, scale = self._terms(m)
        return np.stack((m, t + shift, d * scale), axis=-1)

    def tangent(self):
        """Return the unit-determinant linear proposal map at injection."""
        mat = np.eye(3)
        if self.shear:
            i = len(self.slopes) // 2
            mat[1, 0] = (
                -(self.slopes[i + 1] - self.slopes[i - 1]) * i / (2 * self.width)
            )
        if self.scale_distance:
            mat[2, 0] = -5 / 6
        return mat
