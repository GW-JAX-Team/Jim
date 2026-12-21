"""Detector-frame sky angles and arrival time for aligned sampling."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from jimgw.core.constants import C_SI

from . import proposals
from .sites import response_geometry


class Geometry:
    """Rotate the sky about the second-to-first detector baseline and translate time at fixed sky."""

    def __init__(self, first, second, gmst, arm):
        """Construct an orthonormal Earth-fixed frame from detector vertices."""
        if arm not in ("sky", "time", "both"):
            raise ValueError("Unknown arm")
        first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        if (
            first.shape != (3,)
            or second.shape != (3,)
            or not np.isfinite([first, second]).all()
            or not np.isfinite(gmst)
        ):
            raise ValueError("Invalid detector geometry")
        self.sky = arm != "time"
        self.time = arm != "sky"
        self.gmst = gmst
        self.light = np.asarray(first) / C_SI
        z = np.asarray(first) - np.asarray(second)
        if not 0 < np.linalg.norm(z) < np.inf:
            raise ValueError("Missing baseline")
        z = z / np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) else np.array([1.0, 0.0, 0.0])
        self.frame = np.column_stack((x, np.cross(z, x), z))

    def bounds(self, base):
        """Enclose every valid physical point after the translation."""
        b = base.copy()
        if self.sky:
            b[8:10] = [[0, np.pi], [0, 2 * np.pi]]
        if self.time:
            b[7] += np.array([-1, 1]) * np.linalg.norm(self.light)
        return b

    def forward(self, c):
        """Apply the geometric delay to Jim's sheared geocentric time."""
        a, d = c[8] - self.gmst, c[9]
        n = jnp.array([jnp.cos(d) * jnp.cos(a), jnp.cos(d) * jnp.sin(a), jnp.sin(d)])
        if self.time:
            c = c.at[7].add(-jnp.dot(self.light, n))
        if self.sky:
            x, y, z = self.frame.T @ n
            c = (
                c.at[8]
                .set(jnp.arctan2(jnp.hypot(x, y), z))
                .at[9]
                .set(jnp.arctan2(y, x) % (2 * jnp.pi))
            )
        return c

    @property
    def rotation(self):
        """Separate the dynamic sky frame from the choice of coordinates."""
        return _Rotation(self.gmst, self.frame, self.light, self.sky, self.time)

    def inverse(self, c):
        """Restore geocentric angles and time."""
        return self.rotation.inverse(c)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _Rotation:
    gmst: float
    frame: np.ndarray
    light: np.ndarray
    sky: bool = field(metadata={"static": True})
    time: bool = field(metadata={"static": True})

    def inverse(self, c):
        """Restore equatorial angles before evaluating Jim's response scale."""
        det = 0.0
        if self.sky:
            t, p = c[8], c[9]
            s = jnp.sin(t)
            n = self.frame @ jnp.array([s * jnp.cos(p), s * jnp.sin(p), jnp.cos(t)])
            x, y, z = n
            r = jnp.hypot(x, y)
            c = (
                c.at[8]
                .set((jnp.arctan2(y, x) + self.gmst) % (2 * jnp.pi))
                .at[9]
                .set(jnp.arctan2(z, r))
            )
            valid = (t > 0) & (t < jnp.pi) & (p >= 0) & (p < 2 * jnp.pi) & (r > 0)
            det = jnp.where(valid, jnp.log(s) - jnp.log(r), -jnp.inf)
        else:
            a, d = c[8] - self.gmst, c[9]
            n = jnp.array(
                [jnp.cos(d) * jnp.cos(a), jnp.cos(d) * jnp.sin(a), jnp.sin(d)]
            )
        if self.time:
            c = c.at[7].add(jnp.dot(self.light, n))
        return c, det


@dataclass
class DetectorChart:
    """Compose the detector frame with the aligned sampling chart."""

    base: proposals.Chart
    geometry: Geometry

    def pullback(self, c, physical):
        """Apply the combined Jacobian to a physical log density."""
        return proposals.pullback(self.inverse, c, physical)

    @property
    def model(self):
        """Expose the physical bounds for final sample conversion."""
        return self.base.model

    def log_prior(self, c):
        """Apply the physical prior and both Jacobians."""
        return self.pullback(c, self.model.log_prior)

    def forward(self, x):
        """Transform from physical coordinates."""
        return self.geometry.forward(self.base.forward(x))

    def inverse(self, c):
        """Accumulate the inverse log Jacobians exactly once."""
        return _inverse(self.base.mapping, self.geometry.rotation, c)


def _inverse(mapping, rotation, c):
    if rotation is None:
        return mapping.inverse(c)
    u, extra = rotation.inverse(c)
    x, det = mapping.inverse(u)
    return x, det + extra


_inverse_rows = jax.jit(jax.vmap(_inverse, in_axes=(None, None, 0)))


def batch_inverse(chart, points):
    """Reuse the inverse program across native chirp-shift stages."""
    if isinstance(chart, DetectorChart):
        return _inverse_rows(chart.base.mapping, chart.geometry.rotation, points)
    return _inverse_rows(chart.mapping, None, points)


def detector_chart(base, bounds):
    """Use arrival at the first site and the first two sites' baseline.

    For a single site, rotate about its zenith. The sky rotation uses
    sidereal time at the trigger. Physical waveform projection retains
    the event model's own time dependence.
    """
    settings = base.model.settings
    if settings["lambda_max"] is not None:
        raise ValueError("Detector coordinates cannot replace a fixed sky")
    sites, gmst = response_geometry(base.model)
    first = sites[0].vertex
    second = sites[1].vertex if len(sites) > 1 else np.zeros(3)
    geometry = Geometry(first, second, gmst, "both")
    return DetectorChart(base, geometry), geometry.bounds(bounds)
