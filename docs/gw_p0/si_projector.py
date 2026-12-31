"""Si diamond Kleinman–Bylander matrix elements for one pinned scalar UPF1.

Indices refer to the fractional fcc primitive cell of docs.gw_dyson.q_si.
No augmentation, core correction, D mixing, spin or k-point weight.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn

PSEUDO = "6ab22ac0f3309ea597fc4a0c634d11b9c81e1c3a99d9d504eebee2b79a5d699b"
TAU = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])


@dataclass(frozen=True)
class Silicon:
    radial: CubicSpline
    strength: np.ndarray

    def overlaps(
        self, block, reciprocal, shift_cartesian, *, derivative=False, count=None
    ):
        """<beta|n> and optional fixed-basis Cartesian derivative.

        Cancel the atom-specific k phase and (-i)^l between the bra and
        ket. Use a real Cartesian p triplet with equal diagonal coupling.
        """
        b = np.asarray(reciprocal)
        c = block.coefficients
        if (
            b.shape != (3, 3)
            or c.ndim != 3
            or c.shape[1] != 1
            or c.shape[-1] != len(block.miller)
        ):
            raise ValueError("need scalar Bloch states")
        shift = np.asarray(shift_cartesian, float)
        if shift.shape != (3,) or not np.isfinite(shift).all():
            raise ValueError("need a finite Cartesian shift")
        g = block.miller
        vec = (g + block.k_fractional) @ b + shift
        x = np.einsum("gi,gi->g", vec, vec)
        if not np.isfinite(x).all() or x.max() > self.radial.x[-1]:
            raise ValueError("projector momentum outside table")
        r = self.radial(x)
        basis = np.column_stack((np.ones(len(x)), vec))
        beta = basis * r
        if derivative:
            dbeta = 2 * vec[:, None, :] * (basis * self.radial(x, 1))[:, :, None]
            dbeta[:, 1:, :] += r[:, 1:, None] * np.eye(3)
            beta = np.column_stack((beta, dbeta.reshape(len(x), -1)))
        volume = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
        phase = np.exp(2j * np.pi * g @ TAU.T)
        y = c[:count, 0] @ ((phase[:, :, None] * beta[:, None, :]).reshape(len(x), -1))
        y = y.reshape(len(y), 2, -1) / np.sqrt(volume)
        if derivative:
            return y[:, :, :4], y[:, :, 4:].reshape(len(y), 2, 4, 3)
        return y

    def expectation(self, block, reciprocal, shift_cartesian, nocc=4):
        """Sum Vnl over occupied bands translated by shift, Hartree."""
        if not 0 < nocc <= len(block.energy_ha):
            raise ValueError("wrong occupation")
        y = self.overlaps(block, reciprocal, shift_cartesian, count=nocc)
        return float(np.sum(abs(y) ** 2 * self.strength))

    def velocity(self, block, reciprocal, nocc=4):
        """Return only <empty|dVnl/dk_cartesian|occupied> in atomic units."""
        if not 0 < nocc < len(block.energy_ha):
            raise ValueError("wrong occupation")
        y, dy = self.overlaps(block, reciprocal, np.zeros(3), derivative=True)
        d = dy * self.strength[None, None, :, None]
        return np.einsum("catx,vat->cvx", d[nocc:].conj(), y[:nocc]) + np.einsum(
            "cat,vatx->cvx", y[nocc:].conj(), d[:nocc]
        )


def _radial(r, rab, beta):
    """Simpson integral of beta(r)*r*j_l(pr), with j1/p regular at p=0."""
    if len(r) % 2 != 1 or beta.shape != (2, len(r)) or rab.shape != r.shape:
        raise ValueError("odd common Simpson mesh required")
    factor = np.ones(len(r))
    factor[1:-1:2] = 4
    factor[2:-1:2] = 2
    weights = beta * (r * rab * factor / 3)
    p = np.arange(2401) / 200
    arg = p[:, None] * r
    s = np.sqrt(4 * np.pi) * (spherical_jn(0, arg) @ weights[0])
    f = spherical_jn(1, arg) @ weights[1]
    f[1:] /= p[1:]
    f[0] = weights[1] @ r / 3
    f *= np.sqrt(12 * np.pi)
    return CubicSpline(p**2, np.column_stack([s, f, f, f]), extrapolate=False)


def read(path):
    """Only accept the Si.pz-vbc.UPF used for the archived diamond cell."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PSEUDO:
        raise ValueError("expected pinned Si.pz-vbc.UPF")
    text = raw.decode()

    def part(key):
        return text.split(f"<{key}>")[1].split(f"</{key}>")[0].strip()

    r, rab = (np.fromstring(part(k), sep=" ")[:359] for k in ("PP_R", "PP_RAB"))
    beta = np.array(
        [
            np.fromstring(
                " ".join(v.split("</PP_BETA>")[0].strip().splitlines()[2:]), sep=" "
            )
            for v in text.split("<PP_BETA>")[1:]
        ]
    )
    ds, dp = (float(v.split()[2]) / 2 for v in part("PP_DIJ").splitlines()[1:])
    return Silicon(_radial(r, rab, beta), np.array([ds, dp, dp, dp]))
