"""Ce(IV) L and M absorption in a configuration-average charge-transfer model.

SU(14) symmetry, one ligand level per 4f spin-orbital, no 4f multipole
or spin-orbit splitting. A local flat 5d band propagates at L edges.
At M edges the promoted electron blocks hybridization in its own channel.
The common ligand reference cancels in relative (eV) energy differences.
See docs/spectra_tier2/xas/README.md for hypotheses and parameter sources.
"""

from dataclasses import dataclass

import numpy as np

from atomx.embedding.charge_transfer_multiplet import gaunt
from atomx.embedding.impurity import _soc_matrix

NF = 14


@dataclass(frozen=True)
class CeTransfer:
    """Monopole parameters in eV adapted from Kotani, JJAP 32S2, 3 (1993)."""

    delta: float = 1.6
    hybridization: complex = 0.76
    u_ff: float = 10.5
    u_fc: float = 12.5
    u_fd: float = 4.0
    u_dc: float = 5.0
    d_width: float = 6.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isscalar(value) or not np.isfinite(value):
                raise ValueError("parameters must be finite scalars")
            if name != "hybridization" and not np.isrealobj(value):
                raise ValueError("only hopping can be complex")
        if self.d_width <= 0:
            raise ValueError("5d bandwidth must be positive")


def charge_ladder(model, sector):
    """Hamiltonian in normalized symmetric m-ligand-hole states, m=0…14 (M: 13).

    In M the total 4f count is m+1. Its extra one-particle energy is included
    in the unknown common core transition origin. In L the 5d interaction is
    excluded here and inserted in the local projected resolvent.
    """
    if sector not in ("ground", "L", "M"):
        raise ValueError("expected ground, L, or M charge sector")
    extra = int(sector == "M")
    m = np.arange(NF + 1 - extra)
    n = m + extra
    energy = model.delta * m + model.u_ff * n * (n - 1) / 2
    if sector != "ground":
        energy -= model.u_fc * n
    amplitude = model.hybridization * np.sqrt((NF - extra - m[:-1]) * m[1:])
    off = np.diag(amplitude, -1)
    return np.diag(energy) + off + off.conj().T


def _ground(model):
    values, vectors = np.linalg.eigh(charge_ladder(model, "ground"))
    if values[1] - values[0] < 1e-10:
        raise ValueError("degenerate charge ground state requires ensemble preparation")
    return values[0], vectors[:, 0]


def occupation(model):
    """Mean initial 4f occupancy, not an inferred fraction of Ce3+ sites."""
    _, g = _ground(model)
    return float(np.arange(NF + 1) @ abs(g) ** 2)


def _isotropic_edges(l):
    """Traced dipole strengths for j=l+1/2 then j=l−1/2, radial integral one."""
    transition = np.zeros((3, 2 * (l + 1) + 1, 2 * l + 1))
    for m in range(-l, l + 1):
        for q in (-1, 0, 1):
            transition[q + 1, m + q + l + 1, m + l] = gaunt(l + 1, m + q, 1, l, m)
    t = np.kron(transition, np.eye(2))
    ls, core = np.linalg.eigh(_soc_matrix(1.0, l=l))
    return np.array(
        [np.sum(abs(t @ core[:, mask]) ** 2) / 3 for mask in (ls > 0, ls < 0)]
    )


def l_absorption(model, energy_eV, fwhm_eV, edge):
    """Isotropic L3 or L2 white line per eV in local radial units.

    Input energy is relative to the bare core transition into the center of
    the 5d band, with no core binding energy or experimental shift included.
    The uniform band's projected Green function is exact for infinite bath
    size. The core-hole attraction and 4f repulsion act only on the *local*
    5d projection and are summed to all orders in charge space.
    """
    grid = np.asarray(energy_eV)
    if (
        grid.ndim != 1
        or not grid.size
        or not np.isrealobj(grid)
        or not np.isfinite(grid).all()
    ):
        raise ValueError("expected a finite real energy vector")
    if (
        not np.isscalar(fwhm_eV)
        or not np.isrealobj(fwhm_eV)
        or not np.isfinite(fwhm_eV)
        or fwhm_eV <= 0
    ):
        raise ValueError("expected positive finite lifetime FWHM")
    if edge not in ("L3", "L2"):
        raise ValueError("only L3 and L2 are supported")
    eg, g = _ground(model)
    levels, basis = np.linalg.eigh(charge_ladder(model, "L"))
    source = basis.conj().T @ g
    interaction = model.u_fd * np.arange(NF + 1) - model.u_dc
    v = basis.conj().T @ (interaction[:, None] * basis)
    width = model.d_width
    out = np.empty(grid.size)
    diag = np.arange(len(g))
    for first in range(0, len(grid), 256):
        sl = slice(first, first + 256)
        z = grid[sl, None] + eg - levels + 0.5j * fwhm_eV
        g0 = np.log1p(width / (z - width / 2)) / width
        inverse = np.broadcast_to(-v.astype(complex), (*z.shape, len(g))).copy()
        inverse[:, diag, diag] += 1 / g0
        state = np.linalg.solve(inverse, np.broadcast_to(source, z.shape)[..., None])[
            ..., 0
        ]
        out[sl] = -(state @ source.conj()).imag / np.pi
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ArithmeticError("invalid retarded absorption")
    return _isotropic_edges(1)[int(edge == "L2")] * out


def m_sticks(model, split_eV):
    """M5, M4 stick energies and signed amplitudes in isotropic radial units.

    Rows label orthogonal core branches. Columns are common eigenstates
    of the M charge sector. The total intensity sums *squares* of the
    returned amplitudes. Absolute line energies are outside this model.
    """
    if (
        not np.isscalar(split_eV)
        or not np.isrealobj(split_eV)
        or not np.isfinite(split_eV)
        or split_eV <= 0
    ):
        raise ValueError("expected positive finite 3d splitting")
    eg, g = _ground(model)
    levels, vectors = np.linalg.eigh(charge_ladder(model, "M"))
    # Projection onto configurations with the selected 4f flavor empty.
    source = g[:-1] * np.sqrt(1 - np.arange(NF) / NF)
    amplitudes = vectors.conj().T @ source
    return (
        levels - eg + np.array([[0.0], [split_eV]]),
        np.sqrt(_isotropic_edges(2))[:, None] * amplitudes,
    )
