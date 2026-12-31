"""LQSGW and singlet optical response with a moving projected dipole.

Changes of the occupied projector feed the Gamma dielectric limit on
every unmixed step and the optical source at the final fixed point.
Use a compatible set of links from optical_connection.build. All
matrices and the residual tolerance use Hartree atomic units.
"""

from dataclasses import replace

import numpy as np
from scipy import linalg as la

from atomx.methods import periodic_gw as gw


def connected(model, h, links):
    """Express the moving interband length in the original orbital gauge."""
    if links is None:
        return model
    if h.shape != model.vxc.shape:
        raise ValueError("mismatched band spaces")
    gw._check_herm(h, "Hamiltonian")
    e, u = np.linalg.eigh(h)
    o = model.nocc
    if e[:, o].min() <= e[:, o - 1].max():
        raise ValueError("gap closed")
    d = links.dipole(model, u)
    if d.shape != model.dipole.shape or not np.isfinite(d).all():
        raise ValueError("invalid transported length")
    gw._check_herm(np.moveaxis(d, -1, 0), "transported length")
    ks = np.einsum("kai,kijx,kbj->kabx", u, d, u.conj(), optimize=True)
    return replace(model, dipole=ks)


def optical(model, h, *, links, bse=True, max_bytes=2**31):
    """Evaluate the optical source and static singlet kernel in one gauge."""
    return gw.optical(connected(model, h, links), h, bse=bse, max_bytes=max_bytes)


def update(model, h, *, links, nodes=32, batch=True):
    """Evaluate the full matrix map with its trial-specific optical head."""
    return gw.update(connected(model, h, links), h, nodes=nodes, batch=batch)


def solve(
    model,
    *,
    links,
    nodes=32,
    tol=1e-8,
    maxiter=80,
    mix=0.65,
    batch=True,
    history_size=6,
):
    """Mix in the KS gauge. Re-evaluate the connection before every update."""
    if links is None:
        return gw.solve(
            model,
            nodes=nodes,
            tol=tol,
            maxiter=maxiter,
            mix=mix,
            batch=batch,
            history_size=history_size,
        )
    if (
        not (0 < mix <= 1 and 0 < tol < 1)
        or type(history_size) is not int
        or history_size < 1
        or type(maxiter) is not int
        or maxiter < 1
    ):
        raise ValueError("invalid mixing or iteration controls")
    h = model.energies[:, :, None] * np.eye(model.energies.shape[-1])
    history, trials, residuals = [], [], []
    for _ in range(maxiter):
        step = update(model, h, links=links, nodes=nodes, batch=batch)
        delta = step.h - h
        err = float(np.max(la.norm(delta, axis=(1, 2))))
        history.append(err)
        if err < tol:
            return gw.FixedPoint(h, step, tuple(history))
        trials.append(h + mix * delta)
        residuals.append(np.ascontiguousarray(delta, dtype=complex).view(float).ravel())
        if len(trials) > history_size:
            del trials[0], residuals[0]
        h = trials[-1]
        if len(trials) > 1:
            basis = np.stack(residuals[:-1]) - residuals[-1]
            x = la.lstsq(basis.T, -residuals[-1], lapack_driver="gelsy")[0]
            h = gw._herm(h + np.tensordot(x, np.stack(trials[:-1]) - h, axes=1))
    raise ArithmeticError(f"unconverged connected LQSGW fixed point {history[-3:]}")
