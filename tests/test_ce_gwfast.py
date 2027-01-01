"""Signed cell integrals, mixed radial orders and doubled RPA for fused GW."""

import numpy as np
import pytest

from atomx.methods import closed_core_gw as gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.numerics.bspline import convol
from docs.branch_physics import ce_gwfast


@pytest.mark.parametrize(
    "rank,ns,ks,first,balanced",
    [
        (0, 32, 7, 7, False),
        (2, 32, 7, 7, False),
        (5, 32, 7, 7, False),
        (17, 100, 9, 1, False),
        (17, 100, 9, 1, True),
    ],
)
def test_pair_density_metric_and_modes(rank, ns, ks, first, balanced, monkeypatch):
    solver = DFSolver(
        Z=4, subshells=[Subshell(1, -1, 2.0)], ns=ns, ks=ks, kinetic_balance=balanced
    )
    data = solver.bsp_data
    cache = gw.ConvolCache(data)
    rng = np.random.default_rng(502 + rank)

    def channel(size):
        def orbitals(n):
            a = rng.normal(size=(data["ns"], n))
            a[:first] = 0
            a[data["nsp"] :] = 0
            b = rng.normal(size=(data["ns"], n))
            b[:first] = 0
            b[data["nsq"] :] = 0
            return a, b

        return gw._Channels(
            tuple(x[:, 0] for x in orbitals(1)),
            tuple(range(size)),
            rng.normal(size=size),
            orbitals(size),
        )

    holes = [channel(3), channel(2)]
    ext = [channel(4)]
    matrix, cross = ce_gwfast._blocks(cache, rank, holes, ext)

    if rank == 17:
        # Retain all near-origin splines except the endpoint. Exercise the
        # independent near-cell strip and distant moment contraction, even
        # if the default crossover in the scalar reference changes.
        assert (data["ksp"], data["ksq"]) == (ks - int(balanced), ks)
        monkeypatch.setattr(convol, "SEMISEPARABLE_DIRECT_NS", ns)

        def reject_dense_bank(*args, **kwargs):
            pytest.fail("scalar oracle reused the fused four-index radial bank")

        monkeypatch.setattr(cache, "get_rkb", reject_dense_bank)

    def rows(items):
        return [
            (h.anchor, p, w)
            for h in items
            for p, w in zip(
                zip(*[col.T for col in h.columns], strict=True), h.angular, strict=True
            )
        ]

    right = rows(holes)
    expected = np.array(
        [
            [
                a * b * convol.compute_slater_rk_cell(*i, *p, *j, *q, data, rank, cache)
                for j, q, b in right
            ]
            for i, p, a in rows(holes + ext)
        ]
    )
    np.testing.assert_allclose(
        np.vstack((matrix, cross)), expected, rtol=1e-11, atol=1e-11
    )
    gap = np.linspace(0.1, 2, 5)
    omega, modes = ce_gwfast._screen(matrix.copy(), gap)
    a = np.diag(gap) + matrix
    vals = np.linalg.eigvals(np.block([[a, matrix], [-matrix, -a]]))
    np.testing.assert_allclose(omega, np.sort(vals)[5:], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        (modes * omega) @ modes.T, np.diag(gap), rtol=0, atol=1e-12
    )
    with pytest.raises(ArithmeticError, match="unstable"):
        ce_gwfast._screen(-2 * np.eye(5), gap)


def test_space_guard():
    for n in (50.0, True, 42, 121):
        with pytest.raises(ValueError):
            ce_gwfast.solve(n)
