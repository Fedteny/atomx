"""All exterior pairs, occupied factor orientation and audit gates."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from docs.branch_physics import (
    ce_aimp,
    ce_environment,
    ce_interion,
    ce_lanes,
    ce_outer,
)


def test_occupied_blocks():
    rng = np.random.default_rng(1839)
    n = [5, 3, 6, 4]
    aux = [1, 4, 2, 5]
    occ = [
        np.linalg.qr(rng.normal(size=(r, m)))[0]
        for r, m in zip(n, [2, 0, 3, 1], strict=True)
    ]
    factors = {}
    offsets = np.r_[0, np.cumsum(n)]
    parts = [slice(offsets[i], offsets[i + 1]) for i in range(4)]
    full = np.zeros((sum(n), sum(aux), sum(n)))
    u = np.r_[0, np.cumsum(aux)]
    p = np.zeros((sum(n), sum(n)))
    for a, ia in enumerate(parts):
        p[ia, ia] = occ[a] @ occ[a].T
        for b, ib in enumerate(parts[: a + 1]):
            z = rng.normal(size=(n[a], aux[a ^ b], n[b]))
            if a == b:
                z += z.transpose(2, 1, 0)
            f = slice(u[a ^ b], u[(a ^ b) + 1])
            full[ia, f, ib] = factors[a, b] = z
            full[ib, f, ia] = factors[b, a] = z.transpose(2, 1, 0)
    truth = 2 * np.einsum("ipj,kpl,kl->ij", full, full, p) - np.einsum(
        "ipk,jpl,kl->ij", full, full, p
    )
    with ThreadPoolExecutor(2) as pool:
        op = SimpleNamespace(blocks=factors, pool=pool)
        for z, sl in zip(ce_lanes.jk_blocks(op, occ), parts, strict=True):
            np.testing.assert_allclose(z, truth[sl, sl], rtol=0, atol=2e-13)


def test_direct_and_counts():
    pytest.importorskip("pyscf")
    from pyscf import lib

    shape, _ = ce_outer.structure("common")
    for n in (8, 32, 64):
        jobs = ce_lanes.tiles(ce_aimp.centers(shape, n))
        for x in (True, False):
            assert sum((hi - lo) * w for i, lo, hi, w, t in jobs if t == x) == n**2
            assert max(hi - lo for i, lo, hi, w, t in jobs if t == x) <= 8
    m = ce_environment.molecule(shape[4][:8], oxygen_basis="sto-3g")
    with lib.with_omp_threads(1):
        old, enuc, _ = ce_interion.field(m, shape, "cc-pvdz", 8, 1, reduce=False)
        new, n, info = ce_lanes.field(m, shape, "cc-pvdz", 8, 2)
    np.testing.assert_allclose(new, old, atol=2e-10, rtol=0)
    assert enuc == n and info["electrons"] == pytest.approx(80)


def test_symmetric_site_perturbation_is_not_invariant():
    pytest.importorskip("pyscf")
    shape, _ = ce_outer.structure("common")
    xyz = ce_aimp.centers(shape, 8)
    o, p, *_ = ce_interion.exterior(shape, "cc-pvdz", xyz)
    p[0, 0] += 0.01
    with pytest.raises(ValueError, match="breaks D2"):
        ce_lanes.direct(o, o, p, xyz, 1)
