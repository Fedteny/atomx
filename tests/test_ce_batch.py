"""Independent non-collinear checks of the shared D2 attachment update."""

import numpy as np
import pytest

from docs.branch_physics import ce_batch as batch
from docs.branch_physics import ce_modes, ce_relax

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf


@pytest.fixture(scope="module")
def system():
    # Nonequivalent axes, four general sites and a complete closed shell.
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    pts = (signs * [0.88, 0.91, 0.96]) @ ce_modes._AXES
    with lib.with_omp_threads(1):
        mol = gto.M(atom=[("He", r) for r in pts], basis="def2-svp", verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis="weigend").run(conv_tol=1e-12)
        mf.ce_fixed_bath = True
        m, labels, _ = ce_modes.canonical(mf)
        active = mf.mo_coeff[:, mf.mo_occ == 0][:, :12]
        # Invariant charge couplings in AO pair coordinates.
        s = m.get_ovlp() @ m.mo_coeff
        u = np.random.default_rng(3).normal(size=(3, len(labels), len(labels)))
        u = (u + u.transpose(0, 2, 1)) * (labels[:, None] == labels) * 0.001
        bath = lib.pack_tril(s @ u @ s.T)
        fast = batch._Batch(mf, active, bath)
        yield mf, active, bath, m, fast


def _partner(x, labels):
    u = batch._gauges()[labels]
    return (x[:, None, None] * u).transpose(1, 0, 2).reshape(-1, 2)


def _lift(x, labels):
    u = batch._gauges()[labels]
    pair = u[:, None] @ u.conj().transpose(0, 2, 1)
    n = len(labels)
    return (x[:, :, None, None] * pair).transpose(2, 0, 3, 1).reshape(2 * n, 2 * n)


def test_shared_fields_against_eri(system):
    _, _, bath, mf, fast = system
    c = mf.mo_coeff
    f = c.T @ lib.unpack_tril(bath) @ c
    n = len(c)
    eri = ao2mo.restore(1, mf.with_df.ao2mo(c), n)
    x = np.random.default_rng(1).normal(size=(3, n, n))
    x = x + x.transpose(0, 2, 1)
    g, b, e = fast.field(x)
    for k, d in enumerate(x):
        full = _lift(d, fast.labels).reshape(2, n, 2, n)
        assert np.linalg.norm(full[0, :, 1, :].imag) > 1
        charge = np.trace(full, axis1=0, axis2=2).real
        j = np.einsum("pqrs,rs->pq", eri, charge)
        ex = np.einsum("prsq,arbs->apbq", eri, full).reshape(2 * n, 2 * n)
        np.testing.assert_allclose(
            _lift(g[k], fast.labels), np.kron(np.eye(2), j) - ex, atol=2e-12, rtol=0
        )
        dipole = np.einsum("tpq,pq->t", f, charge)
        expected = -np.einsum("t,tpq->pq", dipole, f)
        np.testing.assert_allclose(b[k], expected, atol=1e-13, rtol=0)
        assert e[k] == pytest.approx(-0.5 * dipole @ dipole, abs=1e-14)
    assert sum(fast.report["sector_sizes"]) == n * (n + 1) // 2
    with pytest.raises(ValueError, match="symmetric"):
        fast.field(x + np.triu(np.ones_like(x)))


def test_independent_diis_and_kramers_rotation(system):
    _, active, bath, m, fast = system
    rng = np.random.default_rng(642)
    vs = rng.normal(size=(3, len(fast.labels)))
    vs[:, : fast.nocc] = 0
    vs[0] = 0
    vs[0, fast.nocc] = 1
    vs /= np.linalg.norm(vs, axis=1)[:, None]
    rows = batch._solve(fast, vs)
    frame = ce_relax._Frame(m, active, bath)
    for x, report in zip(vs, rows, strict=True):
        pair = _partner(x, fast.labels)
        q = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
        scalar = batch._vector(pair @ q, fast.labels, fast.nocc)
        assert abs(x @ scalar) == pytest.approx(1.0, abs=1e-12)
        change, reference = ce_relax._solve(frame, pair @ q)
        assert report["relaxation_Ha"] == pytest.approx(change, abs=1e-11, rel=0)
        assert report["gradient_Ha"] < 1e-7
        for key in (
            "core_change",
            "gap_Ha",
            "frozen_Ha",
            "relaxed_bath_Ha",
            "exclusion",
        ):
            assert report[key] == pytest.approx(reference[key], abs=1e-10, rel=0)
    assert fast.report["cycles_batch_sizes"] == [
        sum(row["cycles"] > j for row in rows)
        for j in range(max(r["cycles"] for r in rows))
    ]


def test_reject_noninvariant_inputs(system):
    mf, active, bath, _, fast = system
    n = len(fast.labels)
    v = np.zeros(n)
    v[fast.nocc : fast.nocc + 2] = 2**-0.5
    wrong = np.kron(np.eye(2), v[:, None])
    with pytest.raises(ValueError, match="D2"):
        batch._vector(wrong, fast.labels, fast.nocc)
    mixed = bath.copy()
    mixed[0, 0] += 0.1
    with pytest.raises(ValueError, match="polarization"):
        batch._Batch(mf, active, mixed)
    partial = mf.copy()
    partial.mo_coeff = mf.mo_coeff[:, :-1]
    partial.mo_energy = mf.mo_energy[:-1]
    partial.mo_occ = mf.mo_occ[:-1]
    with pytest.raises(ValueError, match="complete"):
        batch._Batch(partial, active, bath)


def test_three_transported_pairs_match_full_spinor_api(system):
    from scipy.linalg import block_diag

    from atomx.numerics.bspline.basis import prepare_bspline_data
    from atomx.numerics.bspline.knots import make_knots
    from docs.branch_physics import ce, ce_project

    mf, _, bath, m, fast = system
    gas = mf.copy()
    del gas.ce_fixed_bath
    active = m.mo_coeff[:, m.mo_occ == 0][:, :12]
    labels = fast.labels[fast.nocc : fast.nocc + 12]
    # An explicitly invariant Hamiltonian with signed f/d mixing. Start
    # with twelve real orbitals and then generate both partners of each.
    rng = np.random.default_rng(21)
    a = rng.normal(size=(12, 12))
    x = np.diag(np.arange(12) * 0.02) + 0.001 * (a + a.T)
    hspin = _lift(x, labels)
    bsp = prepare_bspline_data(make_knots(20, 5, 0.01, 15), 20, 5)
    orbs = {
        k: (np.full(20, s), np.zeros(20))
        for k, s in zip(ce.KEYS, [-1, 1, -1, 1], strict=True)
    }
    signs = np.repeat(ce_project._native(orbs, bsp)[-1], [6, 8, 4, 6])
    t = (
        np.vstack(
            [
                block_diag(f, d)
                for f, d in zip(
                    gto.mole.sph2spinor_l(3), gto.mole.sph2spinor_l(2), strict=True
                )
            ]
        )
        * signs
    )
    h = t.conj().T @ hspin @ t
    reference, ref = ce_relax.shifts(gas, mf, active, active, orbs, bsp, h, bath=bath)
    actual, report = batch.shifts(gas, mf, active, active, orbs, bsp, h, bath=bath)
    assert np.linalg.norm(reference) > 1e-7
    np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=0)
    for key in ("cluster", "gas"):
        assert len(report[key]) == 3 and report["batch"][key]["field_s"] > 0
        for a, b in zip(report[key], ref[key], strict=True):
            assert a["relaxation_Ha"] == pytest.approx(
                b["relaxation_Ha"], abs=1e-11, rel=0
            )
            assert a["gradient_Ha"] < 1e-7
