"""Real-metric, force and same-Hamiltonian checks for releasing exterior O."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from docs.branch_physics import ce_aimp, ce_ground, ce_outer
from docs.branch_physics import ce_mutual as m
from docs.branch_physics import ce_mutual_checks as checks


def test_frozen_span_complement_is_gauge_independent():
    rng = np.random.default_rng(27)
    t = rng.normal(size=(11, 11))
    s = np.eye(11) + t.T @ t
    c = np.linalg.inv(np.linalg.cholesky(s).T)
    fixed = c @ np.linalg.qr(t)[0][:, :4]
    rot = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    for f in (fixed, fixed @ rot, fixed[:, :0]):
        y = m.complement(c, s, f)
        np.testing.assert_allclose(y.T @ s @ f, 0, atol=1e-13)
        np.testing.assert_allclose(
            y @ y.T, np.linalg.inv(s) - f @ f.T, atol=1e-13, rtol=0
        )
    with pytest.raises(ValueError, match="occupied basis"):
        m.complement(c, s, 2 * fixed)


def test_bath_ao_derivative_includes_off_diagonal_charge():
    pytest.importorskip("pyscf")
    rng = np.random.default_rng(11)
    x = rng.normal(size=(5, 5))
    a = np.eye(5) + x.T @ x
    l = np.linalg.cholesky(a)
    h = rng.normal(size=(5, 3, 3))
    h = (h + h.transpose(0, 2, 1)) * 0.5
    source = rng.normal(size=5)
    i, j = np.tril_indices(3)
    env = SimpleNamespace(
        u=np.linalg.solve(l, source), bath=np.linalg.solve(l, h[:, i, j])
    )
    y = np.array([1.0, -2.0, 3.0]) / np.sqrt(14)
    d = 2 * np.outer(y, y)
    direction = np.array([[0.0, 1.0, -2.0], [1.0, 0.0, 3.0], [-2.0, 3.0, 0.0]])

    def exact(dm):
        b = source + np.einsum("aij,ij->a", h, dm)
        return -0.5 * b @ np.linalg.solve(a, b)

    e, v = m.induced(env, d)
    assert e == pytest.approx(exact(d), abs=1e-13)
    delta = 1.0e-4 * direction
    assert 2 * np.sum(v * delta) == pytest.approx(
        exact(d + delta) - exact(d - delta), abs=1e-13
    )


def test_relaxed_energy_and_clamp_gradient_against_independent_rhf():
    """Deliberately freeze a rotated HOMO in a small unsymmetrical molecule."""
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    with lib.with_omp_threads(1), ThreadPoolExecutor(1) as pool:
        mol = gto.M(atom="O 0 0 0; H 0 0 1; H .93 -.2 -.25", basis="sto-3g", verbose=0)
        ref = scf.RHF(mol).density_fit()
        ref.chkfile = None
        ref.conv_tol = 1.0e-13
        ref.kernel()
        assert ref.converged
        n = mol.nelectron // 2
        fixed = 0.8 * ref.mo_coeff[:, n - 1 : n] + 0.6 * ref.mo_coeff[:, n : n + 1]
        # No field here. PySCF and the independent AO audit must give the same J,K.
        zeros = np.zeros((1, mol.nao * (mol.nao + 1) // 2))
        env = SimpleNamespace(
            a=np.eye(1),
            const=np.zeros(1),
            u=np.zeros(1),
            field=zeros,
            bath=zeros,
            h=ref.get_hcore(),
            nuc=ref.energy_nuc(),
        )
        op = SimpleNamespace(
            c=ref.mo_coeff, pool=pool, scalar=lambda dm, ne: ref.get_veff(dm=dm)
        )
        frozen, r = m.constrained(ref, op, env, ref.make_rdm1(), fixed)
        relaxed, q = m.constrained(ref, op, env, frozen.make_rdm1(), fixed[:, :0])
        assert r["retained_gradient_Ha"] < 1e-10 and r["frozen_gradient_Ha"] > 0.1
        assert q["initial_Ha"] == pytest.approx(frozen.e_tot, abs=1e-10)
        assert relaxed.e_tot == pytest.approx(ref.e_tot, abs=1e-10)
        assert relaxed.e_tot < frozen.e_tot - 1.0e-3
        # Under a real orbital rotation the full energy derivative is twice
        # the native RHF occupied-virtual gradient reported by this solver.
        c = frozen.mo_coeff
        direction = c[:, n:] @ (c[:, n:].T @ frozen.get_fock() @ fixed)
        direction /= np.sqrt((direction.T @ ref.get_ovlp() @ direction).item())

        def energy(step):
            y = np.cos(step) * fixed + np.sin(step) * direction
            return ref.energy_tot(dm=2 * (c[:, 1:n] @ c[:, 1:n].T + y @ y.T))

        t = 2.0e-5
        assert (energy(t) - energy(-t)) / (2 * t) == pytest.approx(
            2 * r["frozen_gradient_Ha"], abs=1e-8
        )


def test_reduced_ewald_and_exact_site_bookkeeping():
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        shape, _ = ce_outer.structure("film")
        outer = ce_aimp.centers(shape, 8)
        labels, coords = m.boundary(shape, outer)
        assert labels.count("Y") == 12 and labels.count("Al") == 14
        assert len(np.unique(coords, axis=0)) == 26
        mol = m._molecule(shape, outer, "sto-3g", "sto-3g", False)
        ghost = m._molecule(shape, outer, "sto-3g", "sto-3g", True)
        m._validate_counterpoise(mol, ghost)
        assert mol.nelectron == 186 and ghost.nelectron == 26
        full, n1 = m._static(mol, shape, outer, None)
        reduced, n2 = m._static(mol, shape, outer, ce_ground._basis(mol))
        assert n1 == n2
        np.testing.assert_allclose(full, reduced, rtol=0, atol=1.0e-10)
        bath = m._bath(mol, shape, outer)
        assert bath.a.shape == (456, 456)
        assert (
            np.min(np.linalg.norm(bath.points[:, None, :] - mol.atom_coords(), axis=2))
            > 1
        )


def _archive():
    return json.loads(Path(m.__file__).with_suffix(".json").read_bytes())


def test_same_inputs_and_replay():
    report = _archive()
    assert checks.compare(report["rows"]) == report["summary"]
    for key, digest in report["source"]["sha256"].items():
        assert checks.ce_structure.sha(ce_outer.ROOT / key) == digest
    row = report["rows"][0]
    a = row["ground"]["free"]
    a["retained_gradient_Ha"] = 1e-8
    with pytest.raises(ValueError, match="stationary"):
        checks.compare(report["rows"])
    row = _archive()["rows"][0]
    row["variants"]["free"]["bands"]["oscillator_strength"][1] *= -1
    with pytest.raises(ValueError, match="bright groups"):
        checks.compare([row, *report["rows"][1:]])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Retrospective EFG/film two-band gate remains open in CeO16",
)
def test_joint_bands_within_one_percent_per_specimen_and_basis():
    assert all(
        max(abs(x) for x in row["variants"]["free"]["score"]["relative"]) <= 0.01
        for row in _archive()["rows"]
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Bare discrete E1 lies below both area estimates on the reference film",
)
def test_joint_film_ratio_bracketed_by_measured_backgrounds():
    summary = _archive()["summary"]
    lo, hi = sorted(summary["film_area"].values())
    assert all(
        lo <= v["free"]["film"]["ratio"] <= hi for v in summary["predictions"].values()
    )
