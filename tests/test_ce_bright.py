"""Independent doubled response, optical strength and CT classification checks."""

from copy import copy

import numpy as np
import pytest
from scipy.linalg import block_diag, sqrtm

from docs.branch_physics import ce_bright, ce_environment

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf, tdscf


@pytest.fixture(scope="module")
def water():
    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="6-31g*", verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis="weigend").run(conv_tol=1e-12)
        yield mf


def _doubled(mf, field):
    occ, vir = mf.mo_coeff[:, mf.mo_occ > 0], mf.mo_coeff[:, mf.mo_occ == 0]
    no, nv = occ.shape[1], vir.shape[1]
    n = no * nv
    vind, _ = tdscf.rhf.gen_tdhf_operation(mf)
    tdhf = vind(np.eye(2 * n)).T
    gaps = (mf.mo_energy[no:] - mf.mo_energy[:no, None]).ravel()
    ip = block_diag(np.diag(gaps), -np.diag(gaps))
    direct = 2 * ao2mo.general(
        mf.with_df.get_eri(), (occ, vir, occ, vir), compact=False
    ).reshape(n, n)
    ef = (occ.T @ field @ vir).reshape(len(field), n)
    bath = -2 * ef.T @ ef

    def interaction(j):
        return np.block([[j, j], [-j, -j]])

    return dict(
        independent=ip,
        rpa=ip + interaction(direct + bath),
        tdhf=tdhf + interaction(bath),
    )


@pytest.mark.parametrize("use_bath", [False, True])
def test_full_mode_strength_and_ct_character(water, use_bath):
    mf = copy(water)
    rng = np.random.default_rng(405)
    n = mf.mol.nao
    field = rng.normal(size=(3, n, n)) if use_bath else np.zeros((1, n, n))
    field = 0.002 * (field + field.transpose(0, 2, 1))
    if use_bath:
        mf.ce_fixed_bath = True
    occ, vir = mf.mo_coeff[:, mf.mo_occ > 0], mf.mo_coeff[:, mf.mo_occ == 0]
    no, nv = occ.shape[1], vir.shape[1]
    active = vir @ np.linalg.qr(rng.normal(size=(nv, 12)))[0]
    result = ce_bright.evaluate(
        mf, active, lib.pack_tril(field) if use_bath else None, nroots=no * nv
    )
    mask = [
        i
        for i, (_, symbol, nl, _) in enumerate(mf.mol.ao_labels(fmt=False))
        if symbol == "O" and nl.endswith("p")
    ]
    hole = sqrtm(mf.get_ovlp())[mask] @ occ
    to_f = vir.T @ mf.get_ovlp() @ active[:, :7]
    for method, h in _doubled(mf, field).items():
        values, states = np.linalg.eig(h)
        assert max(abs(values.imag)) < 1e-10
        order = np.argsort(values.real)[no * nv :]
        e = values[order].real
        x, y = np.split(states[:, order].real, 2)
        xy = []
        ct = []
        for a, b in zip(x.T, y.T, strict=True):
            scale = np.sqrt(0.5 / (a @ a - b @ b))
            xy.append(((a * scale).reshape(no, nv), (b * scale).reshape(no, nv)))
            mode = (a + b).reshape(no, nv)
            ct.append(
                np.linalg.norm(hole @ mode @ to_f) ** 2 / np.linalg.norm(mode) ** 2
            )
        ref = mf.TDHF()
        mu = ref.transition_dipole(xy=xy)
        tensor = 2 * np.einsum("i,ia,ib->iab", e, mu, mu)
        strength = ref.oscillator_strength(e=e, xy=xy)
        predicted = result[method]
        lines = predicted["lines"]
        assert len(lines) == len(e)
        for key, want in [
            ("energy_Ha", e),
            ("oscillator_strength", strength),
            ("f_tensor", tensor),
            ("oxygen_p_to_4f", ct),
            ("cumulative_f", np.cumsum(strength)),
        ]:
            np.testing.assert_allclose([r[key] for r in lines], want, atol=2e-9, rtol=0)
        assert predicted["all_mode_f"] == pytest.approx(sum(strength), abs=1e-10, rel=0)
        assert predicted["low_mode_f"] == pytest.approx(sum(strength), abs=1e-10, rel=0)
        assert lines[0]["oxygen_p_to_ce_f"] is None


def test_ct_brightness_and_multiplet_covariance():
    # First mode dark, next pair exactly degenerate, fourth bright but 5d.
    w = np.array([0.3, 0.35, 0.35, 0.4])
    p = np.eye(12)[:, [0, 1, 2, 7]]
    probe = np.zeros((3, 12))
    probe[:, [1, 2, 7]] = np.array([[0.1, 0.2, 1.0], [0.2, 0.1, 0.6], [0, 0.3, -0.2]])
    projection = (np.eye(1), np.eye(12), np.eye(12)[:, :7])
    result = ce_bright._lines(w, p, probe, projection, 5.0)
    assert result["first_ct"]["first_root"] == 1
    assert result["first_bright_ct"]["first_root"] == 2
    assert result["strongest_ct"]["multiplicity"] == 2
    assert result["ct_strength"] == result["lines"][1]["oscillator_strength"]
    assert result["lines"][2]["oxygen_p_to_5d"] == 1
    assert result["lines"][2]["oxygen_p_to_ce_f"] == 0
    assert result["lines"][1]["f_tensor"][0][1] != 0
    p[:, 1:3] = p[:, 1:3] @ np.array([[0.6, -0.8], [0.8, 0.6]])
    rotated = ce_bright._lines(w, p, probe, projection, 5.0)
    for a, b in zip(result["lines"], rotated["lines"], strict=True):
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-14, rtol=0)
    assert ce_bright._count(w, 2, len(w)) == 3
    with pytest.raises(ValueError, match="multiplet"):
        ce_bright._count(w[:3], 2, len(w))
    masked = ce_bright._lines(w, p, np.zeros_like(probe), projection, 0.0)
    assert masked["first_bright_ct"] is None and masked["ct_centroid_eV"] is None


def test_spherical_species_and_rejections(water):
    mol = ce_environment.molecule(
        np.array(
            [[x, y, z] for x in (-3.0, 3.0) for y in (-3.0, 3.0) for z in (-3.0, 3.0)]
        )
    )
    for species, ell in [("Ce", 3), ("O", 1)]:
        labels = mol.ao_labels(fmt=False)
        want = [
            atom == species and nl.endswith("spdf"[ell]) for _, atom, nl, _ in labels
        ]
        assert any(want)
        np.testing.assert_array_equal(ce_bright._mask(mol, species, ell), want)
    active = water.mo_coeff[:, 5:17]
    with pytest.raises(ValueError, match="transported"):
        ce_bright.evaluate(water, active[:, :11])
    with pytest.raises(ValueError, match="reference bath"):
        ce_bright.evaluate(water, active, np.zeros((1, 5)))
    with pytest.raises(ValueError, match="nroots"):
        ce_bright.evaluate(water, active, nroots=0)
    with pytest.raises(ArithmeticError, match="unstable"):
        ce_bright._modes(-np.eye(2), np.eye(2), 2)


def test_first_bright_callback_and_same_state_energy(water):
    calls = []

    def callback(mf, occ, vir, p):
        assert mf is water
        calls.append((occ, vir, p))
        return {"status": "recorded"}

    active = water.mo_coeff[:, 5:17]
    result = ce_bright.evaluate(water, active, nroots=65, on_bright=callback)
    assert len(calls) == 1
    assert result["state_specific"] == {"status": "recorded"}
    assert result["state_specific_s"] > 0
    line = result["tdhf"]["first_bright_ct"]
    occ, vir, p = calls[0]
    assert p.shape == (5, 13)
    xyz = np.einsum(
        "xia,ia->x", occ.T @ water.mol.intor_symmetric("int1e_r", comp=3) @ vir, p
    )
    np.testing.assert_allclose(
        line["f_tensor"], 4 * line["energy_Ha"] * np.outer(xyz, xyz), atol=1e-13, rtol=0
    )
    eri = ao2mo.kernel(water.with_df.get_eri(), water.mo_coeff, compact=False).reshape(
        (water.mol.nao,) * 4
    )
    ph = eri[:5, 5:, :5, 5:]
    d = line["decomposition_Ha"]
    assert d["J"] == pytest.approx(
        4 * np.einsum("ia,jb,iajb", p, p, ph), abs=1e-12, rel=0
    )
    assert d["K"] == pytest.approx(
        -np.einsum("ia,jb,ijab", p, p, eri[:5, :5, 5:, 5:]), abs=1e-12, rel=0
    )
    assert d["L"] == pytest.approx(-np.einsum("ia,jb,ibja", p, p, ph), abs=1e-12, rel=0)
    assert d["total"] == pytest.approx(line["energy_Ha"], abs=1e-12, rel=0)
    assert d["bath"] == 0
    for test, status in [(None, "no_bright_ct"), ({"multiplicity": 2}, "degenerate")]:
        report, elapsed = ce_bright._specific(water, occ, vir, test, None, callback)
        assert report["status"] == status and elapsed == 0
    assert len(calls) == 1
