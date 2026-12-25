"""Gates for the SQLite data layer (:mod:`atomx.data.db`).

The DB is the single source of truth for tabulated physical data;
these tests anchor structural invariants and spot values (parsed
independently here from the QEDMOD v7 Fortran literals), and prove the
DB file actually exists and carries provenance.  The full round-trip
against the sources lives in ``scripts_tmp/build_data_db.py --check``
(kept out of the unit suite: it requires the QEDMOD checkout).
"""

import pytest

from atomx.data import db


def test_db_file_exists_and_has_schema_version():
    assert db.db_path().is_file()
    assert db.schema_version() >= 1


def test_fse_table_shape_and_spot_values():
    pnt = db.load_dict_table("FSE_PNT")
    fns = db.load_dict_table("FSE_FNS")
    assert len(pnt) == 1313
    assert len(fns) == 605
    zs = {k[0] for k in pnt}
    assert min(zs) == 3 and max(zs) == 120
    kappas = {k[1] for k in pnt}
    assert kappas == {-3, -2, -1, 1, 2}
    # Spot anchors parsed from fse_dat.f literals (independent re-read).
    assert pnt[(3, -1, 1, 1)] == pytest.approx(7.5044932215)
    assert fns[(10, -1, 1, 1)] == pytest.approx(-0.0000332422)
    # Holes (|Func| <= 1e-16 in the source) are dropped, never stored
    # as zeros — every stored value is nonzero.
    assert all(v != 0.0 for v in pnt.values())
    assert all(v != 0.0 for v in fns.values())
    meta = db.dataset_meta("fse")
    assert meta["n_entries"] == 1313 + 605
    assert meta["source_hash"] and "fse_dat.f" in meta["source_path"]


def test_wk_coeff_shape_and_spot_values():
    coeffs = db.load_wk_coeffs()
    P, Q, F, A, S = (coeffs[k] for k in ("P", "Q", "F", "A", "S"))
    assert len(P) == 36 and len(Q) == 16
    assert len(F) == 15 and all(len(r) == 5 for r in F)
    assert len(A) == 4 and all(len(m) == 8 and len(n) == 4 for m in A for n in m)
    assert len(S) == 4 and all(len(r) == 4 for r in S)
    # Spot anchors parsed from wk.f literals.
    assert P[0] == pytest.approx(2.094001968517539e-02)
    assert P[5] == pytest.approx(-1.324099530525646)
    assert Q[0] == pytest.approx(2.09400223235e-02)
    assert F[4][0] == pytest.approx(0.3812769)
    assert A[0][0][0] == pytest.approx(2.9675)
    assert S[0][0] == 1 and S[3][0] == -13
    # Literal-source overwrite quirk preserved (see wk_coeffs shim).
    assert F[12][0] == pytest.approx(2.0e-7)
    assert all(v == 0.0 for v in F[12][1:])
    meta = db.dataset_meta("wk_coeff")
    assert meta["n_entries"] == 271
    assert "wk.f" in meta["source_path"]


def test_mohr_se_shape_and_spot_values():
    d = db.load_mohr_se()
    z_grid, table = d["Z_GRID"], d["TABLE"]
    sd_z, sd_table, bethe = d["SD_Z_GRID"], d["SD_TABLE"], d["BETHE_LOG"]
    assert len(z_grid) == 112 and z_grid[0] == 1 and z_grid[-1] == 120
    assert z_grid[-2:] == (115, 120)
    assert set(table) == {(1, -1), (2, -1), (2, 1), (2, -2)}
    assert all(len(tab) == 112 for tab in table.values())
    # Spot anchors parsed from FAC coulomb.c literals (independent re-read):
    # TABLE = round(_qed_se0 + _qed_se1, 5) on the _qed_za grid.
    assert table[(1, -1)][1] == 10.31679
    assert table[(1, -1)][92] == 1.47251
    assert table[(2, 1)][1] == -0.1264
    assert table[(2, -2)][120] == 0.38002
    assert len(sd_z) == 14 and sd_z[0] == 1 and sd_z[-1] == 120
    assert len(sd_table) == 19 and all(len(r) == 14 for r in sd_table)
    assert sd_table[0][0] == 10.3168
    assert sd_table[18][13] == pytest.approx(0.08867)
    assert len(bethe) == 36
    assert bethe[0] == pytest.approx(2.9841285)
    assert bethe[35] == pytest.approx(-0.0001539)
    meta = db.dataset_meta("mohr_se")
    assert meta["n_entries"] == 876
    assert "coulomb.c" in meta["source_path"]


def test_nist_bethe_log_shape_and_spot_values():
    t = db.load_nist_bethe_log()
    assert len(t) == 200 and min(t) == 1 and max(t) == 200
    assert sum(len(v) for v in t.values()) == 20100
    assert all(len(t[n]) == n for n in t)
    # Spot anchors re-read from the published PDF (scientific-string parse).
    assert t[1][0] == pytest.approx(2.98412856)
    assert t[2][1] == pytest.approx(-0.0300167086)
    assert t[10][9] == pytest.approx(-7.37249786e-05)
    assert t[200][199] == pytest.approx(-7.19832864e-09)
    meta = db.dataset_meta("nist_bethe_log")
    assert meta["n_entries"] == 20100
    assert meta["source_hash"].startswith("88bc1448")
    assert "qedtheory.org" in meta["source_path"]


def test_scalars_and_isotope_props_shape():
    s = db.load_scalars()
    assert s["fg.B_LOW_FREQ_CONST"] == 0.074
    assert s["fg.B_LOW_FREQ_LINEAR"] == 0.35
    assert (s["fg.A_HIGH_FREQ_COEFFS.0"], s["fg.A_HIGH_FREQ_COEFFS.1"],
            s["fg.A_HIGH_FREQ_COEFFS.2"],
            s["fg.A_HIGH_FREQ_COEFFS.3"]) == (1.071, -1.976, -2.128, 0.169)
    assert s["fg.A_HIGH_FREQ_Z_REF"] == 80.0
    assert s["fg.A_CUTOFF_COEFF"] == 0.07
    assert (s["fg.WK_LEADING"], s["fg.WK_DENOM_SCALE"]) == (0.092, 1.62)
    meta = db.dataset_meta("scalars")
    assert meta["n_entries"] == 10

    g = db.load_isotope_props()
    ns = g["nuclear_structure"]
    assert ns["h1s"]["zemach_radius_fm"] == 1.054
    assert ns["he3_1s"]["polarisability_fraction"] == 3.1e-6
    hp = g["hyperfine_preset"]
    assert hp["h1s"]["a_e_on"] == 1.0
    assert hp["he3_1s"]["delta_nuc"] == -210.0e-6
    rrms = g["nuclear_rrms_fm"]
    assert rrms["1"]["value"] == 0.8783 and rrms["10"]["value"] == 3.0055
    mass = g["nuclear_mass"]
    assert mass["2"]["value"] == 4.0 and mass["10"]["value"] == 20.0
    # Nuclear moments: Stone 2014/2019 + NIST.  Text-valued props (name)
    # come back as str via the value_text column.
    nm = g["nuclear_moment"]
    assert len(nm) == 24
    cs = nm["55:133"]
    assert cs["I"] == 3.5
    assert cs["mu_I"] == 2.58202503
    assert cs["Q"] == -0.00355
    assert cs["name"] == "Cs-133"
    assert nm["29:63"]["mu_I"] == 2.2233
    h1 = nm["1:1"]
    assert h1["mass_u"] == 1.00782503207 and h1["r_rms_fm"] == 0.8783
    da = g["default_isotope_A"]
    assert len(da) == 21
    assert da["55"]["value"] == 133.0 and da["1"]["value"] == 1.0
    meta = db.dataset_meta("isotope_props")
    assert meta["n_entries"] == 18 + 20 + 24 * 6 + 21


def test_shim_modules_reexport_names():
    from atomx.data import (
        flambaum_ginges,
        fse_tables,
        hyperfine_presets,
        mohr_se,
        nist_bethe_log,
        nuclear_structure,
        wk_coeffs,
    )
    assert pytest.approx(fse_tables.ACL) == 137.0359895
    assert isinstance(fse_tables.FSE_PNT, dict)
    assert len(wk_coeffs.P) == 36
    assert mohr_se.Z_GRID[0] == 1
    assert mohr_se.TABLE[(1, -1)][1] == 10.31679
    assert len(mohr_se.SD_TABLE) == 19
    assert mohr_se.klamaq_f(6, -1) != 0.0
    assert nist_bethe_log.BETHE_LOG_NIST[1][0] == pytest.approx(2.98412856)
    assert len(nist_bethe_log.BETHE_LOG_NIST) == 200
    assert flambaum_ginges.A_HIGH_FREQ_COEFFS == (1.071, -1.976, -2.128, 0.169)
    assert flambaum_ginges.TABLE["WK_LEADING"] == 0.092
    assert nuclear_structure.TABLE["d1s"].zemach_radius_fm == 2.593
    assert hyperfine_presets.TABLE["he3_1s"].delta_recoil == -4.0e-5


def test_nuclear_moments_facade_matches_db():
    """The dataclass facade serves the DB values through every entry point.

    NUCLEAR_MOMENTS / _DEFAULT_A go through the PEP 562 __getattr__; the
    accessor functions load the DB directly (function-global lookup does
    NOT trigger __getattr__ — the klamaq_f pitfall).
    """
    from atomx.properties.hyperfine import nuclear_moments

    db_nm = db.load_isotope_props()["nuclear_moment"]
    assert len(nuclear_moments.NUCLEAR_MOMENTS) == len(db_nm) == 24
    cs = nuclear_moments.NUCLEAR_MOMENTS[(55, 133)]
    assert cs.name == "Cs-133" and cs.mu_I == 2.58202503
    assert cs.g_I == pytest.approx(2.58202503 / 3.5)
    assert nuclear_moments._DEFAULT_A[55] == 133
    assert nuclear_moments.default_isotope(55) == 133
    m = nuclear_moments.nuclear_moment(29)
    assert m.A == 63 and m.name == "Cu-63"
    assert nuclear_moments.g_factor(1, 1) == pytest.approx(2.7928474 / 0.5)
    # mass_me uses the tabulated atomic mass for precision isotopes.
    assert nuclear_moments.nuclear_moment(1, 1).mass_me == pytest.approx(
        1.00782503207 * 1822.888486209 - 1)
    with pytest.raises(KeyError):
        nuclear_moments.nuclear_moment(26)  # Fe: no default tabulated
    with pytest.raises(KeyError):
        nuclear_moments.default_isotope(26)
