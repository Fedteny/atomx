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


def test_shim_modules_reexport_names():
    from atomx.data import fse_tables, wk_coeffs
    assert pytest.approx(fse_tables.ACL) == 137.0359895
    assert isinstance(fse_tables.FSE_PNT, dict)
    assert len(wk_coeffs.P) == 36
