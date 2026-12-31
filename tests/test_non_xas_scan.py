"""CORE65 same-site matching, SCAN grid stability and challenge gates."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.non_xas import scan


def test_parse_dscf_only_by_site_and_check_experiments():
    heading = """Table S1: K-shell CEBEs for the CORE65 data set (including relativistic corrections)
SCAN functional in conjunction with the conventional def2-QZVP basis set
Core ∆SCF STM GSTM Shifted
Molecule Expt.b
Orbital normal uncontr. normal uncontr. normal uncontr. normal uncontr."""
    expt = {key: 300.0 + i for i, key in enumerate(scan.SITES)}
    lines = [
        f"{n}   {k}   {x:.2f}  309.00  307.30  320.12  319.00  313.20  312.80  311.05  310.52"
        for (n, k), x in expt.items()
    ]

    def read(rows, header=heading):
        return scan.scan_table("\n".join([header, *rows]), 1, "QZVP", expt)

    result = read(lines[::-1])
    np.testing.assert_array_equal(result["formic acid", "O1s(OH)"], [309.0, 307.3])
    with pytest.raises(ValueError, match="experiment"):
        read([lines[0].replace("300.00", "300.01"), *lines[1:]])
    with pytest.raises(ValueError, match="missing"):
        read(lines[1:])
    with pytest.raises(ValueError, match="duplicate"):
        read([*lines, lines[1]])
    with pytest.raises(ValueError, match="ordering"):
        read(lines, heading.replace("normal uncontr.", "uncontr. normal"))


def test_stale_inputs_rejected_before_use(tmp_path):
    path = tmp_path / "bad"
    path.write_bytes(b"not the verified supplement")
    with pytest.raises(ValueError, match="changed SCAN"):
        scan.external(path, path, path)
    with pytest.raises(ValueError, match=r"changed CCSD"):
        scan.cc_table(path, {})
    with pytest.raises(ValueError, match="wrong functional"):
        scan.prediction(dict(xc="SCAN", grid=3), ("SCAN", 4), {}, {})


def test_signed_shifts_and_molecule_weighting():
    error = np.zeros(16)
    error[scan.SITES.index(("ozone", "O1smiddle"))] = 1.0
    error[scan.SITES.index(("ozone", "O1sterminal"))] = -2.0
    expected = dict(
        mae_eV=3 / 16, molecule_mae_eV=1.5 / 9, max_abs_eV=2.0, pair_mae_eV=3 / 4
    )
    assert scan.metrics(error) == pytest.approx(expected)
    with pytest.raises(ValueError, match="16"):
        scan.metrics(error[:-1])
    error[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        scan.metrics(error)


def test_strict_gate_requires_all_columns_full_runs_and_grid_stability():
    expt = dict.fromkeys(scan.SITES, 300.0)
    labels = np.full(16, 300.0)
    ref = {key: labels + np.arange(1, 17) for key in scan.SCAN_COLUMNS}
    # A competing CCSD* column is a control outside the four-column SCAN gate.
    ref[scan.CC] = labels
    runs = dict.fromkeys(scan.RUNS, labels)
    assert scan.evaluate(expt, ref, runs)["scan4_leads_all_four_SCAN_columns"]
    tied = ref | {"QZVP": labels + 1.0}
    result = scan.evaluate(expt, tied, runs)
    assert result["grid_pass"]
    assert not result["scan4_leads_all_four_SCAN_columns"]  # exact tie on pair MAE
    assert not scan.evaluate(expt, ref, runs | {"scan3": labels + 0.011})["grid_pass"]
    failed = scan.evaluate(expt, ref, runs | {"scan4": None})
    assert failed["max_grid_change_eV"] is None and not failed["grid_pass"]
    assert "scan4" not in failed["metrics"]
    assert not failed["scan4_leads_all_four_SCAN_columns"]
    with pytest.raises(ValueError, match="incomplete"):
        scan.evaluate(expt, ref, runs | {"scan4": labels[:-1]})


def test_archived_errors_and_input_identity():
    path = Path(scan.__file__)
    data = json.loads(path.with_suffix(".json").read_bytes())
    assert data["script_sha256"] == scan.xps.core.sha(path)
    assert data["scan_sha256"] == scan.SCAN_SHA and data["cc_sha256"] == scan.CC_SHA
    assert (data["lines"], data["molecules"], data["pairs"]) == (16, 9, 4)
    for name, identity in scan.RUNS.items():
        source = path.with_name(name + ".json")
        assert data["input_sha256"][name] == scan.xps.core.sha(source)
        run = json.loads(source.read_bytes())
        assert (run["xc"], run["grid"]) == identity
        if run["failures"]:
            assert run["failures"] == data["failures"][name]
            assert name not in data["metrics"]
            continue
        rows = [run["molecules"][m]["lines"][k] for m, k in scan.SITES]
        err = np.array([r["binding_eV"] - r["experiment_eV"] for r in rows])
        assert scan.metrics(err) == pytest.approx(data["metrics"][name], abs=1e-12)
    expected = [0.145, 0.119375, 0.5375, 0.1175, 0.37625]
    for name, mae in zip((*scan.SCAN_COLUMNS, scan.CC), expected, strict=True):
        assert data["metrics"][name]["mae_eV"] == pytest.approx(mae, abs=1e-12)


def test_recheck_scf_identity_and_fail_closed_on_missing_measurement():
    path = Path(scan.xps.__file__).with_suffix(".json")
    data = json.loads(path.read_bytes())
    expected = scan.RUNS["xps"]
    records = data["molecules"]
    items = {
        m: (m, rec["cas"], None, rec["initial"]["n_electrons"])
        for m, rec in records.items()
    }
    exp = {(m, k): records[m]["lines"][k]["experiment_eV"] for m, k in scan.SITES}
    predicted = scan.prediction(data, expected, items, exp)
    assert len(predicted) == 16
    assert (
        scan.prediction(dict(data, failures={"ozone": "SCF"}), expected, items, exp)
        is None
    )
    with pytest.raises(ValueError, match="solver source"):
        scan.prediction(dict(data, source_sha256={}), expected, items, exp)
    with pytest.raises(ValueError, match="experiment mismatch"):
        scan.prediction(data, expected, items, exp | {scan.SITES[0]: 1.0})
    records["ethane"]["lines"]["C1s"]["holes"].pop()
    with pytest.raises(ValueError, match="missing"):
        scan.prediction(data, expected, items, exp)


def test_nonorthogonal_spin_metric_and_separate_spin_rotation():
    from docs.non_xas import nitrogen

    s = np.array([[1.0, 0.13, 0.0], [0.13, 1.0, -0.24], [0.0, -0.24, 1.0]])
    basis = np.linalg.inv(np.linalg.cholesky(s).T)
    alpha = basis[:, :2] @ np.array([[1j, 1], [1, 1j]]) / np.sqrt(2.0)
    beta = basis @ np.array([[0.6], [0], [0.8]])
    assert nitrogen.spin_square(alpha, basis[:, :1], s) == pytest.approx(0.75)
    assert nitrogen.spin_square(alpha, beta, s) == pytest.approx(0.75 + 0.8**2)


def test_fully_uncontracted_nitrogen_common_neutral_and_frozen_hole():
    from docs.non_xas import nitrogen

    path = Path(nitrogen.__file__)
    data = json.loads(path.with_suffix(".json").read_bytes())
    assert data["source"] == scan.xps.sources() | {
        "nitrogen.py": scan.xps.core.sha(path)
    }
    assert data["cas"] == "7727-37-9" and data["atom_index"] == 0
    assert data["coordinates_sha256"] == scan.xps.core.GEOMETRY_SHA256
    assert data["initial"]["nao"] == 92
    ro, u = data["ROKS"], data["UKS"]
    assert ro["frozen_energy_Ha"] == pytest.approx(u["frozen_energy_Ha"], abs=1e-9)
    for run in (ro, u):
        assert run["binding_eV"] == pytest.approx(
            (run["energy_Ha"] - data["initial"]["energy_Ha"]) * data["HARTREE_EV"],
            abs=1e-9,
        )
        assert run["gradient_Ha"] <= 1e-5
        np.testing.assert_allclose(run["traces"], [7, 6], rtol=0, atol=1e-7)
        for channel in run["channels"].values():
            assert min(channel["overlap"], channel["weight"]) >= 0.9
    assert ro["s2"] == pytest.approx(0.75, abs=1e-7)
    assert u["s2"] > 0.8 and not u["s2_near_doublet"]
    assert u["binding_eV"] - ro["binding_eV"] == pytest.approx(-0.281985755, abs=1e-6)


def test_grid_change_recomputed_from_both_spectra():
    folder = Path(scan.__file__).parent
    report = json.loads((folder / "scan.json").read_bytes())
    changes = []
    for name in ("scan3", "scan4"):
        molecules = json.loads((folder / (name + ".json")).read_bytes())["molecules"]
        changes.append([molecules[n]["lines"][k]["binding_eV"] for n, k in scan.SITES])
    delta = np.abs(np.subtract(*changes))
    assert report["max_grid_change_eV"] == pytest.approx(np.max(delta))
    assert report["max_grid_change_site"] == list(scan.SITES[np.argmax(delta)])
    assert report["grid_pass"] == bool(np.max(delta) <= 0.01)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="SCAN grids 3 and 4 differ by 19.54 meV on CO2 oxygen",
)
def test_grid_stability_target():
    assert json.loads(Path(scan.__file__).with_suffix(".json").read_bytes())[
        "grid_pass"
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Restricted SCAN misses both fully uncontracted SCAN references",
)
def test_four_column_target():
    assert json.loads(Path(scan.__file__).with_suffix(".json").read_bytes())[
        "scan4_leads_all_four_SCAN_columns"
    ]
