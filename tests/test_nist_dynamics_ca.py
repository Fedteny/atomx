"""Coherent double substitutions, linear box dispersion and matched lifetimes."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from atomx.angular import csf_hamiltonian as angular
from atomx.angular.recoupling import l_of_kappa
from atomx.config.csf import enumerate_jj_csfs
from atomx.methods.hole_self_energy import box_pv
from atomx.properties.transitions import correlated_decay as decay
from docs.nist_dynamics import ca


def signatures(configs, j=None):
    return [
        angular.csf_signature(c)
        for cfg in configs
        for c in enumerate_jj_csfs(cfg)
        if j is None or c.total_J2 == j
    ]


def synthetic_radial(key):
    if key[0] != "r":
        return 0.0
    _, rank, a, b, c, d = key
    x, y, z, w = [u + v / 7 for u, v in (a, b, c, d)]
    return (1 + x * y + z * w) / (100 * (1 + rank))


def test_k_to_residual_coupling_against_complete_five_electron_ci():
    # Four fully occupied core spinors, with a vacancy and two active
    # electrons. A fictitious outgoing n=9 orbital completes the CSF.
    core = ((1, -1), (2, -1))
    initial = signatures(["1s1 2s2 " + c for c in ("3s2", "3s1 3d1", "3d2")], 1)
    residual = defaultdict(list)
    for count, configs in [
        (0, ["1s2 2s2"]),
        (1, ["1s2 2s1 3s1", "1s2 2s1 3d1"]),
        (2, ["1s2 3s2"]),
    ]:
        for c in signatures(configs):
            residual[count, c.total_J2].append(c)
    saw_d = False
    for k in (-1, 2, -3):
        je = 2 * abs(k) - 1
        full = initial.copy()
        rows = []
        for (count, j), states in residual.items():
            if not abs(j - je) <= 1 <= j + je:
                continue
            begin = len(full)
            for f in states:
                full.append(
                    angular.CSFSignature(
                        (*f.subshells, (9, k, 1)), 1, (*f.coupling, (1, je, 0))
                    )
                )
            for second in (False, True):
                coeff = decay.vertices(initial, states, core, second=second)
                if k in coeff:
                    order, op = coeff[k]
                    radial = [
                        synthetic_radial(("r", rank, h, a, (9, k), b))
                        for h, a, b, rank in order
                    ]
                    amplitudes = (op @ radial).reshape(len(states), len(initial))
                    if count < 2 and np.any(abs(amplitudes[:, 1:]) > 1e-9):
                        saw_d = True
                else:
                    amplitudes = np.zeros((len(states), len(initial)))
                rows.append((slice(begin, len(full)), amplitudes))
        exact = angular.exact_block_matrix(full, synthetic_radial)
        for section, a in rows:
            ref = exact[section, : len(initial)]
            # A CSF phase difference would corrupt the outer product.
            np.testing.assert_allclose(
                np.outer(a, a), np.outer(ref, ref), atol=1e-12, rtol=1e-11
            )
    assert saw_d


def test_projection_swaps_and_channel_gates():
    initial = signatures(["1s1 2s2 2p6 3s2"], 1)
    final = signatures(["1s2 2s2 2p5 3s1"], 2)
    core = ((1, -1), (2, -1), (2, -2), (2, 1))
    first = decay.vertices(initial, final, core)
    other = decay.vertices(initial, final, core, second=True)
    assert first.keys() == other.keys() == {1, -2}
    for k, (keys, table) in first.items():
        values = {
            v: synthetic_radial(("r", v[3], v[0], v[1], (9, k), v[2])) for v in keys
        }
        assert l_of_kappa(k) == 1
        assert np.linalg.norm(table @ np.array(list(values.values()))) > 0
        order, mat = other[k]
        np.testing.assert_allclose(
            table @ np.array(list(values.values())),
            mat
            @ np.array(
                [
                    values.get(
                        key,
                        synthetic_radial(("r", key[3], key[0], key[1], (9, k), key[2])),
                    )
                    for key in order
                ]
            ),
            atol=1e-12,
        )
    with pytest.raises(ValueError, match="mixed angular"):
        decay.vertices(initial, final + signatures(["1s2 2s2 2p5 3s1"], 0), core)
    with pytest.raises(ValueError, match="counts"):
        decay.vertices(initial, final, core[:-1])
    with pytest.raises(ValueError, match="distinct"):
        decay.vertices(initial, final, core + core[-1:])


def test_matrix_pv_phase_rotation_and_cotangent_limit():
    x = np.arange(19)
    energy = (x + 1) ** 2 * 0.02
    linear = 0.4 + 0.03 * x
    mesh = decay.BoxMeasure(energy)
    theta = 0.61
    U = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    amplitudes = np.array([1 + x * 0.4, (-1.0) ** x * (x - 0.6)])
    for t in (energy[4], energy[4] - 1e-10, energy[4] + 1e-11, 0.47):
        w, g = mesh.weights(t)
        np.testing.assert_allclose(
            [w @ linear, g @ linear], box_pv(energy, linear, t), atol=5e-11, rtol=1e-11
        )
        assert min(g) >= 0
        for coeff in (w, g):
            tensor = (amplitudes * coeff) @ amplitudes.T
            if coeff is g:
                assert np.min(np.linalg.eigvalsh(tensor)) > -1e-10
            trial = U @ (amplitudes * ((-1.0) ** x))
            np.testing.assert_allclose(
                (trial * coeff) @ trial.T, U @ tensor @ U.T, atol=1e-10
            )
    for bad in (energy[::-1], energy * 1j, [1.0, 2.0]):
        with pytest.raises(ValueError, match="positive"):
            decay.BoxMeasure(bad)
    with pytest.raises(ValueError, match="unresolved"):
        mesh.weights(energy[1])


@pytest.fixture(scope="module")
def archive():
    return json.loads(Path(ca.__file__).with_suffix(".json").read_text())


def test_full_residual_multiplicities():
    basis = ca.ionic_basis()
    assert len(basis) == 17
    assert sum(map(len, basis.values())) == 176
    for n, size in enumerate((1, 576, 153)):
        assert (
            sum((j + 1) * len(v) for (count, j, p), v in basis.items() if count == n)
            == size
        )


def test_replay_and_coverage(archive):
    assert archive["sources"] == ca.sources()
    previous = ca.baseline()
    assert archive["observations"] == previous["observations"]
    assert archive["kl_reference"] == previous["kl_reference"]
    assert archive["report"] == ca.validation(archive["cases"], previous)
    assert archive["timing"]["rss_upper_MiB"] < 8192
    for n, d in archive["cases"].items():
        assert d["radial_error"] < 1e-8
        assert all(
            ca.previous.changes_ok(diff, 1e-6, 1e-8) for diff in d["replay"].values()
        )
        for h, v in d["states"].items():
            prev = previous["cases"][n]["states"][h]
            for key in ("grid_sha256", "spinor_sha256", "occupation"):
                assert v[key] == prev[key]
        assert set(d["channels"]) == set(ca.HOLES)
        for hole, c in d["channels"].items():
            for grid in ("native", "refined"):
                m = c[grid]
                assert m["gram"] < 1e-7 and m["insertion"] < 1e-8
                assert len(m["counts"]) >= 1
                for block in m["matrices"].values():
                    assert block["asymmetry"] < 1e-10
                    assert block["min_width"] >= -1e-10
                    assert block["trace_eV"][1] >= 0
            if hole == "M1":
                t = [
                    v
                    for row in c["thresholds"]["3"]["kinetic_Ha"].values()
                    for v in row
                    if v > 0
                ]
                assert min(t) == pytest.approx(0.00849012, abs=1e-7)
                assert c["thresholds"]["3"]["possible_crossings_Ha"]
                assert c["native"]["ns"] > 600
                x, y = [
                    c[k]["matrices"]["all_3_S1"]["first_eV"]
                    for k in ("native", "refined")
                ]
                np.testing.assert_allclose(x, y, rtol=0, atol=0.01)


def test_signed_controls_and_total_branching(archive):
    for case in archive["cases"].values():
        spectra = case["spectra"]
        for s in spectra.values():
            assert s["sylvester_relative"] < 1e-8
            assert sum(s["areas"].values()) + s["auger"] == pytest.approx(1.0, abs=1e-8)
            assert min(s["areas"].values()) > -1e-12
        main = spectra["refined_3"]
        for v in ("no_d", "no_cross", "upper_only"):
            assert (
                abs(
                    spectra[v]["predicted_peaks_eV"]["KL2"]
                    - main["predicted_peaks_eV"]["KL2"]
                )
                > 1e-6
            )
    full = archive["cases"]["200"]["spectra"]["refined_3"]
    assert np.min(full["spectrum"]["density_per_eV"]) >= 0
    assert np.sum(full["spectrum"]["density_per_eV"]) * 0.1 == pytest.approx(
        full["yield_integral"], rel=0.005
    )
    assert full["shells"]["L3"]["auger_offdiag_eV"] > 0
    assert archive["report"]["numerical"]


def test_single_blend_nonregression_and_metal_fluorescence(archive):
    for gates in archive["report"]["checks"].values():
        assert gates["beta"]
        assert gates["fluorescence"]


@pytest.mark.parametrize("goal", ["alpha", "widths"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ca absolute lines and CaF2 widths remain outside target",
)
def test_absolute_line_and_component_width_gates(archive, goal):
    for gates in archive["report"]["checks"].values():
        assert gates[goal]


def test_once_only_replacement_and_threshold_bookkeeping(archive):
    # Exercise old.levels as-is with two hole labels in each block. Large
    # obsolete shifts and widths must cancel at both ends, including mixing.
    old_poles = {
        k: {"shift_eV": 70 + i, "width_eV": 8 + i} for i, k in enumerate(ca.old.LABELS)
    }
    states = {"neutral": {"blocks": {}, "info": {"holes": old_poles}}}
    raw = np.array([[0.0, 0.4], [0.4, 0.7]])
    replacement = np.array([[[1.0, 0.01], [0.01, 0.0]], [[0.3, 0.04], [0.04, 0.5]]])
    blocks = {}
    for name in ca.old.LABELS:
        entries = {}
        if name in ("K", "L2"):
            label = name + "_test"
            entries[label] = dict(
                sizes=[1, 2], H=raw, labels=["K", "K"] if name == "K" else ["L2", "L3"]
            )
            blocks[name] = {label: replacement}
        states[name] = dict(info={"ledger_Ha": {"DF": 0.0}}, blocks=entries)
    levels = ca.corrected(states, 2, blocks)
    assert len(levels) == 2
    for e, v, g in levels.values():
        np.testing.assert_allclose((v * e) @ v.T, raw + replacement[0], atol=1e-12)
        np.testing.assert_allclose(v @ g @ v.T, replacement[1], atol=1e-12)
    for case in archive["cases"].values():
        for h, c in case["channels"].items():
            for depth, m in c["thresholds"].items():
                bounds = np.array(list(m["initial_bounds_Ha"].values()))
                x, y = bounds[:, 0].min(), bounds[:, 1].max()
                expected = [
                    [block, e]
                    for block, row in m["kinetic_Ha"].items()
                    for e in row
                    if -y < e <= -x
                ]
                assert expected == m["possible_crossings_Ha"]
                assert sum(e > 0 for block, e in expected) == (
                    {"2": 9, "3": 10}[depth] if h == "M1" else 0
                )
