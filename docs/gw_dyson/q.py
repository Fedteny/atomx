"""Replay Si longitudinal diagnostics. Fresh finite-q inputs use q_si.py."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import trapezoid

from atomx.embedding import band_bse, band_optics, density_vertices
from atomx.methods import finite_q as fq
from docs.gw_dyson import q_si
from docs.non_xas import mesh, optics

HERE = Path(__file__).resolve().parent


def optical_limit():
    """Replay the legacy independent-particle head in the same signed-pole algebra."""
    d = dict(np.load(optics.ARCHIVE, allow_pickle=False))
    bands = dict(np.load(mesh.ARCHIVE, allow_pickle=False))
    nk = d["nk"]
    obs = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    x, omega = optics.coordinates(nk), d["omega"]
    volume = float(d["volume"])
    observed_peak = x[obs.imag.argmax()]
    observed_f = -trapezoid(x * obs.imag, x)
    results = {}
    for n in mesh.SIZES:
        de = d["de100"] if n == 4 else bands[f"de{n}"]
        s = d["weights100"].mean(axis=1) if n == 4 else bands[f"s{n}"]
        r = np.sqrt(4 * np.pi * s / volume)
        p = fq.SignedPoles(np.r_[de, -de], np.r_[r, r][:, None])
        eps = 1 - p.evaluate(omega + 1j * optics.ETA)[:, 0, 0]
        discrepancy = np.max(np.abs(eps - optics.paired(de, s, omega, volume)))
        if discrepancy > 1e-9:
            raise ValueError("inconsistent limit with causal_dielectric")
        if any((x < min(omega)) | (x > max(omega))):
            raise ValueError("no extrapolation")
        pred = np.interp(x, omega, eps)
        table = {}
        for key, values in [("atomx", pred), ("exciting", bands[f"ex{n}"])]:
            table[key] = dict(
                **optics.score(values, obs),
                window_omega_eps2_ratio=-trapezoid(x * values.imag, x) / observed_f,
                peak_eV=x[values.imag.argmax()] * q_si.EV,
            )
        results[str(n)] = dict(
            **table,
            signed_pair_residual=discrepancy,
            active_f_sum_relative_to_local=p.moments()[1][0, 0].real
            * volume
            / (4 * np.pi * 8),
        )
    passes = all(
        results[n]["atomx"][c][m] < results[n]["exciting"][c][m]
        for n in ("8", "12")
        for c in ("real", "imag")
        for m in ("R", "MAE")
    )
    return dict(
        samples=len(nk),
        source=optics.SOURCE,
        doi=optics.DOI,
        observed_peak_eV=observed_peak * q_si.EV,
        eta_ha=optics.ETA,
        beats_exciting=bool(passes),
        mesh=results,
    )


def export(folder, abacus):
    """Pack eight fresh runs, with the same basis and broadening, for offline checks."""
    curves = [
        json.loads((folder / f"q{n}_{direction}.json").read_text())
        for n in (7, 14)
        for direction in q_si.TRANSFER
    ]
    return dict(
        omega_eV=q_si.OM.tolist(),
        gmax_bohr_inv=q_si.GMAX,
        eta_ha=optics.ETA,
        cutoff_above_vbm_eV=40,
        abacus_sha256=optics.digest(abacus),
        source_doi="10.1103/PhysRevB.52.11721",
        q_eels_fit="https://arxiv.org/html/2510.07612v1",
        runs=curves,
    )


def eels_fit(direction, q_bohr_inverse):
    """External experimental fit (arXiv:2510.07612v1 Eq. 4 and Table 1), no raw counts."""
    v_km_s = {"100_s": 1576, "111_s": 1707}[direction]
    v_au = v_km_s * 1000 / physical_constants["atomic unit of velocity"][0]
    return np.sqrt(17.4**2 + 0.6 * (v_au * q_bohr_inverse * q_si.EV) ** 2)


def head_replay(item, bare, head):
    """Reconstruct the scalar RPA loss from actual PW oscillator strengths."""
    with np.load(head, allow_pickle=False) as f:
        if (
            int(f["mesh"]) != item["mesh"]
            or str(f["inputs_sha256"]) != item["source"]["inputs_sha256"]
        ):
            raise ValueError("head and q grid use different SCF snapshots")
        np.testing.assert_array_equal(f["q"], q_si.TRANSFER[item["direction"]])
        p = fq.SignedPoles(f["energy_ha"], np.sqrt(f["weight_ha"])[:, None])
        model = fq.FiniteQScreening(f["q"], f["reciprocal"], [[0, 0, 0]], p)
    pred = model.solve(q_si.OM / q_si.EV + 1j * optics.ETA).loss
    np.testing.assert_allclose(pred, bare, atol=1e-10, rtol=0)
    return dict(poles=len(p.rows), max_loss_deviation=np.max(np.abs(pred - bare)))


def finite_q(directory=HERE):
    archive = directory / "q_si.json"
    data = json.loads(archive.read_text())
    np.testing.assert_array_equal(q_si.OM, data["omega_eV"])
    if data["eta_ha"] != optics.ETA or data["gmax_bohr_inv"] != q_si.GMAX:
        raise ValueError("wrong broadening or field cutoff")
    results = {}
    snapshots = {}
    with np.load(optics.ARCHIVE, allow_pickle=False) as optical:
        volume = float(optical["volume"])
    for item in data["runs"]:
        tag = f"{item['mesh']}_{item['direction']}"
        source = item["source"]["inputs_sha256"]
        if snapshots.setdefault(item["mesh"], source) != source:
            raise ValueError("different SCF snapshots for the same mesh")
        if tag in results:
            raise ValueError("duplicate run")
        loss = np.array(item.pop("loss"))
        bare = np.array(item.pop("loss_head_only"))
        if (
            loss.shape != q_si.OM.shape
            or bare.shape != q_si.OM.shape
            or not np.isfinite([loss, bare]).all()
            or np.min(loss) < -1e-9
            or np.min(bare) < -1e-9
            or item["max_solve_residual"] > 1e-9
        ):
            raise ValueError("loss or solve residual failed")
        np.testing.assert_allclose(
            [q_si.peak_position(loss), q_si.peak_position(bare)],
            [item["peak_eV"], item["head_only_peak_eV"]],
            rtol=0,
            atol=1e-10,
        )
        freq = q_si.OM / q_si.EV
        m1 = 2 / np.pi * trapezoid(freq * loss, freq)
        np.testing.assert_allclose(
            m1 / (4 * np.pi * 8 / volume),
            item["f_sum_relative_to_local"] * item["f_window_over_model"],
            rtol=1e-10,
        )
        np.testing.assert_equal(q_si.OM[loss.argmax()], item["maximum_eV"])
        if tag == "7_100":
            item["replay"] = head_replay(item, bare, directory / "q_head.npz")
        if item["direction"].endswith("_s"):
            ref = eels_fit(item["direction"], item["q_bohr_inverse"])
            item["eels_fitted_maximum_eV"] = ref
            item["maximum_minus_fit_eV"] = item["maximum_eV"] - ref
            item["head_only_maximum_minus_fit_eV"] = q_si.OM[bare.argmax()] - ref
        results[tag] = {
            k: v
            for k, v in item.items()
            if k not in ("wall_s", "max_rss_KiB", "source")
        }
    if set(results) != {f"{n}_{d}" for n in (7, 14) for d in q_si.TRANSFER}:
        raise ValueError("incomplete q comparison")
    return results


def report(directory=HERE):
    paths = [
        Path(__file__),
        Path(q_si.__file__),
        directory / "q_si.json",
        directory / "q_head.npz",
        optics.ARCHIVE,
        mesh.ARCHIVE,
    ]
    paths += [
        Path(m.__file__)
        for m in (fq, band_bse, band_optics, density_vertices, mesh, optics)
    ]
    return dict(
        sha256={p.name: optics.digest(p) for p in paths},
        optical_head=optical_limit(),
        finite_q=finite_q(directory),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input-dir", type=Path, default=HERE)
    group.add_argument("--pack", nargs=2, type=Path, metavar=("ROOT", "ABACUS"))
    args = parser.parse_args()
    output = export(*args.pack) if args.pack else report(args.input_dir)
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
