"""Frozen, paired 10 K Cu K validation against the NSLS X11A foil scan."""

import argparse
import io
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
import scipy

from docs.spectra_tier2.diagnostics import residuals
from docs.spectra_tier2.satellites import feff_control
from scripts import cu_k_aps as aps
from scripts import cu_k_satellites as sat
from scripts import cu_k_transfer_validation as transfer
from scripts import cu_k_validation as val
from scripts import tier2_cu_six_temperatures as six

HERE = val.D / "heldout"
XDI = HERE / "91_cu_metal_10K.xdi"
XDI_SHA = "6fd3823892d218e576b27674f3faff998ffdf4de261e9ac92ea40a42e6f1ba88"
PROTOCOL_SHA = "48d055ab516d84700ed7e215bdcc89031d814c5821fa3b1d65bb566a88d3f11d"
FROZEN_SHA = "c3b4ed3bff2e9d141fc37b87b9a9ea104a5d99e3cc2a4390df6b3423cb3e7afa"
EDGES = {"derivative": 8977.58, "nearest_header": 8980.009}
K = val.foil.GRID
NATIVE = np.arange(91) / 10
sha = val.foil.sha256


def scan(path=XDI):
    """The XDI columns are E in eV and transmission μ, already logarithmic."""
    raw = transfer.checked(path, XDI_SHA)
    e, mu = np.loadtxt(io.BytesIO(raw)).T
    if e.size != 612 or not np.isfinite([e, mu]).all() or np.any(np.diff(e) <= 0):
        raise ValueError("invalid NSLS scan")
    lo, hi = int(0.02 * e.size), int(0.98 * e.size)
    derivative = e[lo + np.argmax(np.gradient(mu, e)[lo:hi])]
    if (
        derivative != EDGES["derivative"]
        or e[np.argmin(abs(e - 8980))] != EDGES["nearest_header"]
    ):
        raise ValueError("changed energy reference")
    return e, mu


def check_target(e, mu, e0, target, step):
    if np.shape(target) != K.shape:
        raise ValueError("experimental grid mismatch")
    independent, height = transfer.independent(e, mu, e0)
    error = float(np.max(abs(independent - target)))
    if not (error < 1e-9 and abs(step - height) < 1e-9):
        raise ArithmeticError("NSLS normalization or spline mismatch")
    return error


def feff_curves(base, binaries):
    """Reuse the verified temperature-independent FEFF10 electronic amplitudes."""
    archive = feff_control.ARCHIVE
    frozen = json.loads(transfer.checked(archive, feff_control.ARCHIVE_SHA))
    hashes = {
        **frozen["feff"],
        "feff.inp": "f9f54678383212971f383aa3180e266df14dcade6f71c1b08f50996382010da5",
    }
    binary = {
        "rdinp": "f5d4d9e612e2f5a4b30ffc99bb686e3f92c39d5c5b4c7852d16d0951dc5375c2",
        "ff2x": "5be6c1db3470f5eebfacc70f0479e0580b200ac07327def33130ce75bbe56dce",
    }
    if any(sha(binaries / name) != digest for name, digest in binary.items()):
        raise ValueError("changed FEFF10 binaries")
    rows, metadata = [], {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        folder = work / "complete/8"
        folder.mkdir(parents=True)
        for name, digest in hashes.items():
            shutil.copyfile(base / name, folder / name)
            if sha(folder / name) != digest:
                raise ValueError(f"unrecognized FEFF10 input {name}")
        for t in (10, 11):
            overlap, parts = six.feff(work, binaries, t)
            root = work / "six_temperatures" / str(t) / "1200"
            row = np.zeros_like(NATIVE)
            for part, first, n in zip(parts, (1, 1201), (1200, 1159), strict=True):
                chi = root / str(first - 1) / "chi.dat"
                if (
                    (part["first"], part["count"]) != (first, n)
                    or "S02=1.000" not in chi.read_text()
                    or sha(chi) != part["sha256"]["chi.dat"]
                ):
                    raise ValueError("wrong FEFF10 batch")
                x, y = np.loadtxt(chi, usecols=(0, 1)).T
                np.testing.assert_array_equal(x[:181], feff_control.K)
                row += y[:181:2]
            np.testing.assert_allclose(row[30:], overlap, atol=1e-12, rtol=0)
            rows.append(row)
            metadata[str(t)] = parts
    return np.array(rows), dict(inputs=hashes, binaries=binary, batches=metadata)


def prepare(live, base, binaries, hyper):
    """Build the compact fixture. Only this step needs FEFF10 and HyperXAS."""
    from scripts import cu_k_satellite_predict as predict

    transfer.checked(HERE / "protocol.md", PROTOCOL_SHA)
    with np.load(live, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["temperatures_K"], [10, 11])
        np.testing.assert_array_equal(z["k_input"], NATIVE)
        atomx = z["chi_input"]
        meta = json.loads(str(z["metadata"]))
        np.testing.assert_array_equal(z["k"], K)
        if z["residual"].shape != (2, 91) or np.any(z["residual"] < 0):
            raise ValueError("invalid residual table")
        residual = float(z["residual"].max())
        if meta["sources"] != predict.sources() or not residual <= 1e-9:
            raise ValueError("changed atomx generation code or failed solve")
        np.testing.assert_allclose(
            sat.apply(atomx, sat.kernel())[0], z["chi"], atol=1e-12, rtol=0
        )
    feff, feff_meta = feff_curves(base, binaries)
    source = feff_control.HERE / "feff_control.json"
    old = json.loads(source.read_text())["feff_input"]
    ref = [sat.spectra()[0][0], feff_control.spectra(old)[0][0]]
    np.testing.assert_equal(val.series.T[0], 11)
    both = np.stack([atomx, feff])
    if both.shape != (2, 2, 91) or not np.isfinite(both).all():
        raise ValueError("invalid χ")
    err = np.max(abs(both[:, 1] - ref), axis=1)
    if np.any(err > 1e-9):
        raise ArithmeticError("11 K archive mismatch")

    e, mu = scan()
    reducer = ModuleType("xasnorm")
    code = compile(aps._verified(hyper / aps.REDUCER, aps.REDUCER), aps.REDUCER, "exec")
    exec(code, reducer.__dict__)
    np.testing.assert_equal(reducer.find_e0(e, mu), EDGES["derivative"])
    targets = {}
    for name, edge in EDGES.items():
        y, details = aps.reduce_scan(reducer, e, mu, edge)
        audit = check_target(e, mu, edge, y, details["edge_step"])
        targets[name] = dict(**details, max_abs_audit=audit, k2chi=y.tolist())
    return dict(
        protocol=PROTOCOL_SHA,
        scan=XDI_SHA,
        hyperxas=aps.SHA256[aps.REDUCER],
        numpy=np.__version__,
        scipy=scipy.__version__,
        atomx=meta,
        feff=feff_meta,
        sources={
            Path(m.__file__).name: sha(Path(m.__file__))
            for m in (six, six.batches, aps, transfer, feff_control)
        },
        max_residual=residual,
        max_abs_chi_11K_vs_archive=err.tolist(),
        max_abs_chi_10K_vs_11K=np.max(abs(both[:, 0] - both[:, 1]), axis=1).tolist(),
        k_inv_A=NATIVE.tolist(),
        chi_10K=dict(atomx=atomx[0].tolist(), feff=feff[0].tolist()),
        targets=targets,
    )


def wins(a, b):
    return all(
        a[p + "R"] < b[p + "R"] and a[p + "pearson_r"] > b[p + "pearson_r"]
        for p in ("", "high_")
    )


def evaluate(y, curves):
    score = {key: val.score(z, y) for key, z in curves.items()}
    a, f = score["atomx_kernel"], score["feff_kernel"]
    weighted = K**2 * np.stack([curves["atomx_kernel"], curves["feff_kernel"]])
    terms = {}
    for name, mask in (
        ("3_to_5", K < 5),
        ("5_to_7", (K >= 5) & (K < 7)),
        ("7_to_9", K >= 7),
    ):
        part = residuals.compare(y[mask], weighted[:, mask])
        w = float((y[mask] @ y[mask]) / (y @ y))
        terms[name] = dict(
            atomx_amplitude=part["A"][0],
            feff_amplitude=part["A"][1],
            atomx_cosine=part["cosine"][0],
            feff_cosine=part["cosine"][1],
            delta_amplitude=w * part["delta_amplitude"],
            delta_angle=w * part["delta_angle"],
            delta_R=w * (part["R"][0] - part["R"][1]),
        )
    np.testing.assert_allclose(
        sum(t["delta_R"] for t in terms.values()), a["R"] - f["R"], atol=1e-12, rtol=0
    )
    return dict(
        scores=score,
        same_kernel=wins(a, f),
        vs_native=wins(a, score["feff"]),
        both_native=wins(score["atomx"], score["feff"]),
        signed_full_R=terms,
    )


def inputs():
    """Load the common unweighted and convolved curves, auditing both E0 choices."""
    transfer.checked(HERE / "protocol.md", PROTOCOL_SHA)
    data = json.loads(transfer.checked(HERE / "frozen.json", FROZEN_SHA))
    np.testing.assert_array_equal(data["k_inv_A"], NATIVE)
    e, mu = scan()
    chi = np.array([data["chi_10K"][name] for name in ("atomx", "feff")])
    kernel, _ = sat.apply(chi, sat.kernel())
    curves = dict(
        atomx=chi[0, 30:],
        feff=chi[1, 30:],
        atomx_kernel=kernel[0],
        feff_kernel=kernel[1],
    )
    targets = {}
    for name, edge in EDGES.items():
        obs = data["targets"][name]
        np.testing.assert_equal(obs["e0_eV"], edge)
        target = np.array(obs["k2chi"])
        check_target(e, mu, edge, target, obs["edge_step"])
        targets[name] = target
    return targets, curves


def run():
    targets, curves = inputs()
    cases = {name: evaluate(y, curves) for name, y in targets.items()}
    return dict(
        frozen_sha256=FROZEN_SHA,
        sources={
            path.name: sha(path)
            for path in (
                Path(__file__),
                Path(val.__file__),
                Path(val.report.__file__),
                Path(val.foil.__file__),
                Path(residuals.__file__),
                Path(sat.__file__),
                Path(sat.sat.__file__),
                Path(sat.loss.__file__),
                sat.loss.POLES,
            )
        },
        cases=cases,
        passed=all(c["same_kernel"] for c in cases.values()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--prepare",
        type=Path,
        nargs=4,
        metavar=("NPZ", "COMPLETE8", "BIN", "HYPER_XAS"),
    )
    args = ap.parse_args()
    result = prepare(*args.prepare) if args.prepare else run()
    print(json.dumps(result, indent=2, allow_nan=False))
