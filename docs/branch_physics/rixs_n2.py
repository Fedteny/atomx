"""Replay the field-free N2 vibrational RIXS test and the separate driven benchmark.

The optional --extract PDF regenerates Fig. 3 right-hand scans in rixs_n2.csv.
Source, license, transformations, cuts and limitations are recorded in rixs.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import scipy

from atomx.embedding import driven, vibronic

INCIDENT = np.array([401.75, 401.35, 401.10, 401.00, 400.90, 400.75])
FIGURE = Path(__file__).with_suffix(".csv")
CSV_SHA = "b0351ba8e3f2d883e5874029fd5c42b130e8382f7c3a9de5a0a5288e604e125a"
PAPER_SHA = "425b36934abe8b462dd05e00d3cf4375497c0ab87b70b711b3107437afd73b3f"


def extract(pdf):
    """Digitize measured black markers only, Poppler 26.01.0."""
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PAPER_SHA:
        raise ValueError("expected the APS Harvest PDF")
    with tempfile.TemporaryDirectory() as directory:
        svg = Path(directory) / "figure.svg"
        subprocess.run(
            ["pdftocairo", "-f", "4", "-l", "4", "-svg", pdf, svg], check=True
        )
        nodes = list(ET.parse(svg).getroot().iter())

    def tick(index):
        return float(nodes[index].attrib["transform"][:-1].split(",")[-2])

    # Labeled loss ticks 0, 1, 2 and 3 eV, increasing to the left.
    ticks = np.array([tick(k) for k in (2587, 2590, 2593, 2596)])
    np.testing.assert_allclose(
        ticks, [255.576806, 233.941329, 212.305853, 190.670377], rtol=0, atol=1e-6
    )
    scans = []
    edges = [2632, 2927, 3221, 3516, 3811, 4106, 4400]
    for i, j in zip(edges[:-1], edges[1:], strict=True):
        xy = []
        for node in nodes[i + 1 : j]:
            if "transform" in node.attrib and " C " in node.attrib.get("d", ""):
                if node.attrib.get("stroke") != "rgb(0%, 0%, 0%)":
                    raise ValueError("not a black marker")
                xy.append(
                    [float(x) for x in node.attrib["transform"][:-1].split(",")[-2:]]
                )
        if len(xy) != 144:
            raise ValueError("unexpected marker count")
        x, y = np.array(xy).T
        loss = (ticks[0] - x) / (ticks[0] - ticks[1])
        if scans and not np.allclose(loss, scans[0], atol=1e-7, rtol=0):
            raise ValueError("different abscissae")
        if not scans:
            scans.append(loss)
        scans.append(np.median(y[loss < -0.4]) - y)
    import io

    buf = io.BytesIO()
    np.savetxt(
        buf,
        np.array(scans).T,
        delimiter=",",
        fmt="%.7f",
        header="loss_eV," + ",".join(f"I_{e:.2f}_eV" for e in INCIDENT),
        comments="",
    )
    if hashlib.sha256(buf.getvalue()).hexdigest() != CSV_SHA:
        raise ValueError("digitization mismatch, check Poppler version")
    FIGURE.write_bytes(buf.getvalue())


def predict(x, coherent=True, nr=1601, vmax=20, n_gh=32, stamps=None):
    """Table I constants and Eq. 1 vs Eq. 2. No fitted spectral parameters."""
    if stamps is None:
        stamps = {}
    r = np.linspace(0.4, 3.6, nr)
    mu = 14.003074 / 2
    loss, ground = vibronic.morse_bound_states(r, mu, 1.09768, 0.29242, 0.00178, vmax)
    ec, core = vibronic.morse_bound_states(r, mu, 1.1641, 0.23608, 0.00214, vmax)
    dr = r[1] - r[0]
    for states in (ground, core):
        np.testing.assert_allclose(
            states @ states.T * dr, np.eye(len(states)), atol=1e-10, rtol=0
        )
    emission = ground @ core.T * dr
    absorption = emission[0]
    stamps["morse_and_fc"] = time.perf_counter()
    z, weight = np.polynomial.hermite.hermgauss(n_gh)
    fwhm = np.sqrt(8 * np.log(2))
    shifts = z * np.sqrt(2) * 0.070 / fwhm
    detuning = INCIDENT[:, None] + shifts - 400.88
    if coherent:
        wi = (INCIDENT[:, None] + shifts).ravel()
        wout, amp = driven.dressed_rixs_with_overlaps(
            0.0,
            wi,
            0.115 / 2,
            [("core", 400.88)],
            [],
            [("ground", 0.0)],
            [],
            1.0,
            (0, 0),
            1.0,
            {"ground": 1.0},
            vib_c=ec,
            vib_f=loss,
            absorption=absorption,
            emission=emission,
        )
        np.testing.assert_allclose(
            wi[:, None] - wout[:, 0],
            np.broadcast_to(loss, (len(wi), len(loss))),
            atol=1e-12,
            rtol=0,
        )
        strength = abs(amp.reshape(len(INCIDENT), n_gh, len(loss))) ** 2
    else:
        strength = (
            abs(absorption / (detuning[..., None] - ec + 0.5j * 0.115)) ** 2
            @ (abs(emission) ** 2).T
        )
    # In nominal loss coordinates a positive incident shift moves the
    # observed stick left by the same amount. No realignment of the spectra.
    stamps["kh"] = time.perf_counter()
    sigma = 0.150 / fwhm
    kernel = np.exp(-0.5 * ((x - loss[:, None, None] + shifts[:, None]) / sigma) ** 2)
    return np.einsum("inf,n,fnx->ix", strength, weight / np.sqrt(np.pi), kernel) / (
        np.sqrt(2 * np.pi) * sigma
    )


def read_data():
    if hashlib.sha256(FIGURE.read_bytes()).hexdigest() != CSV_SHA:
        raise ValueError("expected the frozen Fig. 3 experimental scans")
    data = np.loadtxt(FIGURE, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1:].T


def correlations(x, y, data):
    keep = (x >= -0.25) & (x <= 3.0)
    return np.array(
        [np.corrcoef(a[keep], b[keep])[0, 1] for a, b in zip(y, data, strict=True)]
    )


def score():
    x, y = read_data()
    mask = (x >= -0.25) & (x <= 3.0)
    pred = predict(x)
    control = predict(x, False)
    c = correlations(x, y, pred)
    s = correlations(x, y, control)
    fine = predict(x, nr=3201, vmax=26, n_gh=64)
    delta = np.max(abs(c - correlations(x, y, fine)))
    if not delta < 1.0e-6:
        raise RuntimeError("insufficient convergence in the field-free test")
    # Observed peak selection uses the same windows for both predictions.
    peaks = []
    for v in range(1, 11):
        loss = v * (0.29242 - 0.00178 * (v + 1))
        idx = np.where(abs(x - loss) <= 0.10)[0]
        for incident, a, b, k in zip(INCIDENT, y, pred, control, strict=True):
            peak = idx[np.argmax(a[idx])]
            if peak in (idx[0], idx[-1]) or a[peak] < 0.10 * a[mask].max():
                continue
            peaks.append(
                dict(
                    incident_eV=incident,
                    v=v,
                    measured_eV=x[peak],
                    coherent_eV=x[idx[np.argmax(b[idx])]],
                    two_step_eV=x[idx[np.argmax(k[idx])]],
                )
            )
    mae = {
        name: 1000 * np.mean([abs(row[name] - row["measured_eV"]) for row in peaks])
        for name in ("coherent_eV", "two_step_eV")
    }
    return dict(
        incident_eV=INCIDENT.tolist(),
        samples_per_scan=int(mask.sum()),
        coherent_r=c.tolist(),
        two_step_r=s.tolist(),
        mean_coherent_r=c.mean(),
        mean_two_step_r=s.mean(),
        max_delta_r_refined=delta,
        peaks=peaks,
        peak_mae_meV=mae,
    )


def joint(batch, n=6, nc=27, nf=31):
    grid = np.linspace(9.5, 10.6, 129)

    def calculate(incident):
        return driven.dressed_vibronic_rixs(
            0.0,
            incident,
            0.08,
            [("a", 10.0), ("b", 10.29)],
            [("a", "b", 0.08j), ("b", "a", 0.08j)],
            [("u", 2.0), ("v", 2.24)],
            [("u", "v", 0.03), ("v", "u", 0.03)],
            0.30,
            (-n, n),
            {"a": 1, "b": 0.4j},
            {("u", "a"): 1, ("v", "b"): -0.8j, ("v", "a"): 0.3},
            lam_c=0.9,
            lam_f=-0.3,
            omega_vib=0.19,
            nmax_c=nc,
            vmax_f=nf,
        )

    if batch:
        return calculate(grid)
    pairs = [calculate(w) for w in grid]
    return tuple(np.concatenate(v) for v in zip(*pairs, strict=True))


def convergence():
    # Emission-energy spectral characteristic functions are invariant under
    # eigenvector rotation and remain comparable across different cutoffs.
    def transform(n, nc, nf):
        out, amp = joint(True, n, nc, nf)
        weight = np.where(out > 0, abs(amp) ** 2, 0.0)
        return np.stack(
            [
                (weight * np.exp(1j * out * t)).sum(axis=(1, 2))
                for t in [0, 1, 5, 10, 25, 50, 100]
            ]
        )

    base = transform(6, 27, 31)
    reference = transform(9, 38, 48)

    def residual(test):
        return np.max(abs(test - reference) / abs(reference[0]))

    return dict(
        first_n4_trial=residual(transform(4, 27, 31)),
        both=residual(base),
        fourier_only=residual(transform(6, 38, 48)),
        vibration_only=residual(transform(9, 27, 31)),
    )


def timings():
    max_diff = []
    for a, b in zip(joint(True), joint(False), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
        max_diff.append(np.max(abs(a - b)))
    samples = {"N2": [], "joint_batch": [], "joint_scalar": []}
    load = [os.getloadavg()[0]]
    for i in range(8):
        for name in list(samples)[:: 1 - 2 * (i % 2)]:
            stamps = {}
            t, c = time.perf_counter(), time.process_time()
            if name == "N2":
                x, y = read_data()
                stamps["csv"] = time.perf_counter()
                pred = predict(x, stamps=stamps)
                stamps["broadening"] = time.perf_counter()
                correlations(x, y, pred)
                stamps["score"] = time.perf_counter()
            else:
                joint(name == "joint_batch")
            vals = dict(
                wall=1000 * (time.perf_counter() - t),
                cpu=1000 * (time.process_time() - c),
            )
            prev = t
            for key, stamp in stamps.items():
                vals[key] = (stamp - prev) * 1000
                prev = stamp
            samples[name].append(vals)
            load.append(os.getloadavg()[0])
    medians = {
        name: {key: np.median([v[key] for v in runs]) for key in runs[0]}
        for name, runs in samples.items()
    }
    cpu_ratio = min(v["cpu"] / v["wall"] for runs in samples.values() for v in runs)
    return dict(
        samples_ms=samples,
        median_ms=medians,
        joint_ratio=medians["joint_scalar"]["wall"] / medians["joint_batch"]["wall"],
        load_1m_max=max(load),
        min_cpu_wall=cpu_ratio,
        load_ok=max(load) <= 8 and cpu_ratio >= 0.95,
        max_diff_w_amp=max_diff,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def provenance():
    root = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__).resolve(),
        FIGURE.resolve(),
        Path(driven.__file__).resolve(),
        Path(vibronic.__file__).resolve(),
        root / "tests/test_branch_rixs.py",
    ]
    return dict(
        paper_sha256=PAPER_SHA,
        doi="10.1103/PhysRevA.103.022812",
        license="CC BY 4.0",
        source="Figure 3, right, black markers",
        base=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        sha256={
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        affinity=sorted(os.sched_getaffinity(0)),
        python=platform.python_version(),
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        threads={
            key: os.environ.get(key)
            for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        scipy=scipy.__version__,
        numpy=np.__version__,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--extract", type=Path)
    args = cli.parse_args()
    if args.extract:
        extract(args.extract)
    result = dict(
        source=provenance(),
        field_free=score(),
        joint_residual=convergence(),
        timing=timings(),
    )
    if not result["joint_residual"]["both"] < 1.0e-7:
        raise RuntimeError("insufficient convergence of the driven example")
    print(json.dumps(result, indent=2, allow_nan=False))
