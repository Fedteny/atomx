"""Replay the field-free N2 vibrational RIXS test and the separate driven benchmark.

The optional --extract PDF regenerates Fig. 3 right-hand scans in rixs_n2.csv.
--response records thin and thick limits and calibrated elastic references.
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
from scipy.optimize import minimize_scalar

from atomx.embedding import driven, vibronic

E00 = 400.88  # eV, ground v=0 to core v=0
HWHM = 0.115 / 2
FWHM_IN, FWHM_OUT = 0.070, 0.150
FWHM_FACTOR = np.sqrt(8 * np.log(2))
SIGMA_IN, SIGMA_OUT = FWHM_IN / FWHM_FACTOR, FWHM_OUT / FWHM_FACTOR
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


def _paths(coherent, nr, vmax, n_gh, stamps, accelerated):
    method = "recurrence" if accelerated else "laguerre"
    if stamps is None:
        stamps = {}
    r = np.linspace(0.4, 3.6, nr)
    mu = 14.003074 / 2
    loss, ground = vibronic.morse_bound_states(
        r, mu, 1.09768, 0.29242, 0.00178, vmax, method=method
    )
    ec, core = vibronic.morse_bound_states(
        r, mu, 1.1641, 0.23608, 0.00214, vmax, method=method
    )
    dr = r[1] - r[0]
    for states in (ground, core):
        np.testing.assert_allclose(
            states @ states.T * dr, np.eye(len(states)), atol=1e-10, rtol=0
        )
    emission = ground @ core.T * dr
    absorption = emission[0]
    stamps["morse_and_fc"] = time.perf_counter()
    quadrature = (
        scipy.special.roots_hermite if accelerated else np.polynomial.hermite.hermgauss
    )
    z, weight = quadrature(n_gh)
    shifts = z * np.sqrt(2) * FWHM_IN / FWHM_FACTOR
    detuning = INCIDENT[:, None] + shifts - E00
    if coherent:
        wi = (INCIDENT[:, None] + shifts).ravel()
        wout, amp = driven.dressed_rixs_with_overlaps(
            0.0,
            wi,
            HWHM,
            [("core", E00)],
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
            abs(absorption / (detuning[..., None] - ec + 1j * HWHM)) ** 2
            @ (abs(emission) ** 2).T
        )
    stamps["kh"] = time.perf_counter()
    return loss, ec, absorption, strength, shifts, weight / np.sqrt(np.pi)


def _broaden(x, loss, strength, shifts, weight, *, accelerated=True):
    # In nominal loss coordinates a positive incident shift moves the
    # observed stick left by the same amount.
    sigma = SIGMA_OUT
    kernel = np.exp(-0.5 * ((x - loss[:, None, None] + shifts[:, None]) / sigma) ** 2)
    if accelerated:
        rows = (strength.transpose(0, 2, 1) * weight).reshape(len(strength), -1)
        intensity = rows @ kernel.reshape(rows.shape[1], -1)
    else:
        intensity = np.einsum("inf,n,fnx->ix", strength, weight, kernel)
    return intensity / (np.sqrt(2 * np.pi) * sigma)


def predict(
    x, coherent=True, nr=1601, vmax=20, n_gh=32, stamps=None, *, accelerated=False
):
    """Original nominal-loss replay. Table I constants and Eq. 1 vs Eq. 2.

    accelerated=True uses the normalized Morse recurrence, SciPy Hermite
    nodes of the same order and a single matrix product for all scans.
    """
    loss, _, _, strength, shifts, weight = _paths(
        coherent, nr, vmax, n_gh, stamps, accelerated
    )
    return _broaden(x, loss, strength, shifts, weight, accelerated=accelerated)


def _absorption(detuning, ec, absorption):
    """Resonant absorption up to a common factor, before instrumental broadening."""
    return (1.0 / ((detuning[..., None] - ec) ** 2 + HWHM**2)) @ abs(absorption) ** 2


def _thick_limit(detuning, loss, ec, absorption):
    """Integrate incoming and outgoing Beer attenuation over a half-space."""
    incident = _absorption(detuning, ec, absorption)
    emitted = _absorption(detuning[..., None] - loss, ec, absorption)
    ratio = np.sin(np.deg2rad(45.0)) / np.sin(np.deg2rad(85.0 - 45.0))
    return 1.0 / (incident[..., None] + ratio * emitted)


def _elastic_mode(profile, sigma):
    """Peak of a continuous theoretical elastic profile, independent of Fig. 3."""
    span = 8 * sigma
    peak = minimize_scalar(
        lambda w: -profile(w),
        bounds=(-span, span),
        method="bounded",
        options={"xatol": 1.0e-12},
    )
    probes = profile(np.linspace(-span, span, 257))
    if not peak.success or not (-peak.fun >= np.max(probes) * (1 - 1e-12)):
        raise RuntimeError("failed elastic peak localization")
    return peak.x


def _response_spectra(x, coherent, nr, vmax, n_gh):
    """Separate thin/thick transfer from the choice of theoretical loss zero."""
    loss, ec, absorption, strength, shifts, weight = _paths(
        coherent, nr, vmax, n_gh, None, True
    )
    detuning = INCIDENT[:, None] + shifts - E00
    for label, thick in (("thin", False), ("thick", True)):
        paths = (
            strength * _thick_limit(detuning, loss, ec, absorption)
            if thick
            else strength
        )
        yield (
            label + "_nominal",
            _broaden(x, loss, paths, shifts, weight),
            np.zeros(len(INCIDENT)),
        )
        pre, post = [], []
        for incident, row in zip(INCIDENT, paths, strict=True):

            def before(w, incident=incident, thick=thick):
                det = np.asarray(incident - E00 - w)
                elastic = absorption**2 / (det[..., None] - ec + 1j * HWHM)
                line = (
                    abs(elastic.sum(axis=-1)) ** 2
                    if coherent
                    else (abs(elastic) ** 2).sum(axis=-1)
                )
                # Elastic incoming and outgoing energies coincide. The geometry
                # factor is constant and cancels when locating this maximum.
                if thick:
                    line /= _absorption(det, ec, absorption)
                return line * np.exp(-0.5 * (w / SIGMA_IN) ** 2)

            def after(w, row=row):
                kernel = np.exp(
                    -0.5 * ((np.asarray(w)[..., None] + shifts) / SIGMA_OUT) ** 2
                )
                return kernel @ (weight * row[:, 0])

            pre.append(_elastic_mode(before, SIGMA_IN))
            post.append(_elastic_mode(after, np.hypot(SIGMA_IN, SIGMA_OUT)))
        for condition, zeros in (("pre", pre), ("post", post)):
            spectra = np.stack(
                [
                    _broaden(x + zero, loss, row[None, ...], shifts, weight)[0]
                    for zero, row in zip(zeros, paths, strict=True)
                ]
            )
            yield label + "_" + condition, spectra, np.array(zeros)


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
    return _metrics(
        x, y, predict(x), predict(x, False), predict(x, nr=3201, vmax=26, n_gh=64)
    )


def _matched_peaks(x, y, pred, control):
    mask = (x >= -0.25) & (x <= 3.0)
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
    return peaks


def _metrics(x, y, pred, control, fine):
    mask = (x >= -0.25) & (x <= 3.0)
    c = correlations(x, y, pred)
    s = correlations(x, y, control)
    delta = np.max(abs(c - correlations(x, y, fine)))
    if not delta < 1.0e-6:
        raise RuntimeError("insufficient convergence in the field-free test")
    peaks = _matched_peaks(x, y, pred, control)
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


def response_score():
    """Cross all three loss references and both absorption limits, retaining all failures."""
    x, y = read_data()
    keep = (x >= 0.15) & (x <= 3.0)
    out = {}
    for sequences in zip(
        *(
            _response_spectra(x, coherent, *grid)
            for grid in ((1601, 20, 32), (3201, 26, 64))
            for coherent in (True, False)
        ),
        strict=True,
    ):
        labels, spectra, zeros = zip(*sequences, strict=True)
        if len(set(labels)) != 1:
            raise RuntimeError("mismatched response calculations")
        row = _metrics(x, y, *spectra[:3])
        if row["peaks"] != _matched_peaks(x, y, spectra[2], spectra[3]):
            raise RuntimeError("refined spectra change matched peak bins")
        row["refined_peak_bins_unchanged"] = True
        for key, pred, fine, zero in zip(
            ("coherent", "two_step"), spectra[:2], spectra[2:], zeros[:2], strict=True
        ):
            off = correlations(x[keep], y[:, keep], pred[:, keep])
            row[key + "_off_elastic_r"] = off.tolist()
            row["mean_" + key + "_off_elastic_r"] = off.mean()
            row[key + "_elastic_origin_meV"] = (zero * 1000).tolist()
            delta = max(
                np.max(abs(off - correlations(x[keep], y[:, keep], fine[:, keep]))),
                np.max(abs(correlations(x, y, pred) - correlations(x, y, fine))),
            )
            if not delta < 1.0e-6:
                raise RuntimeError("insufficient convergence in the response test")
            row["max_delta_r_refined"] = max(row["max_delta_r_refined"], delta)
        row["samples_off_elastic"] = int(keep.sum())
        out[labels[0]] = row
    return out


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


def timings(*, response=False):
    if response:
        x, _ = read_data()
        direct = predict(x)
        fast = predict(x, accelerated=True)
        np.testing.assert_allclose(fast, direct, atol=1e-11, rtol=1e-11)
        samples = {"N2": [], "N2_accelerated": [], "response_score": []}
    else:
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
            if name in ("N2", "N2_accelerated"):
                x, y = read_data()
                stamps["csv"] = time.perf_counter()
                pred = predict(
                    x,
                    stamps=stamps,
                    accelerated=name == "N2_accelerated",
                )
                stamps["broadening"] = time.perf_counter()
                correlations(x, y, pred)
                stamps["score"] = time.perf_counter()
            elif name == "response_score":
                response_score()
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
    out = dict(
        samples_ms=samples,
        median_ms=medians,
        load_1m_max=max(load),
        min_cpu_wall=cpu_ratio,
        load_ok=max(load) <= 8 and cpu_ratio >= 0.95,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )

    if response:
        out["N2_ratio"] = medians["N2"]["wall"] / medians["N2_accelerated"]["wall"]
        out["max_relative_to_peak"] = np.max(abs(fast - direct)) / np.max(direct)
    else:
        out["joint_ratio"] = (
            medians["joint_scalar"]["wall"] / medians["joint_batch"]["wall"]
        )
        out["max_diff_w_amp"] = max_diff
    return out


def provenance():
    root = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__).resolve(),
        FIGURE.resolve(),
        Path(driven.__file__).resolve(),
        Path(vibronic.__file__).resolve(),
        root / "tests/test_branch_rixs.py",
        root / "tests/test_n2_rixs.py",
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
    cli.add_argument("--response", action="store_true")
    args = cli.parse_args()
    if args.extract:
        extract(args.extract)
    if args.response:
        result = dict(
            source=provenance(),
            protocol=dict(
                detector_fwhm_eV=FWHM_OUT,
                monochromator_fwhm_eV=FWHM_IN,
                incidence_to_surface_deg=45.0,
                scattering_deg=85.0,
                thick="resonant-only semi-infinite limit, coplanar reflection",
                pre="theory v=0 mode before spectrometer convolution",
                post="theory v=0 mode after spectrometer convolution",
                nominal="no shift, same as original score",
                affine_fit=False,
            ),
            response=response_score(),
            timing=timings(response=True),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0)
    result = dict(
        source=provenance(),
        field_free=score(),
        joint_residual=convergence(),
        timing=timings(),
    )
    if not result["joint_residual"]["both"] < 1.0e-7:
        raise RuntimeError("insufficient convergence of the driven example")
    print(json.dumps(result, indent=2, allow_nan=False))
