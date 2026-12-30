"""Re-score frozen Cu predictions against the original ZIP and linked FEFF runs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import cu_k_temperature as temp
from scripts import excited_cu_score as foil

ROOT = Path(__file__).resolve().parents[2]
K = foil.GRID
T = temp.T
SIZES = {2: 13, 4: 19, 6: 43, 8: 55, 10: 79}


def measure(chi, y):
    metrics = foil.score(K, chi, y)
    x = K**2 * chi
    metrics["norm_ratio"] = np.linalg.norm(x) / np.linalg.norm(y)
    for label, m in (("below_6", K < 6), ("from_6", K >= 6)):
        metrics[label] = dict(
            pearson_r=np.corrcoef(x[m], y[m])[0, 1],
            R=np.sum((x[m] - y[m]) ** 2) / np.sum(y[m] ** 2),
            norm_ratio=np.linalg.norm(x[m]) / np.linalg.norm(y[m]),
        )
    return metrics


def wins(left, right):
    return left["pearson_r"] > right["pearson_r"] and left["R"] < right["R"]


def verify_archive(folder):
    info = json.loads((folder / "results.json").read_text())
    if foil.sha256(folder / "results.npz") != info["npz_sha256"]:
        raise ValueError("FEFF archive changed")
    with np.load(folder / "results.npz") as f:
        np.testing.assert_array_equal(f["grid"], K)
        if "T" in f:
            np.testing.assert_array_equal(f["T"], T)
        return info, {key: f[key] for key in info["scores"]}


def render(path, y, curves, series, pack):
    colors = ["#005f73", "#c44a1d", "#8370aa"]
    black = "#172b39"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": black,
            "text.color": black,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(
        3, 2, figsize=(13.2, 10.4), gridspec_kw={"height_ratios": [1.35, 1, 1]}
    )
    for i, ax in enumerate(axes.flat):
        ax.grid(axis="y", lw=0.45, alpha=0.4)
        ax.set_axisbelow(True)
        if i < 4:
            ax.set_xlabel("k (Å⁻¹)")
    for ax, n, title in zip(
        axes[0],
        [13, 79],
        ["a    First shell  ·  13 atoms", "b    Extended cluster  ·  79 atoms"],
        strict=True,
    ):
        ax.set_title(title, loc="left")
        ax.plot(K, y[-1], color=black, lw=2.7, label="Cu foil")
        ax.plot(
            K, K**2 * series[f"atomx_{n}"][-1], color=colors[0], lw=1.7, label="atomx"
        )
        ax.plot(
            K,
            K**2 * series[f"feff_{n}"][-1],
            color=colors[1],
            lw=1.7,
            ls="--",
            label="FEFF10" + (" SCF" if n == 79 else ""),
        )
        ax.set_ylabel("k²χ (Å⁻²)")
        ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
        ax.set_ylim(-4.9, 6.2)
    ax = axes[1, 0]
    ax.set_title("c    Residual to experiment  ·  79 atoms", loc="left")
    for j, (key, label) in enumerate(
        [
            ("atomx_79", "Interstitial GW"),
            ("feff_79", "FEFF10 SCF"),
            ("gas_79", "Single pole"),
        ]
    ):
        ax.plot(K, series[key][-1] * K**2 - y[-1], color=colors[j], label=label, lw=1.5)
    ax.axhline(0, color=black, lw=0.6)
    ax.set_ylabel("Δ(k²χ) (Å⁻²)")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    ax.margins(y=0.28)
    ax = axes[1, 1]
    ax.set_title("d    Electronic loss only  ·  intensity mean free path", loc="left")
    for i, (tag, label) in enumerate(
        [
            ("ip16_32", "Interstitial"),
            ("mp16_32", "One 4s per Cu"),
            ("path", "Single pole"),
        ]
    ):
        ax.plot(K, 0.5 / pack[tag + "_electronic"], color=colors[i], label=label)
    ax.set_ylabel("λ (Å)")
    ax.legend(frameon=False, loc="upper left")
    for i, (ax, key, title) in enumerate(
        zip(
            axes[2],
            ["pearson_r", "R"],
            ["e    Signed shape correlation", "f    Squared residual ratio"],
            strict=True,
        )
    ):
        ax.set_title(title + "  ·  79 atoms", loc="left")
        for j, (name, label) in enumerate(
            [
                ("atomx_79", "atomx"),
                ("feff_79", "FEFF10 SCF"),
                ("matched_79", "atomx, paths ≤ 5.5 Å"),
            ]
        ):
            ax.plot(
                T,
                [v[key] for v in curves[name]],
                ".-",
                color=colors[j],
                label=label,
                ms=6,
            )
        ax.set_xlabel("Cu foil temperature (K)")
        ax.set_ylabel("Pearson r" if i == 0 else "R")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Cu K EXAFS    /    Fixed energy and amplitude",
        x=0.06,
        y=0.988,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.951,
        "a–d   293 K     •     e–f   11–293 K, fixed lattice     •     k = 3–9 Å⁻¹     •     No fitted shift or scale",
        fontsize=11,
    )
    fig.text(
        0.06,
        0.012,
        "Kuzmin Cu foil  ·  Zenodo 15127434       |       atomx full scattering with path covariance through 4 legs and half-length 5.5 Å       |       FEFF 10.0.0",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.034, 1, 0.94), h_pad=1.5, w_pad=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report(work, feff, transfer, extent, archive, out):
    out.mkdir(exist_ok=True)
    y = temp.targets(archive)
    pack = {"k": K, "temperatures": T}
    stats = {
        "observable": "k²χ, E0 8981 eV, original amplitude, 3–9 Å⁻¹ step 0.1",
        "reference": dict(zip(temp.MEMBERS, temp.DIGESTS, strict=True)),
        "inputs": {},
        "radial": {},
        "convergence": {},
    }

    def read(name):
        path = work / name
        stats["inputs"][name] = foil.sha256(path)
        with np.load(path) as f:
            return dict(f)

    scores = {}

    def add(name, x):
        pack["chi_" + name] = x
        scores[name] = measure(x, y[-1])

    def compare(name, x, z):
        stats["convergence"][name] = float(np.max(abs(x - z)))

    stats["feff"], control = verify_archive(feff)
    stats["transfer"], ft = verify_archive(transfer)
    stats["extent"], et = verify_archive(extent)
    for key, chi in control.items():
        scores[key] = measure(chi, y[-1])
        for m, value in stats["feff"]["scores"][key].items():
            np.testing.assert_allclose(scores[key][m], value, rtol=0, atol=1e-12)
    fields = read("current.npz")
    stats["scf"] = json.loads(fields.pop("metadata").item())
    pack.update(fields)
    stats["optical"] = {}
    optics = {
        "12": "opt12/elf.npz",
        "16": "opt16/elf.npz",
        "wide_elf": "optwide/elf.npz",
        "wide_n32": "optwide/n32.npz",
    }
    for tag, file in optics.items():
        data = read(file)
        stats["optical"][tag] = json.loads(data.pop("metadata").item())
        pack.update({"opt_" + tag + "_" + key: value for key, value in data.items()})
    stats["self_energy"] = {}
    phase = {}
    for tag in (
        "path",
        "mp12_32",
        "mp16_32",
        "mp16_64",
        "ip12_32",
        "ip16_32",
        "ip16_64",
        "wide_elf",
        "wide_n32",
    ):
        file = "phases.npz" if tag == "path" else tag + ".npz"
        a = read(file)
        phase[tag] = stats["inputs"][file]
        np.testing.assert_array_equal(a["k"], K)
        if a["fields_sha256"] != stats["inputs"]["current.npz"]:
            raise ValueError("mismatched SCF inputs")
        if tag != "path":
            opt = optics[tag if tag.startswith("wide") else tag[2:4]]
            if a["optical_sha256"] != stats["inputs"][opt]:
                raise ValueError("mismatched optical input")
        stats["radial"][tag] = max(
            float(np.max(abs(np.sin(x - a["spin_" + key[5:]][::30]))))
            for key, x in a.items()
            if key.startswith("fine_")
        )
        if not stats["radial"][tag] < 1e-3:
            raise ArithmeticError("radial refinement")
        stats["self_energy"][tag] = dict(
            kf_bohr_inv=float(a["kf"]),
            sigma_Ha_real=a["sigma_Ha"].real[::10].tolist(),
            sigma_Ha_imag=a["sigma_Ha"].imag[::10].tolist(),
            lambda_A=(0.5 / a["electronic"][::10]).tolist(),
        )
        pack.update({tag + "_" + key: x for key, x in a.items()})
    residuals = []

    def load_path(tag, s, t=293, lmax=12):
        data = read(f"{tag}/s{s}_{t}_{lmax}.npz")
        if data["phase_sha256"] != phase[tag] or (
            data["temperature"],
            data["lmax"],
            data["shell"],
        ) != (t, lmax, s):
            raise ValueError("incompatible scattering snapshot")
        residuals.append(data["residual"])
        np.testing.assert_allclose(data["exact"][0], data["leg"][0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            data["corrected"],
            data["full"] + (data["exact"] - data["leg"]).sum(0),
            atol=1e-13,
            rtol=0,
        )
        if t == 293:
            pack.update({f"{tag}_{s}_{lmax}_{key}": x for key, x in data.items()})
        return data

    raw = read("s2.npz")
    if raw["phase_sha256"] != phase["path"]:
        raise ValueError("ablation phases")
    for key, value in raw.items():
        if key.endswith("_residual"):
            residuals.append(value)
            name = key[:-9]
            add(name, raw[name])
            add(name + "_single", raw[name + "_single"])
    compare("8_to_16_sites", raw["solid"], raw["small_cell"])
    np.testing.assert_array_equal(raw["solid"], load_path("path", 2)["full"])
    series = {
        "feff_13": ft["feff13_debye"],
        "feff_79": ft["feff6_scf_debye"],
        "feff_extended": et["feff6_scf_extent"],
    }
    for data in (transfer, extent):
        with np.load(data / "results.npz") as f:
            np.testing.assert_array_equal(f["T"], T)
    for s in (2, 10):
        n = SIZES[s]
        np.testing.assert_array_equal(
            series[f"feff_{n}"][-1],
            control["feff13_debye" if s == 2 else "feff6_scf_debye"],
        )
        for tag, label in [("path", "gas"), ("ip16_32", "atomx")]:
            rows = [load_path(tag, s, t) for t in T]
            series[f"{label}_{n}"] = np.stack([v["corrected"] for v in rows])
            if tag == "ip16_32":
                series[f"matched_{n}"] = np.stack([v["exact"].sum(0) for v in rows])
                series[f"leg_{n}"] = np.stack([v["full"] for v in rows])
                add(f"single_{n}", rows[-1]["single"])
        for tag in phase:
            if tag in ("mp12_32", "mp16_64") and s == 10:
                continue
            c = load_path(tag, s)
            name = f"{tag}_{n}"
            add(name, c["corrected"])
            add(name + "_leg", c["full"])
            add(name + "_matched", c["exact"].sum(0))
            if tag in ("ip16_32", "mp16_32", "path"):
                fine = load_path(tag, s, lmax=14)
                compare(name + "_lmax", c["corrected"], fine["corrected"])
                add(name + "_l14", fine["corrected"])
            else:
                ref = "mp16_32" if tag.startswith("mp") else "ip16_32"
                compare(
                    name + "_vs_" + ref, c["corrected"], load_path(ref, s)["corrected"]
                )
        compare(
            f"wide_{n}_32_to_72", pack[f"chi_wide_elf_{n}"], pack[f"chi_wide_n32_{n}"]
        )
    for tag, shells in [("path", list(SIZES)), ("ip16_32", [8, 10])]:
        last = None
        for s in shells:
            x = load_path(tag, s)
            add(f"{tag}_shell{SIZES[s]}", x["corrected"])
            add(f"{tag}_shell{SIZES[s]}_leg", x["full"])
            if last is not None:
                compare(f"{tag}_to_{SIZES[s]}_sites", last, x["corrected"])
            last = x["corrected"]
    ext = read("extent.npz")
    np.testing.assert_array_equal(ext["T"], T)
    np.testing.assert_array_equal(ext["grid"], K)
    if ext["phase_sha256"] != phase["ip16_32"]:
        raise ValueError("wrong extent source")
    np.testing.assert_array_equal(ext["count"], np.tile([78, 732, 1116], (len(T), 1)))
    series["matched_extended"] = ext["exact"].sum(1)
    series["atomx_extended"] = (
        series["leg_79"] + series["matched_extended"] - ext["leg"].sum(1)
    )
    pack.update({"extent_" + key: x for key, x in ext.items()})
    stats["max_residual"] = float(np.max(residuals))
    if not stats["max_residual"] <= 1e-9 or any(
        not x < 0.005
        for label, x in stats["convergence"].items()
        if label.endswith("_lmax")
    ):
        raise ArithmeticError("FMS numerical gate")
    curves = {
        key: [measure(row, ref) for row, ref in zip(rows, y, strict=True)]
        for key, rows in series.items()
    }
    stats.update(
        scores_293=scores,
        temperatures_K=T.tolist(),
        temperature_scores=curves,
        transfer_average={},
        wins_K={},
    )
    for key, points in curves.items():
        scores[key] = points[-1]
        stats["transfer_average"][key] = {
            k: float(np.mean([x[k] for x in points[:-1]])) for k in ("pearson_r", "R")
        }
        if not key.startswith("feff_"):
            pack["series_" + key] = series[key]
            other = curves["feff_" + key.split("_")[-1]]
            stats["wins_K"][key] = [
                int(t) for t, x, z in zip(T, points, other, strict=True) if wins(x, z)
            ]

    # Difference spectra isolate the temperature dependence from a large
    # common background. None of these diagnostics is a fitted scale.
    def cooling_ratio(weighted):
        norm = np.linalg.norm(weighted[:, K >= 6], axis=1)
        return float(norm[0] / norm[-1])

    stats["cooling"] = {"experimental_ratio": cooling_ratio(y)}
    for name, values in series.items():
        stats["cooling"][name] = dict(
            ratio=cooling_ratio(values * K**2),
            difference=measure(values[0] - values[-1], y[0] - y[-1]),
        )
    stats["gates"] = {
        "old": scores["atomx_13"]["pearson_r"] >= 0.8
        and scores["atomx_13"]["R"] < scores["feff13_cold"]["R"],
        "first_shell": wins(scores["atomx_13"], scores["feff_13"]),
        "extended": wins(scores["atomx_79"], scores["feff_79"]),
        "extended_6A": wins(scores["atomx_extended"], scores["feff_extended"]),
        "cluster_converged": stats["convergence"]["ip16_32_to_79_sites"] < 0.005,
    }
    sources = [
        *(
            ROOT / "scripts" / f"cu_k_{name}.py"
            for name in (
                "lapw",
                "fields",
                "solid",
                "disorder",
                "empty",
                "optical",
                "path_extent",
                "feff",
                "temperature",
                "feff_extent",
            )
        ),
        ROOT / "scripts/excited_cu_score.py",
        Path(__file__).resolve(),
        Path(__file__).with_name("replay.sh").resolve(),
    ]
    sources.extend(
        ROOT / ("src/atomx/" + file + ".py")
        for file in [
            "constants",
            "scattering/real_space",
            "scattering/closed_paths",
            "scattering/debye",
            "scattering/electron_gas",
            "scattering/many_pole",
            "angular/spinor_harmonics",
            "angular/wigner",
            "numerics/shooting/dirac_continuum",
            "numerics/shooting/dirac_coulomb",
            "numerics/shooting/dirac_integrator",
            "numerics/shooting/grid",
            "numerics/shooting/spline",
        ]
    )
    stats["source_sha256"] = {
        str(f.relative_to(ROOT)): foil.sha256(f) for f in sorted(sources)
    }
    np.savez_compressed(out / "results.npz", **pack)
    with (out / "predictions.csv").open("w", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        names = [name for name in series if not name.startswith("feff_")]
        w.writerow(["T_K", "k_inv_A", *["chi_" + k for k in names]])
        for j, t in enumerate(T):
            for i, k in enumerate(K):
                w.writerow([t, k, *[series[name][j, i] for name in names]])
    render(out / "spectra.png", y, curves, series, pack)
    stats["outputs"] = {
        f: foil.sha256(out / f)
        for f in ("results.npz", "predictions.csv", "spectra.png")
    }
    (out / "metrics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(stats["gates"])
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "feff", "transfer", "extent", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--archive", type=Path, default=foil.ARCHIVE)
    args = p.parse_args()
    report(**vars(args))
