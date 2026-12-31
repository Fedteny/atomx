"""Unshifted La N4,5 RIXS and signed emission-line errors against SRD 128."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_response import la

HERE = Path(__file__).resolve().parent
INK = "#163246"
MUTED = "#546b7d"
TEAL = "#007973"
BLUE = "#4458ae"
ORANGE = "#c34e12"
PALE = "#fdf1e9"
LIGHT = "#e4ebf0"
ELEMENTS = ("Sr", "Pd", "Cd", "Xe", "Ba")


def read(name):
    return json.loads((HERE / f"{name}.json").read_bytes())


def films(axes):
    raw = la.rixs.films(la.rixs.records())
    latest = read("la")
    if any(latest["summary"][k]["basis_ok"] for k in ("screened", "hole")):
        raise ValueError("Review La basis convergence label")
    prior = read("../nist_response/la")["results"]["100"]["films"]
    for j, (ax, tag) in enumerate(zip(axes, la.LATTICE, strict=True)):
        row = latest["films"][tag]
        meta, x, y = raw[tag]
        if meta["license"] != "CC-BY-4.0" or any(
            row[k] != meta[k] or prior[tag][k] != meta[k]
            for k in ("id", "sha256", "data_sha256")
        ):
            raise ValueError("RIXS source changed")
        measured = y / la.rixs.trapezoid(y, x)
        ax.plot(x, measured, ".", ms=3.6, c=INK, label="Film data", zorder=4)
        models = row["models"]
        for model, style, c, label in [
            (prior[tag]["finite"], "--", BLUE, "Previous O²⁻ cloud"),
            (models["screened"], "-", TEAL, "La–O transfer + screening"),
            (models["hole"], ":", ORANGE, "4f located with a 5p hole"),
        ]:
            p = np.asarray(model["normalized_profile"])
            np.testing.assert_allclose(la.rixs.trapezoid(p, x), 1, atol=1e-10, rtol=0)
            scores = la.compare(x, y, p)
            for k in ("r", "R"):
                np.testing.assert_allclose(
                    scores[k], model["absolute"][k], atol=1e-10, rtol=0
                )
            ax.plot(x, p, style, lw=2.2, color=c, label=label)
        ax.set_title(tag.upper(), loc="left", weight="bold")
        ax.set_xlabel("Energy loss (eV)")
        ax.set_xticks([18, 19, 20])
        ax.set_xlim(x.min(), x.max())
        if j == 0:
            ax.set_ylabel("Intensity (1/eV)")
        else:
            ax.tick_params(labelleft=False)
        for key, color, ytext in (("screened", TEAL, 0.95), ("hole", ORANGE, 0.82)):
            fraction = models[key]["window_fraction"]
            score = models[key]["absolute"]["r"]
            ax.text(
                0.98,
                ytext,
                f"r = {score:.3f}   ·   {fraction:.1%}".replace("-", "−"),
                transform=ax.transAxes,
                ha="right",
                va="top",
                c=color,
                weight="bold",
                fontsize=9.8,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )
    top = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(0, top * 1.10)


def zero(ax):
    ax.axhline(0, color=INK, lw=1, zorder=0)
    ax.set_ylabel("Error (eV)")


def lm(axes):
    data = read("lm")
    report = data["report"]
    bad = [
        (e, line)
        for e, v in report["predicted_eV"].items()
        for line, drift in v["changes_eV"]["radial"].items()
        if abs(drift) >= 0.01
    ]
    if report["numerical_pass"] or sorted(bad) != [("Ba", "L2M1"), ("Ba", "L3M1")]:
        raise ValueError("Review Ba convergence label")
    channels = ("L1M2", "L1M3", "L2M1", "L3M1")
    labels = ("L₁M₂", "L₁M₃", "L₂M₁", "L₃M₁")
    where = np.arange(20)
    ax = axes[0]
    ax.axvspan(15.5, 19.5, facecolor=PALE, zorder=-3)
    for pos in range(4, 20, 4):
        ax.axvline(pos - 0.5, color=LIGHT)
    for j, e in enumerate(ELEMENTS):
        ax.text(
            j * 4 + 1.5,
            0.95,
            e,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            weight="bold",
            color=ORANGE if e == "Ba" else INK,
        )
    measurements = data["observations"]
    unc = [
        measurements[e]["lines"][k]["direct_unc_eV"] for e in ELEMENTS for k in channels
    ]
    ax.errorbar(
        where,
        np.zeros(20),
        yerr=unc,
        color=MUTED,
        fmt="none",
        capsize=2,
        lw=1.3,
        label="Direct uncertainty",
    )
    for panel in axes:
        zero(panel)
    for k, c, m, shift, title in [
        ("bare", MUTED, "^", -0.18, "Relaxed hole"),
        ("atomx", TEAL, "o", 0, "Hole + correlation"),
        ("NIST", BLUE, "s", 0.18, "NIST Theory"),
    ]:
        errors = report["errors_eV"][k]
        series = np.array([errors[e][line] for e in ELEMENTS for line in channels])
        np.testing.assert_allclose(np.abs(series).mean(), report["scores"][k]["mae_eV"])
        ax.plot(where + shift, series, m, ms=5.8, color=c, label=title)
        for axis, line in zip(axes[1:], ("M", "L"), strict=True):
            values = np.array([errors[e][line] for e in ELEMENTS])
            axis.plot(np.arange(5) + shift, values, m, ms=6.3, color=c)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.14)
    ax.set_xlim(-0.5, 19.5)
    ax.set_xticks(where, labels * 5, rotation=50, ha="right", fontsize=9)
    ax.set_title("20 line energies", loc="left")
    for panel, name in zip(axes[1:], ("L₁M₃ − L₁M₂", "L₂M₁ − L₃M₁"), strict=True):
        panel.set_title(name, loc="left")
        panel.set_xticks(range(5), ELEMENTS)
        panel.set_xlim(-0.5, 4.5)


def mixed(axes):
    report = read("mixed")["report"]
    for axis, key, label in zip(
        axes,
        ("KL2", "KL3", "centroid", "splitting"),
        ("KL₂", "KL₃", "(KL₂ + 2 KL₃) / 3", "KL₃ − KL₂"),
        strict=True,
    ):
        zero(axis)
        for stage, c, marker, shift, name in [
            ("original", MUTED, "^", -0.24, "Original"),
            ("static", ORANGE, "D", -0.08, "Static Breit response"),
            ("mixed", TEAL, "o", 0.08, "Including mixed term"),
            ("NIST", BLUE, "s", 0.24, "NIST Theory"),
        ]:
            names = ("Xe", "Ba", "Cd")
            values = [
                report["energies_eV"][stage][e][key] - report["direct_eV"][e][key]
                for e in names
            ]
            axis.plot(np.arange(3) + shift, values, marker, ms=7, color=c, label=name)
        axis.set_xlim(-0.5, 2.5)
        axis.set_title(label, loc="left")
        axis.set_xticks(range(3), names)
        if key != "splitting":
            axis.set_ylim(-1.54, 0.55)
        else:
            axis.set_ylim(-0.76, 0.09)


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd8df",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": LIGHT,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(figsize=(16, 12), facecolor="white")
    grid = fig.add_gridspec(
        3, 4, left=0.061, right=0.984, top=0.892, bottom=0.085, wspace=0.38, hspace=0.88
    )
    a = [fig.add_subplot(grid[0, j]) for j in range(4)]
    b = [
        fig.add_subplot(grid[1, :2]),
        fig.add_subplot(grid[1, 2]),
        fig.add_subplot(grid[1, 3]),
    ]
    c = [fig.add_subplot(grid[2, j]) for j in range(4)]
    films(a)
    lm(b)
    mixed(c)
    fig.text(
        0.06,
        0.964,
        "Unshifted spectra and signed emission errors",
        weight="bold",
        fontsize=20,
    )
    for axes, title in [
        (a, "A    La N₄,₅ RIXS    /    214 points per film"),
        (b, "B    L → M emission    /    model − Direct"),
        (c, "C    Kα emission    /    model − Direct"),
    ]:
        top = axes[0].get_position().y1 + 0.042
        fig.text(0.06, top, title, weight="bold", va="center", fontsize=13)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="center right",
            bbox_to_anchor=(0.99, top),
            ncol=4,
            fontsize=10.3,
            handlelength=1.7,
            columnspacing=1.3,
        )
    fig.text(
        0.061,
        a[0].get_position().y0 - 0.054,
        "Labels show Pearson r and the fraction of predicted intensity inside the experimental window before area normalization.",
        color=MUTED,
        fontsize=10.2,
    )
    fig.text(
        0.06,
        0.035,
        "RIXS data from K. Siewierska et al., Zenodo 17701942 (CC BY 4.0), Fig. 1B. All curves normalized to the measured window. Emission references from NIST SRD 128.",
        color=MUTED,
        fontsize=10.1,
    )
    fig.text(
        0.06,
        0.012,
        "La fragment failed basis convergence. Ba L₂M₁ and L₃M₁ in the shaded group failed the 10 meV radial-grid test.",
        color=ORANGE,
        weight="bold",
        fontsize=10.2,
    )
    fig.savefig(HERE / "validation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
