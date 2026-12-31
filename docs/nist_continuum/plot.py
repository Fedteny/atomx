"""Plot unshifted La N4,5 RIXS from the committed scan and prediction archives."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_response import la

HERE = Path(__file__).resolve().parent
INK = "#132f44"
GRAY = "#566b7c"
MODELS = [
    ("border1", "22 charges, one radial", "#687e91", "--", "^"),
    ("periodic1", "Ewald, one radial", "#5c4bad", ":", "s"),
    ("periodic3", "Ewald, three radials", "#007b76", "-", "o"),
    ("periodic3_active", "Ewald 3, shell first", "#bf4b0d", "-.", "D"),
    (
        "periodic3_unscreened",
        "Ewald 3, no static RPA",
        "#bd368a",
        (0, (4, 2, 1, 2)),
        "v",
    ),
]


def spectra(axes, scans):
    raw = la.rixs.films(la.rixs.records())
    for ax, tag in zip(axes, la.LATTICE, strict=True):
        meta, x, y = raw[tag]
        film = scans[tag]
        if meta["license"] != "CC-BY-4.0" or any(
            meta[k] != film[k] for k in ("id", "data_sha256", "sha256")
        ):
            raise ValueError("experimental source drift")
        measured = y / la.rixs.trapezoid(y, x)
        ax.plot(x, measured, ".", ms=3.8, c=INK, zorder=5, label="Film data")
        for key, label, color, style, _ in MODELS:
            item = film["models"][key]
            p = np.array(item["normalized_profile"])
            np.testing.assert_allclose(la.rixs.trapezoid(p, x), 1, atol=1e-10, rtol=0)
            for k, score in la.compare(x, y, p).items():
                np.testing.assert_allclose(
                    score, item["absolute"][k], atol=1e-10, rtol=0
                )
            ax.plot(
                x,
                p,
                linestyle=style,
                c=color,
                lw=2.1 if key == "periodic3" else 1.8,
                label=label,
            )
        ax.set_title(tag.upper(), loc="left")
        ax.set_xlim(x.min(), x.max())
        ax.set_xticks([18, 18.5, 19, 19.5, 20])
        ax.set_ylabel("Intensity (1/eV)")
        ax.set_xlabel("Energy loss (eV)")
    for ax in axes:
        ax.set_ylim(0, max(a.get_ylim()[1] for a in axes))


def comparisons(axes, scans):
    x = np.arange(len(la.LATTICE))
    for j, (key, _, color, _, marker) in enumerate(MODELS):
        items = [scans[tag]["models"][key] for tag in la.LATTICE]
        for ax, values in zip(
            axes,
            (
                [item["d1_error_eV"] for item in items],
                [item["window_fraction"] * 100 for item in items],
                [item["absolute"]["r"] for item in items],
            ),
            strict=True,
        ):
            ax.plot(x + 0.14 * (j - 2), values, marker, color=color, ms=7)
    for ax, title in zip(
        axes,
        (
            "³D₁ centroid − reported position (eV)",
            "Calculated intensity in window (%)",
            "Pearson r in measured window",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left")
        ax.set_xticks(x, [tag.upper() for tag in la.LATTICE])
        ax.axhline(0, c=INK, lw=1, zorder=0)
        ax.set_xlim(-0.5, 3.5)
    axes[1].set_ylim(bottom=0)


def main():
    data = json.loads((HERE / "la.json").read_bytes())
    if (
        data["summary"]["periodic3"]["numerical_pass"]
        or max(
            row["models"][k]["window_fraction"]
            for row in data["films"].values()
            for k, *_ in MODELS
        )
        >= 0.30
    ):
        raise ValueError("review convergence annotation")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#bed0da",
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.grid.axis": "y",
            "grid.color": "#e3e9ed",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
        }
    )
    fig = plt.figure(figsize=(14, 11), facecolor="white")
    grid = fig.add_gridspec(
        3,
        1,
        height_ratios=[1, 1, 0.8],
        left=0.075,
        right=0.985,
        top=0.85,
        bottom=0.1,
        hspace=0.55,
    )
    curves = [
        fig.add_subplot(sub)
        for i in (0, 1)
        for sub in grid[i].subgridspec(1, 2, wspace=0.18)
    ]
    points = [fig.add_subplot(sub) for sub in grid[2].subgridspec(1, 3, wspace=0.29)]
    spectra(curves, data["films"])
    comparisons(points, data["films"])
    handles, labels = curves[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles[1:] = [
        Line2D([], [], marker=entry[-1], ls=entry[3], color=entry[2], ms=5.5)
        for entry in MODELS
    ]
    fig.legend(
        handles,
        labels,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.916),
        frameon=False,
        columnspacing=1.20,
        handlelength=2.2,
        fontsize=9.6,
    )
    fig.text(
        0.075,
        0.958,
        "La N₄,₅ RIXS across four cuprate films",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.075,
        0.929,
        "Unshifted energy loss at 101.8 eV incident energy. All curves normalized over the original 214 points per film.",
        color=GRAY,
        fontsize=12,
    )
    fig.text(
        0.075,
        0.046,
        "The calculation with three radial functions failed convergence. Less than 30% of the calculated intensity lies inside the measured window.",
        fontsize=10.8,
        color="#a84b16",
        weight="bold",
    )
    fig.text(
        0.075,
        0.021,
        "Film data from K. Siewierska et al., Zenodo 17701942 (CC BY 4.0), Fig. 1B. Reported ³D₁ positions from Kusch et al., doi.org/10.1038/s41598-026-74863-z.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(HERE / "validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
