"""Replot measured La films and the unshifted periodic-hole trial."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_response import la as experiment

HERE = Path(__file__).resolve().parent
INK = "#183348"
GRAY = "#576b78"
TRACES = {
    "local": ("Fragment", "#807199", "--"),
    "center": ("PBE centroid", "#94610a", ":"),
    "static": ("PBE first moment", "#2481ba", "-."),
    "bath": ("PBE + bath", "#007565", "-"),
    "fine": ("Bath, finer grid", "#bd4526", (0, (5, 1.5))),
}


def plot_curves(ax, tag, film, data):
    meta, x, y = data
    if meta["license"] != "CC-BY-4.0" or not all(
        meta[k] == film[k] for k in ("id", "sha256", "data_sha256")
    ):
        raise ValueError("changed experiment")
    area = experiment.rixs.trapezoid
    ax.plot(x, y / area(y, x), ".", ms=3.8, color=INK, label="Measured film", zorder=5)
    for key, (label, color, style) in TRACES.items():
        item = film["models"][key]
        profile = np.array(item["normalized_profile"])
        np.testing.assert_allclose(area(profile, x), 1, atol=1e-10, rtol=0)
        for k, value in experiment.compare(x, y, profile).items():
            np.testing.assert_allclose(value, item["absolute"][k], atol=1e-10, rtol=0)
        ax.plot(
            x,
            profile,
            ls=style,
            color=color,
            lw=2.1 if key == "bath" else 1.65,
            label=label,
        )
    ax.set_title(tag.upper(), loc="left")
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Intensity (1/eV)")
    ax.set_xticks([18, 18.5, 19, 19.5, 20])


def main():
    data = json.loads(HERE.joinpath("la.json").read_bytes())
    raw = experiment.rixs.films(experiment.rixs.records())
    films = data["films"]
    if data["summary"]["transfer_difference_eV"]["fine"] <= 0.010:
        raise ValueError("review cutoff warning")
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
        2,
        height_ratios=[1, 1, 0.8],
        left=0.07,
        right=0.98,
        top=0.85,
        bottom=0.11,
        hspace=0.59,
        wspace=0.2,
    )
    axes = [fig.add_subplot(grid[i // 2, i % 2]) for i in range(4)]
    for ax, (tag, film) in zip(axes, films.items(), strict=True):
        plot_curves(ax, tag, film, raw[tag])
    top = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, top)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.922),
        frameon=False,
        handlelength=2.4,
    )
    x = np.arange(len(films))
    for j, label in enumerate(
        ["Calculated intensity in window (%)", "Pearson r in original window"]
    ):
        ax = fig.add_subplot(grid[2, j])
        for i, (key, (_, color, _)) in enumerate(TRACES.items()):
            entries = [f["models"][key] for f in films.values()]
            values = [
                100 * d["window_fraction"] if j == 0 else d["absolute"]["r"]
                for d in entries
            ]
            ax.bar(x + 0.15 * (i - 2), values, width=0.135, color=color)
        ax.set_xticks(x, [k.upper() for k in films])
        ax.set_title(label, loc="left")
        ax.axhline(0, color=INK, lw=0.8)
    fig.text(
        0.07, 0.956, "La N₄,₅ RIXS  /  Periodic ligand holes", size=21, weight="bold"
    )
    fig.text(
        0.07,
        0.929,
        "Four measured films and five calculations at 101.8 eV incident energy. No energy shifts. Unit area over the 214 recorded points.",
        size=12,
        color=GRAY,
    )
    fig.text(
        0.07,
        0.052,
        "The ordered La₂CuO₄ prototype uses each film’s lattice constants. The oxygen-hole energies and radial expansion have not converged.",
        size=11,
        color="#9f4023",
        weight="bold",
    )
    fig.text(
        0.07,
        0.024,
        "Measurements from K. Siewierska et al., Zenodo 17701942 (CC BY 4.0), Fig. 1B. Periodic PBE at 50 Ha, finer grid at 65 Ha. No fitted profiles.",
        size=10,
        color=GRAY,
    )
    fig.savefig(HERE / "films.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
