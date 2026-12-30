"""Plot the unchanged foil data and compare the two frozen model predictions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil


def draw(output):
    root = Path(__file__).resolve().parent
    csv = root.parent / "exafs/six_temperatures.csv"
    data = json.loads((root / "residuals.json").read_text())
    if foil.sha256(csv) != data["csv"] or list(series.DIGESTS) != list(
        data["experiments"]
    ):
        raise ValueError("input data changed")
    table = np.loadtxt(csv, delimiter=",", skiprows=1)
    warm = table[table[:, 0] == 293]
    k = foil.GRID
    np.testing.assert_array_equal(k, warm[:, 1])
    temp = series.T
    y = series.targets(foil.ARCHIVE)[-1]
    navy, green, red, grey = "#142c43", "#097b78", "#bd501a", "#60768a"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.edgecolor": "#a4b4be",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": grey,
            "ytick.color": grey,
            "font.size": 9,
        }
    )
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.75))
    fig.subplots_adjust(left=0.066, right=0.987, bottom=0.20, top=0.76, wspace=0.33)
    fig.text(
        0.036,
        0.90,
        "Cu K edge    /    Where the two calculations differ from the foil",
        fontsize=15,
        weight="bold",
    )
    for a, title in zip(
        ax,
        ["293 K  ·  high k", "Residual gap by window", "High-k residual gap by term"],
        strict=True,
    ):
        a.set_title(title, loc="left", fontsize=11, weight="bold", color=navy, pad=10)
        a.axhline(0, color="#adbfc8", lw=0.8)
        a.grid(axis="y", lw=0.6, color="#dce4e9")
        a.set_axisbelow(True)
    high = k >= 7
    for i, (z, label, color) in enumerate(
        [
            (y, "Foil", navy),
            (warm[:, 2] * k**2, "atomx", green),
            (warm[:, 4] * k**2, "FEFF10", red),
        ]
    ):
        ax[0].plot(
            k[high],
            z[high],
            color=color,
            label=label,
            marker="o" if not i else None,
            ls="--" if i == 2 else "-",
            ms=3,
            lw=1.7,
        )
    ax[0].set(xlabel="k  (Å⁻¹)", ylabel="k²χ  (Å⁻²)", xlim=(7, 9))
    for window, label, color in [("full", "3–9 Å⁻¹", green), ("high", "7–9 Å⁻¹", red)]:
        rows = [data[window]["temperatures"][str(t)] for t in temp]
        gap = [v["R"][0] - v["R"][1] for v in rows]
        ax[1].plot(temp, gap, "o-", color=color, ms=3.5, lw=1.7, label=label)
    for key, label, color in [
        ("delta_amplitude", "Amplitude", red),
        ("delta_angle", "Direction", green),
    ]:
        ax[2].plot(
            temp, [v[key] for v in rows], "o-", color=color, label=label, ms=3.5, lw=1.7
        )
    ax[2].plot(temp, gap, ls="--", color=navy, label="Net", lw=1.5)
    for a in ax[1:]:
        a.set(
            xlabel="Temperature  (K)",
            ylabel="ΔR  (atomx − FEFF10)",
            xlim=(0, 305),
            xticks=[11, 100, 200, 293],
            ylim=(-0.05, 0.07),
        )
    for a in ax:
        a.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=3,
            frameon=False,
            fontsize=8.4,
            columnspacing=1,
            handlelength=1.7,
        )
    fig.savefig(output, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
