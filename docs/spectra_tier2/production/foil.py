"""Plot the independent 11/293 K forward output against the original foil grid."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil

HERE = Path(__file__).resolve().parent


def draw():
    curves = HERE / "forward.csv"
    if (
        foil.sha256(curves)
        != json.loads((HERE / "forward.json").read_text())["csv_sha256"]
    ):
        raise ValueError("changed forward output")
    raw = np.loadtxt(curves, delimiter=",", skiprows=1).reshape(2, 61, -1)
    ref = np.loadtxt(
        HERE.parent / "exafs/six_temperatures.csv", delimiter=",", skiprows=1
    ).reshape(10, 61, -1)[[0, -1]]
    np.testing.assert_array_equal(raw[:, :, :2], ref[:, :, :2])
    np.testing.assert_allclose(raw[:, :, 2], ref[:, :, 2], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(raw[:, :, 2] + raw[:, :, 3], raw[:, :, 4])
    k = foil.GRID
    y = series.targets(foil.ARCHIVE)[[0, -1]]
    m = np.stack((y, k**2 * ref[:, :, 4], k**2 * raw[:, :, 2], k**2 * raw[:, :, 4]))
    navy, teal, grey, red = "#142c43", "#007b76", "#667b91", "#be511c"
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
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 5.1), height_ratios=[2.3, 1], sharex=True
    )
    fig.subplots_adjust(
        left=0.084, right=0.977, bottom=0.21, top=0.80, hspace=0.15, wspace=0.26
    )
    fig.text(
        0.04,
        0.92,
        "Cu foil    /    High-k spectrum and temperature response",
        fontsize=15,
        weight="bold",
    )
    for i, (title, z) in enumerate(
        [("293 K", m[:, 1]), ("11 K − 293 K", m[:, 0] - m[:, 1])]
    ):
        a, b = axes[:, i]
        a.set_title(title, loc="left", fontsize=11, weight="bold", color=navy, pad=9)
        keep = k >= 7
        z = z[:, keep]
        for t in (a, b):
            t.axhline(0, color="#abbcc8", lw=0.8)
            t.grid(axis="y", lw=0.6, color="#dce4e9")
            t.set_axisbelow(True)
            t.set_xlim(7, 9)
        for j, (label, color, style) in enumerate(
            [
                ("Experiment", navy, "o-"),
                ("FEFF10", red, "--"),
                ("Linear", grey, "-"),
                ("With bending", teal, "-"),
            ]
        ):
            a.plot(k[keep], z[j], style, color=color, ms=3, lw=1.6, label=label)
        # Integrating these pointwise terms gives the signed change in R.
        change = ((z[3] - z[0]) ** 2 - (z[2] - z[0]) ** 2) / (z[0] @ z[0])
        b.bar(k[keep], change, width=0.061, color=np.where(change < 0, teal, red))
        b.set_xlabel("k  (Å⁻¹)")
        b.set_xlim(6.95, 9.05)
        b.text(
            0.04,
            0.92,
            f"ΔR = {change.sum():+.5f}",
            ha="left",
            va="top",
            transform=b.transAxes,
            color=navy,
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.83),
        )
    axes[0, 0].set_ylabel("k²χ  (Å⁻²)")
    axes[0, 1].set_ylabel("Δ(k²χ)  (Å⁻²)")
    axes[1, 0].set_ylabel("ΔR per point")
    axes[1, 1].set_ylabel("ΔR per point")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0.015),
        ncol=4,
        frameon=False,
    )
    fig.savefig(HERE / "foil.png", dpi=155, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    draw()
