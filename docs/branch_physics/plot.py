"""Recompute the field-free N2 RIXS overlays from attributed Fig. 3 points."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics import rixs_n2


def render(path):
    x, y = rixs_n2.read_data()
    kh = rixs_n2.predict(x)
    sequential = rixs_n2.predict(x, False)
    a, b = (rixs_n2.correlations(x, y, m) for m in (kh, sequential))
    mask = (x >= -0.25) & (x <= 3.0)
    x = x[mask]
    fig, grid = plt.subplots(2, 3, figsize=(12, 6.9), sharey=True, sharex=True)
    fig.subplots_adjust(
        left=0.072, right=0.984, bottom=0.175, top=0.76, wspace=0.14, hspace=0.44
    )
    ink, teal, orange = "#182c42", "#00796f", "#c65722"
    fig.text(
        0.07,
        0.917,
        "N₂  /  Field-free vibrational RIXS",
        color=ink,
        weight="bold",
        size=20,
    )
    fig.text(
        0.07,
        0.865,
        "Six incident energies    ·    105 points per scan    ·    No energy alignment",
        color=ink,
        size=11,
    )
    handles = []
    for i, ax in enumerate(grid.flat):
        ax.set_xlim(-0.25, 3.0)
        ax.set_ylim(-0.09, 1.1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#aab7c6")
        ax.tick_params(colors="#475b70", labelsize=9)
        ax.set_xticks(np.arange(0.0, 3.01, 0.5))
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color="#dedfe4", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.set_title(
            f"{rixs_n2.INCIDENT[i]:.2f} eV",
            loc="left",
            weight="bold",
            fontsize=11,
            color=ink,
            pad=10,
        )
        ax.set_title(
            f"r  {b[i]:.3f} → {a[i]:.3f}",
            loc="right",
            fontsize=10,
            color=teal if b[i] < a[i] else orange,
            pad=10,
        )
        for arr, c, style, width in [
            (sequential, orange, "--", 1.45),
            (kh, teal, "-", 1.9),
            (y, ink, "o", 0.0),
        ]:
            z = arr[i, mask]
            (line,) = ax.plot(
                x, z / z.max(), style, color=c, lw=width, ms=2.3, markeredgewidth=0.0
            )
            if not i:
                handles.append(line)
    fig.legend(
        handles[::-1],
        ["Experiment", "Coherent KH", "Two-step"],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.966),
        ncol=3,
        frameon=False,
        markerscale=2.0,
        fontsize=10,
    )
    fig.text(0.5, 0.093, "Energy loss (eV)", ha="center", color=ink, fontsize=11)
    fig.text(
        0.012,
        0.465,
        "Intensity / maximum in window",
        ha="center",
        va="center",
        rotation=90,
        color=ink,
    )
    fig.text(
        0.07,
        0.03,
        "Kjellsson et al.  ·  Phys. Rev. A 103, 022812 (2021), Fig. 3 (right)  ·  CC BY 4.0  ·  Digitized markers, display normalization only",
        fontsize=9,
        color="#475b70",
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).with_name("n2.png"))
