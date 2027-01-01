"""Plot signed wavenumber errors and two of six N2 RIXS spectra."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics import rixs_n2 as r

HERE = Path(__file__).resolve().parent
INK, RED, BLUE, GREEN = "#182e46", "#b75525", "#3067aa", "#057969"


def render(path):
    data = json.loads((HERE / "transfer.json").read_text())["results"]
    gw = json.loads((HERE / "ce_ion.json").read_text())["results"][-1]
    assert (gw["ns"], gw["lmax"], gw["cutoff_Ha"]) == (100, 20, 3200.0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    fig.subplots_adjust(
        left=0.105, right=0.978, top=0.82, bottom=0.16, wspace=0.285, hspace=0.66
    )
    fig.text(
        0.048,
        0.935,
        "Ce excitation energies and vibrational RIXS",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.048,
        0.886,
        "Signed error relative to experiment    /    Green band marks the ±1% target",
        color=INK,
        size=11,
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#ccd5df")
        ax.grid(axis="x", lw=0.65, color="#e3e9ec")
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=9)
    for ax, title, xlim in zip(
        axes[0],
        ["Ce IV    /    NIST ASD", "Ce:YAG    /    Second crystal, 0.5 at.% Ce"],
        [(-14, 2), (-10, 57)],
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=10)
        ax.set_xlim(*xlim)
        ax.axvspan(-1, 1, color="#d7ede2", zorder=-1)
        ax.axvline(0, lw=0.85, color=GREEN)
        ax.xaxis.set_major_formatter("{x:.0f}%")
    ax = axes[0, 0]
    for node, label, marker, color in [
        (data["df-50"], "DF", "o", RED),
        (data["gw-50"], "GW (50)", "s", BLUE),
        (gw, "GW (100)", "D", GREEN),
    ]:
        lines = list(node["lines"].values())
        ax.plot(
            [100 * m["relative"] for m in lines],
            [2, 1, 0],
            marker,
            color=color,
            ms=6,
            label=label,
        )
    ax.set_yticks(
        [2, 1, 0],
        [f"{1e7 / m['observed_cm1']:.3f} nm" for m in data["df-50"]["lines"].values()],
    )
    ax.set_ylim(-0.5, 2.5)
    ax = axes[0, 1]
    for route, model, label, marker, color in [
        ("df", "o8", "DF + O₈", "o", RED),
        ("df", "induced", "DF + host", "s", BLUE),
        ("gw", "induced", "GW + host", "D", GREEN),
    ]:
        row = data[route + "-50"]["yag"][model]["yag-assylbayev-2025"]
        ax.plot(
            100 * np.array(row["relative"]),
            [1, 0],
            marker,
            color=color,
            ms=6,
            label=label,
        )
    ax.set_yticks([1, 0], ["≈2.7 eV", "≈3.65 eV"])
    ax.set_ylim(-0.5, 1.5)
    for ax in axes[0]:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            frameon=False,
            ncol=3,
            fontsize=9,
            handletextpad=0.3,
        )
    x, y = r.read_data()
    keep = (x >= -0.25) & (x <= 3)
    nominal = r.predict(x)
    thick = next(
        m
        for name, m, _ in r._response_spectra(x, True, 1601, 20, 32)
        if name == "thick_pre"
    )
    for i, ax in zip([1, 0], axes[1], strict=True):
        ax.set_title(
            f"N₂   /   {r.INCIDENT[i]:.2f} eV",
            loc="left",
            weight="bold",
            color=INK,
            pad=10,
        )
        a, b = [r.correlations(x, y, m)[i] for m in (nominal, thick)]
        ax.set_title(
            f"r   {a:.3f} → {b:.3f}",
            loc="right",
            color=GREEN if b > a else RED,
            fontsize=11,
            pad=10,
        )
        for z, color, fmt, name in [
            (nominal, RED, "--", "Nominal KH"),
            (thick, GREEN, "-", "Thick limit, elastic zero"),
            (y, INK, "o", "Experiment"),
        ]:
            v = z[i, keep]
            ax.plot(x[keep], v / v.max(), fmt, color=color, lw=1.65, ms=2.5, label=name)
        ax.set_xlim(-0.25, 3)
        ax.set_ylim(-0.1, 1.08)
        ax.set_xlabel("Energy loss (eV)", color=INK)
    axes[1, 0].set_ylabel("Intensity / scan maximum", color=INK)
    axes[1, 1].legend(
        loc="upper left", bbox_to_anchor=(0.22, 1), fontsize=8, frameon=False
    )
    fig.text(
        0.048,
        0.036,
        "Ce:YAG   Assylbayev et al., Crystals 15, 683 (2025)    •    N₂   Kjellsson et al., Phys. Rev. A 103, 022812 (2021), Fig. 3, digitized   ·   CC BY 4.0",
        size=9,
        color=INK,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render(HERE / "comparison.png")
