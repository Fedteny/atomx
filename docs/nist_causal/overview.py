"""Unshifted measured energies, strength checks, K-line centroids."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_causal import gw_score as data
from scripts.experimental_sources.atomic import SPECIES


def draw(path):
    table = data.scores()["table"]
    mag = data.load("magnetic")["report"]["errors_eV"]
    names = [SPECIES[row["z"]] for row in table[::2]]
    blue, red, green, ink = "#3468a1", "#b24d32", "#007b71", "#153245"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.subplots_adjust(
        left=0.08, right=0.97, bottom=0.13, top=0.815, wspace=0.23, hspace=0.55
    )
    fig.text(
        0.057,
        0.92,
        "Atomic spectra    /    What changes with screening?",
        color=ink,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.057,
        0.872,
        "Signed errors   ·   predicted minus reference   ·   no energy alignment or fitted broadening",
        color=ink,
        fontsize=12,
    )
    for i, ax in enumerate(axes.flat):
        labels = names
        rows = table[i::2] if i < 2 else table[::2]
        if i < 3:
            key = "error_eV" if i < 2 else "error_f"
            rows = [r for r in rows if r[key]]
            labels = labels[: len(rows)]
            series = [
                (label, [r[key][tag] for r in rows], c, m)
                for label, tag, c, m in [
                    ("TDHF", "tdhf", blue, "o"),
                    ("GW–BSE", "bse", green, "D"),
                ]
            ]
        else:
            labels = list(mag["C"])
            series = [
                (label, [mag[tag][n]["centroid"] for n in labels], c, m)
                for label, tag, c, m in [
                    ("Coulomb", "C", blue, "o"),
                    ("+ Breit", "C+B", green, "D"),
                    ("NIST Theory", "theory", red, "s"),
                ]
            ]
        ax.axhline(0, lw=1, c="#8d9faa")
        ax.grid(axis="y", c="#e0e8ec", lw=0.8)
        x = np.arange(len(labels))
        for label, y, c, m in series:
            ax.plot(x, y, marker=m, color=c, lw=1.6, ms=5, label=label)
        ax.set_xticks(x, labels)
        ax.set_ylabel(
            "Oscillator strength error" if i == 2 else "Energy error  (eV)", color=ink
        )
        ax.tick_params(colors=ink, labelsize=10, length=0, pad=6)
        ax.spines[:].set_visible(False)
        title = [
            "He-like   /   1s² → 1s2p,  experiment",
            "He-like   /   1s² → 1s3p,  experiment",
            "1s² → 1s2p   /   ASD recommended f",
            "Neutral Kα   /   centroid vs Direct",
        ][i]
        ax.set_title(title, loc="left", fontsize=13, color=ink, pad=13, weight="bold")
        ax.legend(
            loc="upper left" if i < 2 else "lower right" if i == 2 else "lower left",
            frameon=False,
            fontsize=9,
            ncol=2 if i != 3 else 1,
        )
    fig.text(
        0.06,
        0.04,
        "He-like energy MAE    1.095 → 0.797 eV (20 lines)      ·      Kα centroid MAE    1.064 → 0.502 eV (12 doublets)",
        fontsize=11,
        color=ink,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).with_suffix(".png"))
