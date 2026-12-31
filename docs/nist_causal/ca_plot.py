"""Compare unshifted theoretical spectra against discrete Ca reference energies."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from docs.nist_causal import ca


def render():
    d = json.loads(ca.OUT.read_bytes())
    scores = ca.validate(d)
    ref = ca.ca.baseline()
    lines = ref["kl_reference"]["lines"]
    beta = ref["observations"]["km"]
    old = json.loads(ca.hub.reference.OUT.read_bytes())["cases"]
    rows = (old, d["photons"]["cases"])
    colors = ("#7787a2", "#00796a")
    red = "#b63c37"
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.95), width_ratios=(1.25, 1, 1.2))
    fig.subplots_adjust(left=0.06, right=0.986, top=0.80, bottom=0.23, wspace=0.33)
    for ax, (a, b), name, refs in zip(
        axes[:2],
        [(3684, 3696), (4008, 4020)],
        ["Kα doublet", "Kβ blend"],
        [lines.values(), [beta]],
        strict=True,
    ):
        for row, ink in zip(rows, colors, strict=True):
            curve = row["200"]["spectra"]["refined_3"]["spectrum"]
            y = np.asarray(curve["density_per_eV"])
            x = curve["start_eV"] + curve["step_eV"] * np.arange(len(y))
            keep = (x >= a) & (x <= b)
            ax.plot(x[keep], 1000 * y[keep], color=ink, linewidth=2)
        for v in refs:
            x = v["direct_eV"]
            w = v["direct_unc_eV"] if "direct_unc_eV" in v else v["uncertainty_eV"]
            ax.axvspan(x - w, x + w, color=red, alpha=0.12)
            ax.axvline(x, color=red, lw=1.2, ls="--")
        ax.set(
            xlim=(a, b),
            ylim=(0, None),
            xlabel="Photon energy (eV)",
            xticks=np.arange(a, b + 1, 3),
        )
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
        ax.set_title(name, loc="left", weight="bold", pad=12)
    axes[0].set_ylabel("Photons per 1,000 K vacancies per eV")
    right = axes[2]
    right.set_title("Kα errors vs Direct", loc="left", weight="bold", pad=12)
    right.axvline(0, color=red, linewidth=1)
    keys = ("KL2", "KL3", "splitting")
    for i, tag in enumerate(
        ("NIST Theory", "Previous", "Restricted + closed", "Complete + closed")
    ):
        vals = (
            scores["NIST"]
            if i == 0
            else scores["scores"]["200"][
                ("previous_3", "restricted", "refined_3")[i - 1]
            ]
        )["errors_eV"]
        for j, k in enumerate(keys):
            right.scatter(
                vals[k],
                j + (i - 1.5) * 0.17,
                marker=("x", "o", "^", "D")[i],
                color=("#4e5262", colors[0], "#c37b1e", colors[1])[i],
                s=37,
                label=tag if not j else None,
            )
    right.set(
        yticks=[0, 1, 2],
        yticklabels=["KL₂", "KL₃", "ΔSO"],
        ylim=(2.6, -0.6),
        xlim=(-0.88, 0.46),
        xlabel="Calculated − measured (eV)",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        "Calcium   /   Absolute photon energies and response to the donor space",
        x=0.06,
        ha="left",
        fontsize=15,
        weight="bold",
        y=0.985,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=colors[0], lw=2, label="Previous"),
            Line2D([], [], color=colors[1], lw=2, label="Complete + closed"),
            Patch(
                facecolor="#f3d9d9", edgecolor=red, label="NIST Direct ± uncertainty"
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.342, 0.012),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    right.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.47, -0.22),
        frameon=False,
        fontsize=8,
        columnspacing=0.5,
        handletextpad=0.25,
    )
    fig.savefig(ca.OUT.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    render()
