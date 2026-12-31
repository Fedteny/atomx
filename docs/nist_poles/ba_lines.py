"""Direct line errors on the original energy scale, with experimental bars."""

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_dynamics import ca as old_ca
from docs.nist_mixed import channel
from docs.nist_poles import ba_score as ba
from docs.nist_poles import ca


def draw(barium, calcium, path):
    refs = ba.read(channel.PANEL)["observations"]["Ba"]["lines"]
    kl = old_ca.baseline()["kl_reference"]["lines"]
    b = barium["errors_eV"]
    c = calcium["scores"]["200"]
    ink = "#153651"
    muted = "#577086"
    blue = "#2469aa"
    green = "#007768"
    orange = "#bd5220"
    fig, axes = plt.subplots(
        1, 2, figsize=(12.6, 5.7), gridspec_kw={"width_ratios": [1.38, 1]}
    )
    fig.subplots_adjust(left=0.094, right=0.972, top=0.694, bottom=0.21, wspace=0.23)
    fig.text(
        0.037,
        0.91,
        "Atomic emission energies against experiment",
        weight="bold",
        size=20,
        color=ink,
    )
    fig.text(
        0.039,
        0.846,
        "Prediction minus NIST SRD 128 Direct (eV)     /     Gray bands show the reported experimental uncertainty",
        size=11,
        color=muted,
    )
    for i, (ax, lines, obs, models, title) in enumerate(
        zip(
            axes,
            [ba.lm.LINES, ("KL2", "KL3")],
            [refs, kl],
            [
                [
                    ("NIST Theory", b["NIST"], ink, "x"),
                    ("Free holes", b["free"], blue, "s"),
                    ("Coupled, neutral field", b["full"], orange, "D"),
                    ("Coupled, pair +2 field", b["actual"], green, "o"),
                ],
                [
                    ("NIST Theory", calcium["NIST"]["errors_eV"], ink, "x"),
                    ("Static", c["previous_3"]["errors_eV"], blue, "s"),
                    ("Parent energy", c["refined_3"]["errors_eV"], green, "o"),
                ],
            ],
            ["Ba    L–M lines", "Ca    Kα doublet"],
            strict=True,
        )
    ):
        ticks = np.arange(len(lines))
        ax.set_ylim(len(lines) - 0.45, -0.55)
        ax.set_yticks(ticks, list(lines), size=11, weight="bold")
        if not i:
            ax.set_xscale("symlog", linthresh=1, linscale=0.86)
            xticks = [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 15]
            ax.set_xlim(-3.5, 22)
        else:
            xticks = [-0.8, -0.6, -0.4, -0.2, 0]
            ax.set_xlim(-0.91, 0.12)
        ax.set_xticks(xticks, [f"{k:g}" for k in xticks])
        ax.barh(
            ticks,
            [2 * obs[line]["direct_unc_eV"] for line in lines],
            left=[-obs[line]["direct_unc_eV"] for line in lines],
            height=0.83,
            color="#e3ebf2",
            zorder=1,
        )
        ax.axvline(0, color=muted, lw=1.1)
        ax.grid(axis="x", lw=0.6, color="#d6e1ea", zorder=0)
        for j, (lab, data, color, marker) in enumerate(models):
            y = ticks + (j - (len(models) - 1) / 2) * (0.166 if not i else 0.255)
            ax.scatter(
                [data[line] for line in lines],
                y,
                label=lab,
                color=color,
                marker=marker,
                s=44,
                zorder=3,
            )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_title(title, loc="left", pad=23, size=14, color=ink, weight="bold")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.113),
            ncol=2 if not i else 3,
            frameon=False,
            fontsize=9.5,
            handletextpad=0.2,
            columnspacing=0.8,
        )
    fig.text(
        0.04,
        0.034,
        "Ba uses a symmetric log scale beyond ±1 eV.  Ca uses a linear scale.  Both panels use unshifted line energies.",
        size=10,
        color=muted,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    x, y = ba.read(ba.ba.OUT), ba.read(ca.OUT)
    if ba.replay(x["cases"]) != x["report"] or ca.replay(y) != y["report"]:
        raise ValueError("archive changed")
    draw(x["report"], y["report"], ba.ba.OUT.with_name("ba_lines.png"))
