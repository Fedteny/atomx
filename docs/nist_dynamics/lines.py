"""Signed errors for every direct line and every matched interval."""

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_dynamics import score
from docs.nist_p0 import compare


def draw():
    data = score.replay(compare.read(score.TABLE))
    parent = compare.read(score.ba.prior.channel.PANEL)["observations"]
    rows = []
    for n in score.ba.base.run.NEW:
        for k in score.lm.LINES:
            rows.append(
                (
                    n,
                    k,
                    {m: d[n][k] for m, d in data["errors_eV"].items()},
                    parent[n]["lines"][k]["direct_unc_eV"],
                )
            )
    intervals = [
        (r["element"], " − ".join(r["lines"]), r["errors"], None)
        for r in data["extra_eV"]["rows"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 8.5))
    fig.subplots_adjust(left=0.103, right=0.97, bottom=0.125, top=0.79, wspace=0.43)
    ink = "#142f46"
    fig.text(
        0.034,
        0.935,
        "The Ba outlier reverses sign when both holes propagate",
        weight="bold",
        fontsize=19,
        color=ink,
    )
    fig.text(
        0.035,
        0.892,
        "Prediction minus NIST SRD 128 Direct, in eV    /    No energy shift    /    Symmetric logarithmic scale beyond ±1 eV",
        color="#42566b",
        fontsize=11,
    )
    models = [
        ("NIST", "NIST Theory", "#334358", "x"),
        ("free", "Atomx baseline", "#0d857d", "o"),
        ("full", "Two-hole ladder, neutral outgoing field", "#cc5428", "D"),
    ]
    for ax, points, title in zip(
        axes,
        [rows, intervals],
        ["Absolute L–M lines", "L intervals from additional lines"],
        strict=True,
    ):
        tick = [-10, -3, -1, -0.5, 0, 0.5, 1, 3, 10]
        ax.set_xscale("symlog", linthresh=1, linscale=0.85)
        ax.set_xticks(tick, [f"{x:g}" for x in tick])
        ax.set_xlim(-19, 19)
        ax.set_ylim(len(points) - 0.43, -0.57)
        ax.set_yticks(
            np.arange(len(points)), [f"{n}   {k}" for n, k, _, _ in points], fontsize=9
        )
        for i, (n, _, _, unc) in enumerate(points):
            if i and n != points[i - 1][0]:
                ax.axhline(i - 0.5, color="#cad4dc", lw=0.9)
            if unc is not None:
                ax.plot([-unc, unc], [i, i], lw=3, color="#dae3eb", zorder=1)
        ax.axvline(0, color="#415972", lw=0.9, zorder=2)
        ax.grid(axis="x", color="#e5ebf0", lw=0.7)
        for i, (key, name, color, marker) in enumerate(models):
            ax.scatter(
                [e[key] for _, _, e, _ in points],
                np.arange(len(points)) + 0.21 * (i - 1),
                label=name,
                marker=marker,
                s=28,
                color=color,
                zorder=4,
            )
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=13, color=ink)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.027, 0.877),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.036,
        0.04,
        "Grey bars show reported Direct uncertainties. Intervals share measurements and are correlated. The charged f-wave control is excluded.",
        fontsize=10,
        color="#42566b",
    )
    fig.savefig(score.ba.HERE / "lines.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
