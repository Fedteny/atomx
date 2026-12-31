"""SRD 128 K lines. Distinguish historical, sealed and post-hoc predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from docs.nist_dynamics import heavy
from docs.nist_p0 import compare
from docs.nist_poles import independent as lab
from docs.non_xas import xes


def rows():
    d = compare.read(lab.OUT)
    if lab.replay(d["refs"]) != d:
        raise ValueError("changed prediction or measurements")
    groups = [
        (
            compare.read(xes.HERE / "nist.json"),
            compare.read(heavy.fast.HERE / "fast.json")["runs"][1]["report"][
                "errors_eV"
            ],
        ),
        (compare.read(heavy.TABLE), compare.read(heavy.OUT)["report"]["errors_eV"]),
        (d["refs"], d["report"]["errors_eV"]["sealed"]),
    ]
    later = d["report"]["errors_eV"]["static_and_radiative"]
    for i, (ref, errors) in enumerate(groups):
        for n in lab.blind.PANEL if i == 2 else errors:
            e = errors[n]
            obs = ref[n]["lines"]
            theory = compare.old.doublet(
                *(obs[h]["theory_eV"] - obs[h]["direct_eV"] for h in xes.LINES)
            )
            yield n, obs, e, theory, later.get(n), i


def overview():
    """Line- and doublet-weighted descriptive statistics before feedback."""
    raw = list(rows())
    if len({r[0] for r in raw}) != 12 or len(raw) != 12:
        raise ValueError("need exactly twelve resolved doublets")
    keys = ("KL2", "KL3", "centroid", "splitting")
    out = {}
    for name, group in (("light", 0), ("heavy", 1), ("blind", 2), ("all", None)):
        block = [r for r in raw if group is None or r[-1] == group]
        predictions = np.abs([[[r[i][k] for k in keys] for r in block] for i in (2, 3)])
        wins = predictions[0] < predictions[1]
        out[name] = dict(
            elements=[r[0] for r in block],
            line_wins=int(wins[:, :2].sum()),
            splitting_wins=int(wins[:, 3].sum()),
            line_mae_eV=predictions[:, :, :2].mean(axis=(1, 2)).tolist(),
            centroid_mae_eV=predictions[:, :, 2].mean(axis=1).tolist(),
            split_mae_eV=predictions[:, :, 3].mean(axis=1).tolist(),
        )
    return out


def draw():
    data = list(rows())
    ink = "#143044"
    red = "#bd4934"
    blue = "#2868a8"
    green = "#008170"
    fig, axs = plt.subplots(
        1, 3, figsize=(12.1, 7.2), gridspec_kw={"width_ratios": [1, 1, 0.85]}
    )
    fig.subplots_adjust(left=0.085, right=0.976, bottom=0.17, top=0.755, wspace=0.12)
    fig.text(
        0.042,
        0.921,
        "K emission   /   Where the absolute energy drifts",
        weight="bold",
        color=ink,
        fontsize=19,
    )
    fig.text(
        0.042,
        0.875,
        "Signed error against SRD 128 Direct   ·   prediction minus experiment in eV   ·   no energy shift",
        color="#395464",
        fontsize=11.5,
    )
    handles = [
        Line2D([], [], color=c, marker=m, ls="", label=label, ms=7)
        for c, m, label in [
            (blue, "o", "AtomX, frozen protocol"),
            (red, "s", "NIST Theory"),
            (green, "D", "AtomX, after unblinding"),
        ]
    ]
    handles.append(Patch(color="#c6d7df", label="Direct ± reported uncertainty"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.037, 0.862),
        frameon=False,
        ncol=4,
        fontsize=10,
        handletextpad=0.4,
    )
    for j, (ax, field, title) in enumerate(
        zip(
            axs,
            ("KL2", "KL3", "splitting"),
            ("Kα₂   /   KL₂", "Kα₁   /   KL₃", "Splitting   /   KL₃ − KL₂"),
            strict=True,
        )
    ):
        ax.set_title(title, loc="left", color=ink, fontsize=12, weight="bold", pad=10)
        ax.axvspan(-5, 5, color="#f7f9fb", zorder=-4)
        ax.set_xlim((-4.65, 2.05) if j < 2 else (-1.05, 1.05))
        ax.set_ylim(len(data) - 0.35, -0.7)
        ax.set_xticks(np.arange(-4, 3) if j < 2 else [-1, -0.5, 0, 0.5, 1])
        ax.axvline(0, color="#668393", lw=1.05, zorder=-1)
        ax.set_yticks(range(len(data)), [n if j == 0 else "" for n, *_ in data])
        ax.grid(axis="x", alpha=0.28, color="#98afbb", lw=0.65)
        ax.tick_params(length=0, pad=7, colors=ink, labelsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y, (_n, obs, e, t, new, g) in enumerate(data):
            if y and data[y - 1][-1] != g:
                ax.axhline(y - 0.5, color="#94a9b6", lw=0.9)
            if g == 2:
                ax.axhspan(y - 0.48, y + 0.48, color="#e3f2ef", zorder=-3)
            if j < 2:
                u = obs[field]["direct_unc_eV"]
                ax.plot(
                    [-u, u],
                    [y, y],
                    lw=10,
                    color="#c6d7df",
                    solid_capstyle="butt",
                    zorder=0,
                )
            for v, dy, c, m in (
                (e, -0.15, blue, "o"),
                (t, 0.15, red, "s"),
                (new, 0, green, "D"),
            ):
                if v:
                    ax.scatter(
                        v[field],
                        y + dy,
                        c=c,
                        marker=m,
                        s=38,
                        linewidths=0.7,
                        edgecolors="white",
                        zorder=3,
                    )
    fig.text(
        0.043,
        0.083,
        "Yb and Hg were scored after freezing eight states. Green diamonds add static Breit and first-order radiative feedback.",
        fontsize=10,
        color=ink,
    )
    fig.text(
        0.043,
        0.049,
        "Upper groups use the archived light and heavy protocols. Splitting uncertainties are omitted because line covariance is unknown.",
        fontsize=9,
        color="#465f71",
    )
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=156)
    plt.close(fig)


if __name__ == "__main__":
    print(overview())
    draw()
