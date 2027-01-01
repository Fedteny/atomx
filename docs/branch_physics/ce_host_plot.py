"""Render the embedding geometry and fixed-order optical comparison."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from docs.branch_physics import ce_host, transfer


def plot():
    root = Path(__file__).parent
    rows = json.loads((root / "ce_host.json").read_text())["results"]
    prior = json.loads((root / "transfer.json").read_text())["results"]["gw-50"]["yag"]
    routes = rows["svp"]["routes"]
    _, _, _, _, xyz, symbols = ce_host.geometry(True)
    # Orthographic view along a generic direction to avoid shared projections.
    view = np.array([0.39, 0.67, 1.0])
    view /= np.linalg.norm(view)
    u = np.cross([0, 0, 1], view)
    u /= np.linalg.norm(u)
    points = xyz @ np.array([u, np.cross(view, u), view]).T * ce_host.ANGSTROM
    colors = {"O": "#cd5838", "Y": "#7454a2", "Al": "#428782", "Ce": "#184678"}
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.4, 5.3), gridspec_kw={"width_ratios": [1, 1.37]}
    )
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.17, top=0.80, wspace=0.41)
    fig.text(0.045, 0.91, "Ce in YAG", fontsize=19, fontweight="bold", color="#162940")
    fig.text(
        0.51,
        0.91,
        "Lowest absorption bands",
        fontsize=18,
        fontweight="bold",
        color="#162940",
    )
    for p in points[:8]:
        a.plot([0, p[0]], [0, p[1]], color="#7893ad", lw=1.4, zorder=0)
        for q in points[8:]:
            if np.linalg.norm(p - q) < 2.6:
                a.plot(*np.stack([p[:2], q[:2]]).T, color="#ced6df", lw=1.0, zorder=0)
    a.set_aspect("equal")
    a.set_axis_off()
    for i in points[:, 2].argsort():
        a.scatter(
            *points[i, :2],
            s=140,
            color=colors[symbols[i]],
            edgecolors="white",
            linewidths=1.1,
        )
    a.scatter(0, 0, s=310, color=colors["Ce"], edgecolors="white", linewidths=1.2)
    a.legend(
        handles=[
            Line2D([], [], marker="o", color=c, linestyle="none", label=n)
            for c, n in zip(colors.values(), ("8 O", "4 Y", "10 Al", "Ce"), strict=True)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.00),
        ncol=4,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.1,
    )
    a.set_title("Local structure from EXAFS distances", loc="left", fontsize=11)
    data = [
        ("Xu 2007", routes["mean_field"][transfer.PRIMARY]["observed_cm1"]),
        ("Assylbayev 2025", routes["mean_field"][transfer.SECOND]["observed_cm1"]),
        ("Previous polarization", prior["induced"]["bands_cm1"]),
        ("Projected 4f / 5d", routes["projected"]["bands_cm1"]),
        ("Hybridized mean field", routes["mean_field"]["bands_cm1"]),
        ("+ outer response only", routes["outer"]["bands_cm1"]),
        ("+ coupled COHSEX", routes["cohsex"]["bands_cm1"]),
    ]
    for x in data[0][1]:
        b.axvline(x / 1000, color="#8c9eb0", ls="--", lw=1)
    b.axhspan(-0.5, 1.5, color="#f0f4f7", zorder=-5)
    for y, (_, r) in enumerate(data):
        x = np.array(r[:2]) / 1000
        b.plot(x, [y, y], lw=1.5, color="#adbcca")
        for i, c in enumerate(("#126a78", "#bb4d26")):
            b.scatter(x[i], y, s=50, marker="D" if y < 2 else "o", c=c, zorder=4)
            b.annotate(
                f"{x[i]:.2f}",
                (x[i], y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=c,
            )
    b.set_yticks(range(len(data)), [k for k, _ in data])
    b.set(xlim=(19.5, 37), ylim=(6.6, -0.85), xlabel="Wavenumber  (10³ cm⁻¹)")
    b.tick_params(axis="y", length=0, pad=9)
    b.spines[["top", "left", "right"]].set_visible(False)
    b.set_title(
        "Ce IV reference held fixed  ·  no energy alignment", loc="left", fontsize=11
    )
    fig.savefig(root / "ce_host.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
