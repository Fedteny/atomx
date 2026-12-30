"""Visual comparison of the signed foil curves and area-normalized paired EELS."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_eels as eels


def directional_response(tensor, angle_deg):
    """hBN core contribution to S/q² in the dipole limit, relative units."""
    d = np.asarray(tensor)
    if d.ndim != 2 or d.shape[0] != 3 or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("need a positive diagonal tensor")
    u = np.cos(np.deg2rad(np.atleast_1d(angle_deg)))[:, None] ** 2
    return (1 - u) * d[:2].mean(0) + u * d[2]


def surfaces(root):
    file = root / "eels/hbn_tensor.csv"
    g, *d = np.loadtxt(file, delimiter=",", skiprows=1).T
    d = np.array(d)
    ang = np.arange(91)
    curves = [directional_response(block, ang) for block in (d[:3], d[3:])]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1), sharey=True, layout="constrained")
    for i, (arr, name) in enumerate(
        zip(curves, ("Independent particle", "Singlet BSE"), strict=True)
    ):
        axes = ax[i]
        im = axes.pcolormesh(
            g,
            ang,
            arr,
            shading="auto",
            vmin=0,
            vmax=max(a.max() for a in curves),
            cmap="magma",
        )
        axes.set(
            xlim=(167, 195),
            ylim=(0, 90),
            xlabel="Raw energy loss (eV)",
            yticks=[0, 30, 60, 90],
        )
        axes.set_title(name, loc="left", fontsize=11)
    ax[0].set_ylabel("Angle of q to c axis (deg)")
    fig.colorbar(im, ax=ax, label="S/q², relative units")
    fig.suptitle(
        "hBN   /   B K edge     ·     dipole limit, no energy alignment", fontsize=13
    )
    fig.savefig(root / "eels/direction.png", dpi=165)
    plt.close(fig)


def figure(work, root):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#A8B3BD",
            "axes.labelcolor": "#263442",
            "text.color": "#1E3044",
            "xtick.color": "#384A59",
            "ytick.color": "#384A59",
            "axes.titleweight": "bold",
        }
    )
    surfaces(root)
    colors = ["#243247", "#007F76", "#D36824", "#777996"]
    z = np.loadtxt(root / "exafs/six_temperatures.csv", delimiter=",", skiprows=1)
    raw = json.loads((root / "exafs/six_temperatures.json").read_text())
    y = series.targets(foil.ARCHIVE)
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained")

    def style(ax, title, xlabel, ylabel):
        ax.set_title(title, loc="left", fontsize=12, pad=9)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", color="#E7EBEF", zorder=-2)
        ax.set_axisbelow(True)
        ax.margins(x=0)

    k = foil.GRID
    for i, (ix, title) in enumerate(
        ((-1, "a   Cu K   /   293 K"), (0, "b   Cu K   /   11 K minus 293 K"))
    ):
        ax = axs[0, i]
        style(ax, title, "k  (Å⁻¹)", "k²χ  (Å⁻²)" if not i else "k²Δχ  (Å⁻²)")
        calc = z[z[:, 0] == series.T[ix]]
        obs = y[ix].copy()
        if i:
            calc = calc - z[z[:, 0] == 293]
            obs -= y[-1]
        for j, (name, values) in enumerate(
            [("Foil", obs), ("atomx", calc[:, 2] * k**2), ("FEFF10", calc[:, 4] * k**2)]
        ):
            ax.plot(
                k,
                values,
                color=colors[j],
                lw=2.1 if j == 0 else 1.6,
                ls="--" if j == 2 else "-",
                label=name,
            )
        ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.32)
    cu_x, _ = eels.spectrum(work / "21635.txt", 21635)
    for i, (key, window, title, choices) in enumerate(
        (
            (
                "cu",
                (930, 970),
                "c   Cu L₂,₃   /   100 kV, 3 + 3 mrad",
                [
                    ("measured", "Full low loss"),
                    ("zero_only", "ZLP proxy"),
                    ("single", "Single"),
                ],
            ),
            (
                "bn",
                (188, 210),
                "d   hBN B K   /   powder, peak anchored",
                [("singlet", "Singlet BSE"), ("IP", "Independent particle")],
            ),
        )
    ):
        ax = axs[1, i]
        style(ax, title, "Energy loss  (eV)", "Window-normalized density  (eV⁻¹)")
        table = np.genfromtxt(root / f"eels/{key}.csv", names=True, delimiter=",")
        x = table["x"]
        if not i:
            np.testing.assert_array_equal(x, cu_x)
            obs = eels.spectrum(work / "21635.txt", 21635)[1]
        else:
            obs = eels.boron(work, 4)[1]["obs"]
        take = (x >= window[0]) & (x <= window[1])

        def show(v, take=take, x=x):
            return v[take] / v[take].sum() / (x[1] - x[0])

        ax.plot(x[take], show(obs), color=colors[0], lw=2.0, label="Measured")
        for j, (field, label) in enumerate(choices, 1):
            ax.plot(
                x[take],
                show(table[field]),
                color=colors[j],
                lw=1.8 if j == 1 else 1.25,
                ls=["-", "-", "--", ":"][j],
                label=label,
            )
        ax.legend(
            frameon=False,
            fontsize=8.7,
            ncol=2,
            loc="upper right" if i else "upper left",
        )
        ax.set_ylim(top=ax.get_ylim()[1] * 1.28)
    fig.suptitle(
        "Experiment and calculation     /     Cu foil and core-loss spectra",
        fontsize=15,
        weight="bold",
    )
    fig.supxlabel(
        "Kuzmin Cu foil, Zenodo 15127434    ·    Y. Kihn & G. Bertoni, EELS DB    ·    Cu K calculations include all 198,596 paths through 8 Å",
        fontsize=9,
    )
    fig.savefig(root / "comparison.png", dpi=165)
    plt.close(fig)
    print("Temperature wins", sum(a["wins"] for a in raw["temperatures"].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    figure(args.work, args.root)
