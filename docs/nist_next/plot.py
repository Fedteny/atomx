"""Draw the KL and RIXS checks from the scored rows, without fitting or shifting."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.non_xas import rixs

HERE = Path(__file__).resolve().parent
INK, BLUE, ORANGE, MUTED = "#142e46", "#00747c", "#c54916", "#4b6072"
KL = ("KL2", "KL3")


def kl_data():
    data = json.loads((HERE / "hold.json").read_bytes())
    refs = {}
    for name in ("docs/non_xas/nist.json", "docs/nist_next/nist.json"):
        raw = (HERE.parents[1] / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != data["sources"][name]:
            raise ValueError(f"SRD 128 source changed: {name}")
        refs.update(json.loads(raw))
    panels = data["report"]["panels"]
    names = tuple(panels["development"]["direct_eV"]) + tuple(
        panels["new"]["direct_eV"]
    )
    if names != ("Mg", "Ar", "Ca", "Zn", "Kr", "Sr", "Pd", "Cd", "Xe", "Ba"):
        raise ValueError("unexpected KL panel")
    panel = panels["combined"]
    errors = panel["errors_eV"]
    unc = []
    for element in names:
        for line in KL:
            ref = refs[element]["lines"][line]
            if ref["blend"] or panel["direct_eV"][element][line] != ref["direct_eV"]:
                raise ValueError("wrong Direct line")
            unc.append(ref["direct_unc_eV"])
            np.testing.assert_allclose(
                errors["NIST"][element][line],
                ref["theory_eV"] - ref["direct_eV"],
                rtol=0,
                atol=1e-9,
            )
    return names, errors, unc


def kl_plots(left, right):
    names, errors, unc = kl_data()
    x = np.arange(len(names))
    for ax in (left, right):
        ax.axvspan(4.5, 9.5, color="#eef3f7", zorder=0)
        ax.axvline(4.5, color="#b8c7d2", lw=1)
        ax.axhline(0, color=MUTED, lw=1.0)
        ax.set_xticks(x, names, fontweight="bold")
        ax.set_xlim(-0.5, 9.5)
        ax.set_ylabel("Prediction − Direct  (eV)")
        for u, title in [(0.25, "Development"), (0.75, "New elements")]:
            ax.text(
                u,
                0.95,
                title,
                color=MUTED,
                transform=ax.transAxes,
                ha="center",
                va="top",
                weight="bold",
                fontsize=10,
            )
    left.set_yticks(np.arange(-1.5, 0.8, 0.5))
    left.set_ylim(-1.59, 1.19)
    right.set_ylim(-0.77, 0.31)
    left.set_title("A    Line energies   ·   KL₂ left, KL₃ right")
    right.set_title("B    Fine structure   ·   KL₃ − KL₂")
    xx = (x[:, None] + [-0.19, 0.19]).ravel()
    left.errorbar(
        xx,
        np.zeros(len(xx)),
        yerr=unc,
        fmt="none",
        color="#8198ab",
        elinewidth=1.6,
        capsize=3,
        capthick=1.6,
        label="Direct uncertainty (A)",
    )
    for key, marker, label, color in [
        ("unclipped", "o", "atomx", BLUE),
        ("NIST", "D", "NIST Theory", ORANGE),
    ]:
        e = np.array([[errors[key][n][l] for l in KL] for n in names])
        split = [errors[key][n]["splitting"] for n in names]
        np.testing.assert_allclose(e[:, 1] - e[:, 0], split, atol=1e-9, rtol=0)
        group = x + (-0.115 if key == "unclipped" else 0.115)
        for ax, a, b in ((left, xx, e.ravel()), (right, group, split)):
            ax.scatter(
                a,
                b,
                s=44,
                color=color,
                marker=marker,
                ec="white",
                lw=0.8,
                label=label,
                zorder=4,
            )


def film_plots(axes):
    data = json.loads((HERE / "la.json").read_bytes())
    raw = rixs.films(rixs.records())
    for i, (ax, tag) in enumerate(
        zip(axes, ("lco", "lcco", "lsco", "lbco"), strict=True)
    ):
        meta, x, y = raw[tag]
        scan = data["films"]["scans"][tag]
        if (
            meta["license"] != "CC-BY-4.0"
            or len(x) != 214
            or any(meta[k] != scan[k] for k in ("id", "sha256", "data_sha256"))
        ):
            raise ValueError("unexpected film data")
        obs = y / rixs.trapezoid(y, x)
        ax.plot(x, obs, ".", ms=2.8, color=INK, label="Experiment", zorder=3)
        for key, label, style, color in (
            ("core", "Main model", "-", BLUE),
            ("two_free", "With two external particles", "--", ORANGE),
        ):
            model = data["ns100_100Ha"][key]["decay"]
            values = rixs.profile(
                x, model["d1_eV"], model["splitting_eV"], model["ratio"], rixs.FWHM
            )
            values /= rixs.trapezoid(values, x)
            score = scan["scores"][key]["absolute"]
            np.testing.assert_allclose(
                [
                    np.corrcoef(values, obs)[0, 1],
                    np.sum((obs - values) ** 2) / np.sum(obs**2),
                ],
                [score["r"], score["R"]],
                rtol=0,
                atol=1e-11,
            )
            ax.plot(x, values, style, color=color, lw=2, label=label)
        ax.set_title(f"{'CDEF'[i]}    {tag.upper()}")
        ax.set_xlim(17.6, 20.6)
        ax.set_ylim(0, 2.85)
        ax.set_xticks([18, 19, 20])
        ax.set_xlabel("Energy loss  (eV)")
        if i == 0:
            ax.set_ylabel("Normalized intensity  (1/eV)")
        else:
            ax.tick_params(labelleft=False)


def draw():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.titlepad": 10,
            "axes.edgecolor": "#adbaca",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 7,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#d9e1e7",
        }
    )
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(
        2, 4, left=0.066, right=0.98, top=0.86, bottom=0.128, hspace=0.72, wspace=0.28
    )
    a, b = fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:])
    films = [fig.add_subplot(grid[1, i]) for i in range(4)]
    kl_plots(a, b)
    film_plots(films)
    for ax, y, heading in [
        (a, 0.951, "Kα emission    /    20 lines and 10 splittings"),
        (films[0], 0.49, "La N₄,₅ RIXS    /    four films at 101.8 eV"),
    ]:
        fig.text(0.04, y, heading, va="center", weight="bold", fontsize=17)
        fig.legend(
            *ax.get_legend_handles_labels(),
            frameon=False,
            ncol=3,
            loc="center right",
            bbox_to_anchor=(0.99, y),
            columnspacing=1.5,
            markerscale=1.4,
        )
    fig.text(
        0.04,
        0.049,
        "A–B   NIST SRD 128. Error bars show reported Direct uncertainties at zero. Splitting uncertainties omitted because covariance is unknown.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.023,
        "C–F   K. Siewierska et al.  •  doi.org/10.5281/zenodo.17701942  •  creativecommons.org/licenses/by/4.0/  •  214 raw points per film, unit area, no shifts.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(HERE / "validation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
