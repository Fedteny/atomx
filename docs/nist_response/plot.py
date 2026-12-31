"""Plot the four unshifted film spectra, Ca calculation and SRD 128 line checks."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

from atomx.properties.transitions import kl_satellites as ks
from atomx.properties.transitions.rates import einstein_A_eL
from docs.nist_response import la, sat

HERE = Path(__file__).resolve().parent
INK, BLUE, RED, GRAY, PALE = "#102e45", "#00777b", "#bc4715", "#51677b", "#e7eef3"
BETA = ("Sr", "Pd", "Cd", "Xe", "Ba")


def read(tag):
    return json.loads((HERE / f"{tag}.json").read_bytes())


def films(axes):
    measured = la.rixs.films(la.rixs.records())
    rows = read("la")["results"]["100"]["films"]
    for i, (ax, tag) in enumerate(zip(axes, la.LATTICE, strict=True)):
        meta, x, y = measured[tag]
        row = rows[tag]
        if meta["license"] != "CC-BY-4.0" or any(
            row[k] != meta[k] for k in ("id", "sha256", "data_sha256")
        ):
            raise ValueError("changed La experiment")
        obs = y / la.rixs.trapezoid(y, x)
        ax.plot(x, obs, ".", color=INK, ms=3.3, zorder=4, label="Experiment")
        for name, color, style, legend in (
            ("finite", BLUE, "-", "Finite O²⁻ density"),
            ("point", RED, "--", "O²⁻ point charges"),
        ):
            case = row[name]
            curve = np.asarray(case["normalized_profile"])
            np.testing.assert_allclose(
                la.rixs.trapezoid(curve, x), 1, atol=1e-10, rtol=0
            )
            score = la.compare(x, y, curve)
            for key in ("r", "R"):
                np.testing.assert_allclose(
                    score[key], case["absolute"][key], atol=1e-10, rtol=0
                )
            ax.plot(x, curve, color=color, ls=style, lw=2.2, label=legend)
        ax.set_title(f"{'ABCD'[i]}    {tag.upper()}")
        ax.set_xlim(17.6, 20.6)
        ax.set_ylim(0, 2.9)
        ax.set_xticks([18, 19, 20])
        ax.set_xlabel("Energy loss  (eV)")
        if not i:
            ax.set_ylabel("Intensity  (1/eV)")
        else:
            ax.tick_params(labelleft=False)
        err = row["finite"]["d1_error_eV"]
        ax.text(
            0.98,
            0.92,
            f"Finite O²⁻\nΔ³D₁ = {err:+.3f} eV".replace("-", "−"),
            color=BLUE,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
        )


def calcium(ax):
    """Regenerate the actual multiroot response, with signed dipoles and width matrices."""
    saved = read("sat")
    case = saved["cases"]["200"]
    model = case["spaces"]["3"]
    g = case["states"]["neutral"]["holes"]
    u = np.asarray(model["upper_eV"])
    prep = np.asarray(model["preparation"])
    poles = []
    for shell in ("L2", "L3"):
        branch = model["lower"][shell]
        f = np.asarray(branch["lower_eV"])
        dipole = np.asarray(branch["e1_au"])
        p = np.asarray(branch["L2_projector_rows"])
        gu = np.full_like(u, g["K"]["width_eV"])
        g2, g3 = g["L2"]["width_eV"], g["L3"]["width_eV"]
        gf = g3 * np.eye(len(f)) + (g2 - g3) * (p.T @ p)
        rate = einstein_A_eL(1.0, 1.0, 1, 1) * ((u[None, :] - f[:, None]) / sat.EV) ** 3
        src = dipole * np.sqrt(rate * prep)
        np.testing.assert_allclose(
            np.sum(src**2), branch["coherent_area_s"], rtol=1e-11
        )
        poles.append(ks.emission_poles(u, f, gu, gf, src))
    win = saved["windows_eV"]
    report, density = sat.response(poles, win)
    if saved["validation"]["nist"] != read("../non_xas/nist")["Ca"]:
        raise ValueError("Ca reference changed")
    x = np.linspace(win[0], win[-1], len(density))
    y = density / density.max()
    ax.plot(x, y, color=BLUE, lw=2.1, label="Calculated spectrum")
    ax.fill_between(x, 0, y, color=BLUE, alpha=0.08)
    for i, key in enumerate(("KL2", "KL3")):
        e = report["predicted_peaks_eV"][key]
        np.testing.assert_allclose(
            e, model["curves"]["signed"]["predicted_peaks_eV"][key], atol=1e-6, rtol=0
        )
        ref = saved["validation"]["nist"]["lines"][key]
        pos, unc = ref["direct_eV"], ref["direct_unc_eV"]
        ax.axvspan(pos - unc, pos + unc, color=RED, alpha=0.17)
        ax.axvline(
            pos,
            color=RED,
            lw=1.5,
            ls="--",
            label=None if i else "Direct line ± uncertainty",
        )
        ax.text(
            pos + 0.16, 0.85, ("KL₂", "KL₃")[i], color=RED, fontsize=10, weight="bold"
        )
        j = np.argmin(abs(x - e))
        ax.annotate(
            f"{e:.3f}",
            xy=(e, y[j]),
            xytext=(-10, 7),
            textcoords="offset points",
            ha="right",
            color=BLUE,
            fontsize=10,
        )
    ax.set_ylim(0, 1.17)
    ax.set_xlim(win[0], win[-1])
    ax.set_xticks([3680, 3684, 3688, 3692, 3696])
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.set_title("E    Ca Kα   ·   signed multiroot emission")
    ax.set_xlabel("Photon energy  (eV)")
    ax.set_ylabel("Relative intensity")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, handlelength=1.8)


def axes_for_pairs(ax, names, subshell, bounds):
    x = np.arange(len(names) * 2)
    tick = [f"{tag}\nK{subshell}{j}" for tag in names for j in ("₂", "₃")]
    ax.set_xticks(x, tick)
    ax.set_xlim(-0.55, len(x) - 0.45)
    for i in range(1, len(names), 2):
        ax.axvspan(2 * i - 0.5, 2 * i + 1.5, color="#f2f6f9", zorder=0)
    ax.axhline(0, lw=1, color=GRAY)
    ax.errorbar(
        x,
        np.zeros(len(x)),
        yerr=bounds,
        fmt="none",
        color="#8195a6",
        capsize=4,
        elinewidth=1.7,
        capthick=1.7,
        label="Direct bounds",
    )
    return x


def dots(ax, x, values, color, marker, label):
    ax.scatter(
        x,
        values,
        color=color,
        marker=marker,
        ec="white",
        lw=0.8,
        s=54,
        zorder=4,
        label=label,
    )


def magnetic(ax):
    report = read("field")["report"]
    names = ("Ca", "Xe", "Ba")
    refs = read("../non_xas/nist") | read("../nist_next/nist")
    pairs = [(k, t) for k in names for t in ("KL2", "KL3")]
    x = axes_for_pairs(
        ax, names, "L", [refs[k]["lines"][t]["direct_unc_eV"] for k, t in pairs]
    )
    err = report["errors_eV"]
    for key, color, marker, label, offset in (
        ("unclipped", GRAY, "s", "atomx", -0.18),
        ("responded", BLUE, "o", "+ Breit response", 0),
        ("NIST", RED, "D", "NIST Theory", 0.18),
    ):
        rows = [err[key][k][t] for k, t in pairs]
        check = [
            report["energies_eV"][key][k][t] - refs[k]["lines"][t]["direct_eV"]
            for k, t in pairs
        ]
        np.testing.assert_allclose(rows, check, rtol=0, atol=1e-8)
        dots(ax, x + offset, rows, color, marker, label)
    ax.set_ylim(-1.55, 0.63)
    ax.set_yticks([-1.5, -1, -0.5, 0])
    ax.set_ylabel("Prediction − Direct  (eV)")
    ax.set_title("F    Static Breit orbital response   ·   Kα line errors")
    ax.legend(
        loc="upper center",
        ncol=4,
        frameon=False,
        columnspacing=1,
        fontsize=10,
        handlelength=1.2,
    )


def beta(left, right):
    data = read("ref")
    r = data["report"]
    kl = read("../nist_next/hold")["report"]["panels"]["new"]["errors_eV"]
    kl_refs = read("../nist_next/nist")
    pairs = [(k, t) for k in BETA for t in ("KM2", "KM3")]
    unc = [data["refs"][k]["lines"][t]["direct_unc_eV"] for k, t in pairs]
    sums = [r["summed_uncertainties_eV"][k][t] for k, t in pairs]
    np.testing.assert_allclose(
        np.subtract(sums, unc),
        [kl_refs[k]["lines"]["KL" + t[-1]]["direct_unc_eV"] for k, t in pairs],
    )
    x = axes_for_pairs(left, BETA, "M", unc)
    axes_for_pairs(right, BETA, "M", sums)
    for key, color, marker, label, shift in (
        ("atomx", BLUE, "o", "atomx", -0.095),
        ("NIST", RED, "D", "NIST Theory", 0.095),
    ):
        vals = np.array([r["km_errors_eV"][key][k][t] for k, t in pairs])
        paired = np.array([r["km_minus_kl_errors_eV"][key][k][t] for k, t in pairs])
        theoretical = [
            data["refs"][k]["lines"][t]["theory_eV"]
            if key == "NIST"
            else r["predicted_eV"][k]["atomx"][t]
            for k, t in pairs
        ]
        direct = [data["refs"][k]["lines"][t]["direct_eV"] for k, t in pairs]
        np.testing.assert_allclose(
            vals, np.subtract(theoretical, direct), atol=1e-8, rtol=0
        )
        old = kl["unclipped" if key == "atomx" else "NIST"]
        np.testing.assert_allclose(
            vals - paired, [old[k]["KL" + t[-1]] for k, t in pairs], rtol=0, atol=1e-8
        )
        dots(left, x + shift, vals, color, marker, label)
        dots(right, x + shift, paired, color, marker, label)
    left.set_ylim(-2, 1.3)
    right.set_ylim(-1.5, 1.3)
    left.set_title("G    Kβ line errors   ·   five elements")
    right.set_title("H    Kβ − Kα errors   ·   shared K hole cancels")
    left.set_ylabel("Prediction − Direct  (eV)")
    right.set_ylabel("KM error − KL error  (eV)")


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
            "axes.labelpad": 6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#d9e1e7",
        }
    )
    fig = plt.figure(figsize=(16, 13))
    grid = fig.add_gridspec(
        3, 4, left=0.063, right=0.98, top=0.897, bottom=0.12, hspace=0.77, wspace=0.33
    )
    top = [fig.add_subplot(grid[0, i]) for i in range(4)]
    a, b, c, d = [
        fig.add_subplot(grid[i, 2 * j : 2 * j + 2]) for i in (1, 2) for j in (0, 1)
    ]
    films(top)
    calcium(a)
    magnetic(b)
    beta(c, d)

    def heading(y, title, ax=None):
        fig.text(0.036, y, title, fontsize=17, weight="bold", va="center")
        if ax is not None:
            fig.legend(
                *ax.get_legend_handles_labels(),
                ncol=3,
                frameon=False,
                markerscale=1.3,
                loc="center right",
                bbox_to_anchor=(0.99, y),
                columnspacing=1.7,
            )

    heading(0.963, "La N₄,₅ RIXS    /    four films at 101.8 eV", top[0])
    heading(0.661, "Kα emission    /    separate Ca and Breit calculations")
    heading(0.358, "Kβ emission    /    common-hole check", c)
    for y in (0.681, 0.377):
        fig.add_artist(
            Line2D([0.036, 0.98], [y, y], transform=fig.transFigure, color=PALE, lw=1.2)
        )
    for y, text in [
        (
            0.061,
            "A–D   K. Siewierska et al.  •  doi.org/10.5281/zenodo.17701942  •  creativecommons.org/licenses/by/4.0/  •  214 points per film, unit area, no shifts.  Δ³D₁ = centroid − reported line.",
        ),
        (
            0.041,
            "E–H   NIST SRD 128 Direct measurements are line positions only. E shows a calculated Ca spectrum, peak-normalized. F compares separate line-energy models.",
        ),
        (
            0.021,
            "F–H   Bars at zero show Direct uncertainty, summed for H. G–H use the original atomic model without the Breit response in F. Pd was partially seen in development.",
        ),
    ]:
        fig.text(0.036, y, text, color=GRAY, fontsize=10)
    fig.savefig(HERE / "validation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
