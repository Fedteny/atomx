"""Compare LM emission energies with NIST Direct. Run as python -m docs.nist_continuum.lines."""

import json
from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INK = "#132f44"
GRAY = "#52687a"
TEAL = "#00756e"
ORANGE = "#b9470b"
BAR = "#c1d1df"
LINE = "#d7e2e9"
LABEL = str.maketrans("123", "₁₂₃")
LEFT, RIGHT = 0.035, 0.969
PLOT_X, PLOT_WIDTH = 0.32, 0.462
ATOM_X, NIST_X = 0.871, 0.967


def panel(name):
    """Check row identities, signed residuals and unweighted panel means."""
    archive = json.loads((HERE / f"{name}.json").read_text())
    report = archive["report"]
    obs = archive["observations"]
    if name == "ba" and obs is None:
        # The development panel reuses its original 20 observations.
        obs = json.loads((HERE.parent / "nist_mixed/lm.json").read_text())[
            "observations"
        ]
    if name == "ba":
        names = ("Sr", "Pd", "Cd", "Xe", "Ba")
        lines = {n: ("L1M2", "L1M3", "L2M1", "L3M1") for n in names}
    else:
        names = ("Ar", "Ca", "Zn", "Kr")
        lines = {
            n: (("L1M2", "L1M3") if n == "Kr" else ("L2M1", "L3M1")) for n in names
        }
    if set(obs) != set(names) or set(report["predictions_eV"]) != set(names):
        raise ValueError("unexpected LM panel")
    rows = []
    for n in names:
        reference = obs[n]["lines"]
        if set(reference) != set(lines[n]):
            raise ValueError("missing or extra transitions")
        for key in lines[n]:
            data = reference[key]
            direct, u = data["direct_eV"], data["direct_unc_eV"]
            if not (
                direct > 0 and u > 0 and np.isfinite([direct, u]).all()
            ) or data.get("blend"):
                raise ValueError("require an unblended line with positive uncertainty")
            atom = report["predictions_eV"][n]["atomx"][key] - direct
            nist = data["theory_eV"] - direct
            archived = [
                report["errors_eV"][model][n][key] for model in ("atomx", "NIST")
            ]
            np.testing.assert_allclose([atom, nist], archived, atol=1e-9, rtol=0)
            rows.append((n, key, direct, u, atom, nist))
    mean = np.mean(np.abs([row[-2:] for row in rows]), axis=0)
    np.testing.assert_allclose(
        mean,
        [report["scores"][m]["mae_eV"] for m in ("atomx", "NIST")],
        atol=1e-10,
        rtol=0,
    )
    return rows, mean


def draw(fig, name, header, title, limits, ticks):
    rows, mean = panel(name)
    dy = 0.0228
    top = header - 0.051
    bottom = top - len(rows) * dy
    fig.text(LEFT, header, title, size=14, weight="bold", color=INK, va="center")
    fig.text(
        PLOT_X + PLOT_WIDTH,
        header,
        "Mean absolute error (eV)",
        ha="right",
        va="center",
        size=10,
        color=GRAY,
    )
    for x, v, color in zip((ATOM_X, NIST_X), mean, (TEAL, ORANGE), strict=True):
        fig.text(
            x,
            header,
            f"{v:.3f}",
            size=14,
            weight="bold",
            ha="right",
            va="center",
            color=color,
        )

    def label(x, y, text, color=GRAY, align="left"):
        fig.text(
            x, y, text, size=10.5, color=color, weight="bold", ha=align, va="center"
        )

    level = top + 0.013
    label(LEFT, level, "Atom")
    label(0.092, level, "Line")
    label(0.302, level, "Direct ± uncertainty (eV)", align="right")
    label(PLOT_X + PLOT_WIDTH / 2, level, "Prediction − Direct (eV)", align="center")
    label(ATOM_X, level, "AtomX", TEAL, "right")
    label(NIST_X, level, "NIST Theory", ORANGE, "right")
    ax = fig.add_axes([PLOT_X, bottom, PLOT_WIDTH, top - bottom], facecolor="none")
    ax.set_xlim(limits)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", labelsize=10, color=LINE, labelcolor=GRAY, pad=4)
    ax.grid(axis="x", color=LINE, lw=0.75)
    ax.axvline(0, color=INK, lw=1.25, zorder=2)
    group = -1
    for i, (n, key, direct, u, a, b) in enumerate(rows):
        y = top - (i + 0.5) * dy
        if i == 0 or n != rows[i - 1][0]:
            group += 1
            fig.add_artist(
                Line2D(
                    [LEFT, RIGHT],
                    [y + dy / 2] * 2,
                    transform=fig.transFigure,
                    color=LINE,
                    lw=0.8,
                )
            )
        if group % 2 == 0:
            fig.add_artist(
                Rectangle(
                    (LEFT - 0.003, y - dy / 2),
                    RIGHT - LEFT + 0.006,
                    dy,
                    transform=fig.transFigure,
                    facecolor="#f2f6f9",
                    edgecolor="none",
                    zorder=-1,
                )
            )
        fig.text(LEFT, y, n, weight="bold", size=11, va="center", color=INK)
        fig.text(0.092, y, key.translate(LABEL), size=12, va="center", color=INK)
        digits = max(-Decimal(str(v)).as_tuple().exponent for v in (direct, u))
        center = f"{direct:.{digits}f}"
        uncertainty = f"{u:.{digits}f}"
        fig.text(
            0.302,
            y,
            f"{center} ± {uncertainty}",
            size=10.2,
            family="DejaVu Sans Mono",
            va="center",
            ha="right",
            color=INK,
        )
        if not limits[0] < min(-u, a, b) or not max(u, a, b) < limits[1]:
            raise ValueError(f"axis would clip {n} {key}")
        ax.barh(i, 2 * u, left=-u, height=0.54, color=BAR, linewidth=0, zorder=1)
        for x, v, c, dy_marker, marker in (
            (ATOM_X, a, TEAL, -0.152, "o"),
            (NIST_X, b, ORANGE, 0.152, "D"),
        ):
            ax.plot(
                v,
                i + dy_marker,
                marker=marker,
                ls="none",
                ms=7.6 if marker == "o" else 6.7,
                color=c,
                mec="white",
                mew=0.85,
                zorder=4,
            )
            fig.text(
                x,
                y,
                f"{v:+.3f}".replace("-", "−"),
                va="center",
                ha="right",
                family="DejaVu Sans Mono",
                size=10.9,
                color=c,
            )
    fig.add_artist(
        Line2D(
            [LEFT, RIGHT], [bottom] * 2, transform=fig.transFigure, color=LINE, lw=0.9
        )
    )
    return bottom


def main():
    fig = plt.figure(figsize=(13.0, 14.6), facecolor="white")
    fig.text(
        LEFT,
        0.965,
        "L–M emission energies against experiment",
        size=23,
        weight="bold",
        color=INK,
    )
    fig.text(
        LEFT,
        0.939,
        "28 lines across nine elements. The plot and right columns show predicted minus measured photon energies in eV.",
        size=12,
        color=GRAY,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ms=8, color=TEAL, ls="none", label="AtomX"),
            Line2D(
                [], [], marker="D", ms=7, color=ORANGE, ls="none", label="NIST Theory"
            ),
            Rectangle(
                (0, 0),
                1,
                1,
                edgecolor="none",
                facecolor=BAR,
                label="NIST Direct uncertainty about zero",
            ),
        ],
        loc="center left",
        bbox_to_anchor=(LEFT - 0.007, 0.912),
        frameon=False,
        ncol=3,
        fontsize=11,
        labelcolor=INK,
        columnspacing=2.2,
        handlelength=1.6,
        handletextpad=0.6,
        borderaxespad=0,
    )
    end = draw(
        fig,
        "ba",
        0.873,
        "A   Previously evaluated lines  ·  20",
        (-2.5, 1.5),
        np.arange(-2.5, 1.6, 0.5),
    )
    end = draw(
        fig,
        "new",
        end - 0.049,
        "B   Newly evaluated lines  ·  8",
        (-2.5, 6.1),
        np.arange(-2, 7),
    )
    fig.text(
        LEFT,
        end - 0.051,
        "Data from NIST SRD 128, X-Ray Transition Energies. Error scales differ between panels. Each line has equal weight.",
        color=GRAY,
        size=10.5,
    )
    fig.savefig(HERE / "lines.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
