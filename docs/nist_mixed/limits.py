"""Conditional first-generation Ca K spectrum and Ba common-mode diagnostic."""

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_mixed import channel
from docs.nist_mixed.plot import BLUE, HERE, INK, LIGHT, MUTED, ORANGE, TEAL, read


def emission(ax, model, refs, window, label):
    values = model["spectrum"]
    y = np.asarray(values["density_per_eV"])
    x = values["start_eV"] + np.arange(len(y)) * values["step_eV"]
    m = (x >= window[0]) & (x <= window[1])
    ax.plot(x[m], y[m], c=TEAL, lw=2.0)
    ax.fill_between(x[m], 0, y[m], color=TEAL, alpha=0.08)
    for name, (value, unc, peak) in refs.items():
        ax.axvspan(value - unc, value + unc, ymax=0.85, color=ORANGE, alpha=0.14, lw=0)
        ax.axvline(value, ymax=0.85, color=ORANGE, lw=1.1, ls="--")
        ax.text(
            value,
            y[m].max() * 1.11,
            f"{name}  {peak - value:+.3f}",
            ha="center",
            color=ORANGE,
            fontsize=10,
            weight="bold",
        )
    ax.set(
        xlabel="Photon energy (eV)",
        ylabel="Photon probability per eV",
        xlim=window,
        ylim=(0, y[m].max() * 1.22),
    )
    ax.set_title(label, loc="left", weight="bold")
    ax.ticklabel_format(axis="x", useOffset=False)


def main():
    ca = read("ca")
    panel = channel.replay(read("pv"))
    if ca["report"]["beats_both"] or any(
        x["passed"] for x in panel["equal_steps"].values()
    ):
        raise ValueError("update diagnostic labels")
    model = ca["cases"]["200"]["spectra"]["full"]
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": LIGHT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4))
    fig.subplots_adjust(
        left=0.091, right=0.972, bottom=0.145, top=0.86, hspace=0.57, wspace=0.25
    )
    fig.text(
        0.046,
        0.94,
        "Ca line shifts and the Ba continuum test",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.046,
        0.9,
        "Ca    Calculated first-generation emission in green. Bands show NIST Direct and its uncertainty. Labels give peak minus Direct in eV.",
        color=MUTED,
    )
    refs = {
        k: (v["direct_eV"], v["direct_unc_eV"], model["predicted_peaks_eV"][k])
        for k, v in ca["kl_reference"]["lines"].items()
    }
    emission(axes[0, 0], model, refs, (3684, 3695), "A    Ca Kα")
    km = ca["observations"]["km"]
    emission(
        axes[0, 1],
        model,
        {"KM₂,₃": (km["direct_eV"], km["uncertainty_eV"], model["beta_eV"])},
        (4007, 4020),
        "B    Ca Kβ blend",
    )
    for ax, key, title in zip(
        axes[1],
        ("L2M1", "L"),
        ("C    Ba L₂M₁ line", "D    Ba L₂M₁ − L₃M₁ interval"),
        strict=True,
    ):
        for variant, color, legend, style in [
            ("equal", BLUE, "11/11", "o-"),
            ("unequal", TEAL, "10/11", "s--"),
        ]:
            series = panel[variant]
            ns = sorted(map(int, series))
            y = [
                1000
                * (
                    series[str(n)]["lines_eV"][key]
                    - panel["equal"]["200"]["lines_eV"][key]
                )
                for n in ns
            ]
            ax.plot(ns, y, style, c=color, label=legend, lw=2)
        ax.set(
            xlabel="Neutral-field splines",
            ylabel="Change (meV)",
            xticks=[160, 200, 260, 320],
        )
        ax.set_title(title, loc="left", weight="bold")
        ax.axhline(0, color=MUTED, lw=0.65, zorder=-1)
        ax.legend(
            frameon=False, loc="lower left" if key == "L2M1" else "upper right", ncol=2
        )
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, lw=0.65)
    fig.text(
        0.046,
        0.056,
        "Ba    Both bases use the same 75 bohr box. Changes are relative to the 200-spline 11/11 calculation. Vertical scales differ.",
        color=MUTED,
    )
    fig.text(
        0.046,
        0.024,
        "The common M₁ contribution cancels in the interval. Both absolute lines fail the 10 meV radial test.",
        color=ORANGE,
        weight="bold",
    )
    fig.savefig(HERE / "limits.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
