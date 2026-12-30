"""Regenerate the signed 10 K EXAFS overlay and additive full-window comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import cu_k_heldout as held

INK, MUTED, GREEN, ORANGE, BLUE = "#112d42", "#486375", "#077b70", "#c05522", "#48649b"


def draw():
    targets, curves = held.inputs()
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aabcc8",
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.4), sharey="row", height_ratios=[1.15, 1]
    )
    fig.subplots_adjust(
        top=0.79, hspace=0.72, bottom=0.14, wspace=0.12, left=0.085, right=0.97
    )
    fig.text(0.04, 0.937, "Cu K 边  ·  10 K 铜箔独立扫描", weight="bold", fontsize=19)
    fig.text(
        0.04,
        0.888,
        "NSLS X11A   /   XASLIB #91    ·    两种能零下的同核比较，未拟合相位或振幅",
        color=MUTED,
        fontsize=11,
    )
    k = held.K
    for i, (key, y) in enumerate(targets.items()):
        data = held.evaluate(y, curves)
        a, f = (data["scores"][m] for m in ["atomx_kernel", "feff_kernel"])
        upper, lower = axes[:, i]
        ref = ["导数峰", "扫描头最近采样点"][i]
        upper.set_title(
            f"{ref}   {held.EDGES[key]:.3f} eV",
            loc="left",
            pad=12,
            fontsize=12,
            weight="bold",
        )
        upper.set_title(
            f"R   {a['R']:.4f}  /  {f['R']:.4f}",
            loc="right",
            pad=12,
            color=MUTED,
            fontsize=10,
        )
        upper.plot(k, y, color=INK, lw=1.3, marker=".", markersize=4, label="透射实验")
        upper.plot(
            k, k**2 * curves["atomx_kernel"], lw=2, color=GREEN, label="atomx + 卫星核"
        )
        upper.plot(
            k,
            k**2 * curves["feff_kernel"],
            lw=1.8,
            color=ORANGE,
            linestyle="--",
            label="FEFF10 + 同核",
        )
        upper.set(xlim=(3, 9), xlabel="k (Å⁻¹)")
        upper.axhline(0, color="#c1cfd8", lw=0.8, zorder=-1)
        lower.set_title(
            "各段对全窗 ΔR 的贡献", loc="left", fontsize=12, pad=10, weight="bold"
        )
        lower.set_title(
            f"总差值   {a['R'] - f['R']:+.5f}",
            loc="right",
            pad=10,
            color=MUTED,
            fontsize=10,
        )
        x = np.arange(3)
        lower.axhline(0, color=MUTED, lw=0.8)
        for offset, term, title, color in (
            (-0.24, "delta_amplitude", "振幅项", BLUE),
            (0, "delta_angle", "方向项", "#cb9650"),
            (0.24, "delta_R", "两项合计", INK),
        ):
            heights = [v[term] for v in data["signed_full_R"].values()]
            lower.bar(x + offset, heights, 0.225, color=color, label=title)
        lower.set_xticks(x, ["3 ≤ k < 5", "5 ≤ k < 7", "7 ≤ k ≤ 9"])
        lower.set(ylim=(-0.029, 0.022), yticks=np.arange(-0.02, 0.03, 0.01))
        for ax in upper, lower:
            ax.grid(axis="y", lw=0.6, color="#e2e9ef")
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7)
    axes[0, 0].set_ylabel("k²χ (Å⁻²)")
    axes[1, 0].set_ylabel("ΔR  (atomx − FEFF10)")
    for ax, pos in [(axes[0, 0], (0.968, 0.944)), (axes[1, 0], (0.56, 0.091))]:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=3,
            frameon=False,
            loc="upper right",
            bbox_to_anchor=pos,
            columnspacing=1.4,
        )
    fig.text(0.97, 0.056, "ΔR 为负时 atomx 残差较小", ha="right", color=MUTED)
    fig.savefig(Path(__file__).with_name("comparison.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
