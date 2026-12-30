"""Plot both reductions of XASLIB 92 against unchanged 293 K predictions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import cu_k_transfer_validation as v


def draw(output):
    k = v.foil.GRID
    theory = v.predictions()
    report = json.loads((v.HERE / "report.json").read_text())
    energy, mu, *_ = v.transmission(v.checked(v.XDI, v.XDI_SHA))
    labels = {
        "atomx": ("atomx   1/3", "#01796e", "-"),
        "previous": ("atomx   3/5", "#8594b4", "--"),
        "feff": ("FEFF10", "#cd6823", "-."),
    }
    navy, muted = "#142f43", "#536e82"
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.edgecolor": "#bdcbd4",
            "xtick.color": muted,
            "ytick.color": muted,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.1), sharex="col", sharey="row")
    fig.subplots_adjust(
        top=0.765, bottom=0.165, left=0.101, right=0.975, hspace=0.195, wspace=0.12
    )
    fig.text(
        0.045,
        0.928,
        "Cu K 边    /    新扫描上的室温铜箔检验",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.045,
        0.87,
        "2001 年 APS 13-ID-C    ·    同一透射谱的两种能零    ·    固定 293 K 预测与实测边台阶",
        fontsize=11,
        color=muted,
    )
    for i, (name, edge) in enumerate(v.EDGES.items()):
        target, _ = v.independent(energy, mu, edge)
        data = v.compare(theory, target)
        top, bottom = axes[:, i]
        title = ("导数峰", "文件头")[i] + f"     {edge:.1f} eV"
        top.set_title(
            title, loc="left", color=navy, fontsize=12, fontweight="bold", pad=10
        )
        for ax in (top, bottom):
            ax.axvspan(7, 9, color="#eff5f6", zorder=-9)
            ax.grid(axis="y", color="#dae3ea", lw=0.65)
            ax.set_xlim(3, 9)
            ax.axhline(0, color="#afbec9", lw=0.9, zorder=0)
        top.plot(
            k, target, color=navy, marker="o", ms=3, lw=1.55, label="实验", zorder=4
        )
        for j, (key, (label, color, style)) in enumerate(labels.items()):
            score = data["scores"][key]
            for quantity, value in score.items():
                np.testing.assert_allclose(
                    value,
                    report["results"][name]["scores"][key][quantity],
                    atol=1e-9,
                    rtol=0,
                )
            z = k**2 * theory[key]
            for ax, curve in ((top, z), (bottom, z - target)):
                ax.plot(
                    k,
                    curve,
                    label=label,
                    lw=1.9 if j == 0 else 1.6,
                    ls=style,
                    color=color,
                    zorder=3.5 - j,
                )
        bottom.set_xlabel("k   (Å⁻¹)")
    axes[0, 0].set_ylabel("k²χ   (Å⁻²)")
    axes[1, 0].set_ylabel("计算 − 实验   (Å⁻²)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.045),
        frameon=False,
    )
    fig.text(
        0.5,
        0.022,
        "XASLIB 92   ·   Matt Newville   ·   CC0        |        浅色区域为 7–9 Å⁻¹",
        color=muted,
        ha="center",
        fontsize=9,
    )
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
