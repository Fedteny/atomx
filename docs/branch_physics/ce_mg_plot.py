"""Replot the distinct charge sectors, configuration increments and timing trials."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics.ce_ct_plot import BLUE, FAINT, INK, MUTED, RED, TEAL

ROOT = Path(__file__).resolve().parent


def _read(name):
    return json.loads((ROOT / f"ce_{name}.json").read_bytes())


def _axes(a, b, c, d):
    ct = _read("mg_results")
    ctrl = _read("blocking")
    rows = list(ct["results"])
    sites = ["周期六配位", "周期四配位", "稀释六配位", "稀释四配位"]
    y = np.arange(len(rows))[::-1]
    edge = ct["onset_eV"]
    a.axvline(edge, color=MUTED, ls="--", lw=1)
    a.text(edge + 0.08, 3.65, "实验起始约 3.76 eV", color=MUTED, fontsize=9)
    for key, label, mark, color in [
        ("tdhf", "TDHF", "o", BLUE),
        ("joint", "双对相干", "D", TEAL),
        ("three", "三对相干", "^", RED),
    ]:
        energy = [ct["results"][k]["minus_onset_eV"][key] + edge for k in rows]
        a.scatter(energy, y, marker=mark, label=label, s=46, c=color, zorder=3)
    a.set(
        yticks=y,
        yticklabels=sites,
        xlim=(3.05, 8.45),
        ylim=(-0.9, 4.1),
        xlabel="垂直能量  (eV)",
    )
    a.legend(ncol=3, loc="lower right", fontsize=9, columnspacing=1.1)
    fields = [ctrl["results"][k]["partition"] for k in rows]
    for name, color, label in [
        ("block_at_2_eV", RED, "冻结轨道"),
        ("third_configuration_eV", TEAL, "放开第三个组态"),
    ]:
        b.barh(
            y,
            [v[name] * 1000 for v in fields],
            height=0.37,
            label=label,
            color=color,
            zorder=2,
        )
    for i, f in zip(y, fields, strict=True):
        b.text(
            -18,
            i,
            f"{1000 * f['third_configuration_eV']:.1f}",
            ha="right",
            va="center",
            color=TEAL,
        )
        b.text(
            f["block_at_2_eV"] * 1000 + 7,
            i,
            f"+{1000 * f['block_at_2_eV']:.1f}",
            va="center",
            color=RED,
        )
    b.set(
        yticks=y,
        yticklabels=sites,
        xlim=(-83, 385),
        ylim=(-0.9, 4.1),
        xlabel="能量变化  (meV)",
    )
    b.legend(ncol=2, loc="upper right", fontsize=9)
    table = _read("precision")["results"]
    c.axhspan(-1, 1, fc=TEAL, alpha=0.1)
    c.axhline(0, c=MUTED, lw=0.8)
    for name, color, title in [
        ("original", RED, "孤立 Ce"),
        ("counterpoise", TEAL, "匹配参考"),
    ]:
        x = np.arange(3)
        for n, marker, ls in [(0, "o", "-"), (1, "s", "--")]:
            error = [
                row["bands"][name]["paterek"]["relative"][n] * 100
                for row in table.values()
            ]
            c.plot(
                x,
                error,
                marker=marker,
                ls=ls,
                lw=1.8,
                color=color,
                label=f"{title} · 带 {n + 1}",
            )
    c.set(
        xticks=x,
        xticklabels=["SVP", "TZVP", "QZVP"],
        ylabel="带位偏差  (%)",
        ylim=(-16.4, 1.5),
        xlim=(-0.15, 2.15),
        xlabel="氧轨道基组    ·    Ce 径向样条数 120",
    )
    c.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.9),
        fontsize=9,
        columnspacing=1.3,
    )
    trials = _read("speed")["runs"]
    for i, method, color in [
        (2, "serial", MUTED),
        (1, "batch", BLUE),
        (0, "fused", TEAL),
    ]:
        t = np.array([r["wall_s"] for r in trials if r["method"] == method])
        d.barh(i, np.median(t), color=color, height=0.39, alpha=0.83)
        d.scatter(
            t,
            i + np.linspace(-0.11, 0.11, 3),
            color=INK,
            edgecolor="white",
            s=36,
            zorder=3,
            lw=0.8,
        )
        d.text(
            max(t) + 1, i, f"{np.median(t):.2f} s", ha="left", va="center", color=INK
        )
    d.set(
        yticks=[2, 1, 0],
        yticklabels=["逐态", "三态批量", "基态共用"],
        xlabel="含基态、GW、六次附着与评分的墙钟  (s)",
        ylim=(-0.55, 2.55),
    )
    d.set_xlim(0, max(r["wall_s"] for r in trials) * 1.22)


def plot():
    style = {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": FAINT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "xtick.color": INK,
        "ytick.color": INK,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.1))
        fig.subplots_adjust(
            left=0.107, right=0.964, bottom=0.13, top=0.835, hspace=0.58, wspace=0.37
        )
        fig.text(
            0.033,
            0.919,
            "Ce:YAG    |    缺陷环境、基组与端到端性能",
            fontsize=20,
            weight="bold",
        )
        for ax, title in zip(
            axes.flat,
            [
                "A    Ce⁴⁺  首个电荷转移亮态",
                "B    双对到三对的能量分解",
                "C    Ce³⁺  对照独立 EFG 单晶两带",
                "D    三次重建的中位数与各次实测",
            ],
            strict=True,
        ):
            ax.set_title(
                title, loc="left", fontsize=13, weight="bold", pad=12, color=INK
            )
            ax.grid(axis="y" if ax == axes[1, 0] else "x", color=FAINT, lw=0.6)
            ax.set_axisbelow(True)
        _axes(*axes.flat)
        fig.text(
            0.033,
            0.03,
            "A 的虚线是吸收起始，离散线不等于吸收边。C 的阴影为 ±1%。D 固定 SVP、50 个径向样条和两个 CPU 核，单独检验算法等价性。",
            color=MUTED,
        )
        fig.savefig(ROOT / "ce_mg.png", dpi=142)
        plt.close(fig)


if __name__ == "__main__":
    plot()
