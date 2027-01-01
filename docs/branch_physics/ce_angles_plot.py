"""Draw the two laboratory comparisons without a fitted energy origin."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from docs.branch_physics import transfer

ROOT = Path(__file__).resolve().parent
INK = "#172E45"
FIRST = "#087977"
SECOND = "#BD512B"


def _points(ax, rows, labels, limits):
    ax.axvspan(-1, 1, color="#e1eee5", zorder=0)
    ax.axvline(0, color="#76948E", lw=1)
    for i, record in enumerate(rows):
        if i % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color="#50657b", alpha=0.035, lw=0)
        for j, color in enumerate([FIRST, SECOND]):
            y = i + (-0.115 if j == 0 else 0.115)
            a, b = [
                record[s]["relative"][j] * 100
                for s in (transfer.PRIMARY, transfer.SECOND)
            ]
            ax.scatter([a], [y - 0.055], color=color, s=42, zorder=3)
            ax.scatter(
                [b],
                [y + 0.055],
                edgecolor=color,
                linewidth=1.5,
                facecolor="white",
                marker="s",
                s=30,
                zorder=4,
            )
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xlim=limits,
        ylim=(len(rows) - 0.5, -0.5),
    )
    ax.grid(axis="x", lw=0.5, color="#d7dfe2")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK)
    ax.set_xlabel("相对实验带位的误差  (%)", color=INK, labelpad=8)


def plot():
    refined = json.loads((ROOT / "ce_refine.json").read_text())["results"]
    angles = json.loads((ROOT / "ce_angles.json").read_text())["results"]
    with plt.rc_context(
        {"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 11}
    ):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.6))
        fig.subplots_adjust(left=0.145, right=0.97, bottom=0.195, top=0.71, wspace=0.53)
        fig.text(
            0.036,
            0.912,
            "Ce:YAG    氧配位方向改变两带间距，基组影响绝对带位",
            color=INK,
            fontsize=19,
            weight="bold",
        )
        entries = [Line2D([], [], color=c, lw=3) for c in (FIRST, SECOND)]
        entries.extend(
            [
                Line2D([], [], color=INK, marker=m, mfc=f, ls="none")
                for m, f in (("o", INK), ("s", "white"))
            ]
        )
        entries.append(Line2D([], [], color="#e1eee5", lw=8))
        fig.legend(
            entries,
            ["第一带", "第二带", "Xu 2007", "Assylbayev 2025", "±1% 目标"],
            ncol=5,
            loc="upper left",
            bbox_to_anchor=(0.027, 0.886),
            frameon=False,
            handlelength=1.55,
            labelcolor=INK,
        )
        a.set_title(
            "固定氧基组，改变方向",
            loc="left",
            fontsize=14,
            color=INK,
            weight="bold",
            pad=12,
        )
        b.set_title(
            "加密气相解，扩大氧基组",
            loc="left",
            fontsize=14,
            color=INK,
            weight="bold",
            pad=12,
        )
        _points(
            a,
            [angles[k]["mean_field"] for k in ("control", "B_dir", "C_dir", "E_dir")],
            ["母晶", "局域波函数 B", "局域 DFT C", "全晶 DFT E"],
            (-8, 5),
        )
        _points(
            b,
            [
                refined[k][d]["mean_field"]
                for k in refined
                for d in ("control", "B_dir")
            ],
            [
                f"{k}   {d}"
                for k in ("6-31G", "def2-SVP", "def2-TZVP")
                for d in ("母晶", "B")
            ],
            (-8, 8),
        )
        fig.text(
            0.036,
            0.036,
            "均采用相同的 EXAFS 键长和杂化平均场。左图为 def2-SVP、ns=50，右图为 ns=100。方块与圆点仅在纵向错开。",
            color="#455b70",
            fontsize=10.5,
        )
        fig.savefig(ROOT / "ce_angles.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    plot()
