"""Draw the no-fit checks from the archived Ce records."""

from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics.ce_ct_plot import BLUE, FAINT, INK, MUTED, RED, TEAL
from docs.branch_physics.ce_variational_plot import read

GOLD = "#ba7425"
COLORS = (TEAL, BLUE)


def pair(ax, names, values):
    for i, color in enumerate(COLORS):
        ax.scatter(
            np.array(values)[:, i],
            np.arange(len(names)) + (i - 0.5) * 0.27,
            marker=("o", "D")[i],
            s=40,
            color=color,
            lw=0,
            zorder=3,
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.45, -0.55)
    ax.axvline(0, color=MUTED, lw=0.7)


def plot():
    s = read("survey")["static128"]
    bulk = ["yag-xu-2007", "yag-assylbayev-2025", "paterek", "film", "zapadlik"]
    g = read("grid128")["ion"]
    ct = read("ct_motion")
    vertex = read("screen_vertex")["bands"]
    spin = read("spin_screen")["bands"]
    rc = {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
        fig.subplots_adjust(
            left=0.087, right=0.976, top=0.795, bottom=0.122, hspace=0.60, wspace=0.47
        )
        fig.text(
            0.025, 0.923, "Ce 光谱  |  固定归属下的精度与耗时", size=21, weight="bold"
        )
        fig.text(
            0.026,
            0.868,
            "逐样品比较绝对波数    /    不平移、不按实验挑选基组    /    计算覆盖不同的面板分别验收",
            color=MUTED,
            size=11,
        )
        fig.text(0.772, 0.906, "●   第一吸收带", color=TEAL, size=11, weight="bold")
        fig.text(0.883, 0.906, "◆   第二吸收带", color=BLUE, size=11, weight="bold")
        titles = (
            "A    气相 Ce IV · 128 样条",
            "B    Ce³⁺ · cc-pV5Z 对实验",
            "C    氧基组增量 · 静态场",
            "D    交换顶角 · SVP 对 Xu",
            "E    Ce⁴⁺ · 两种 Mg 六配位环境",
            "F    含基态耗时 · TZVP 六次附着",
        )
        for ax, title in zip(axs.flat, titles, strict=True):
            ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=12)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=FAINT, lw=0.8)
            ax.tick_params(length=0, pad=6)
        a, b, c, d, e, f = axs.flat
        line = list(g["lines"].values())
        y = np.arange(len(line))
        vals = [x["error_cm1"] for x in line]
        a.barh(y, vals, color=BLUE, height=0.42)
        a.set_yticks(y, [f"{x['measured_nm']:.3f} nm" for x in line])
        a.set_ylim(2.56, -0.56)
        for j, x in enumerate(vals):
            a.text(x + 4, j, f"{x:.1f}", color="white", va="center", weight="bold")
        a.set_xlim(-205, 2)
        a.set_xlabel("计算 − NIST 实测  (cm⁻¹)")
        b.axvspan(-1, 1, color="#e2f3ed")
        pair(
            b,
            ["Xu", "Assylbayev", "Páterek", "薄膜 LPE", "Mg 系列"],
            [100 * np.array(s[5]["bands"][k]["relative"]) for k in bulk],
        )
        b.set_xlim(-3.35, 1.2)
        b.set_xlabel("带位相对误差  (%)     浅绿为 ±1%")
        inc = [(3, 4), (4, 5), (6, 5), (2, 5), (2, 10), (9, 10)]
        pair(
            c,
            ["加 g", "加 h", "换辅助基", "Q → 5", "Q 加弥散", "弥散 T → Q"],
            [
                np.subtract(
                    s[j]["bands"]["bands_cm1"][:2], s[i]["bands"]["bands_cm1"][:2]
                )
                for i, j in inc
            ],
        )
        c.margins(x=0.09)
        c.set_xlabel("cc 系列带位变化  (cm⁻¹)")
        models = [vertex[k] for k in ("static36", "dynamic36", "vertex36")] + [
            spin["vertex"],
            spin["paired"],
        ]
        pair(
            d,
            ["静态", "动态", "单侧交换", "冻结浴单侧", "冻结浴双侧"],
            [100 * np.array(x[bulk[0]]["relative"]) for x in models],
        )
        d.set_xlim(-9, 90)
        d.set_xlabel("带位相对误差  (%)")
        e.axvline(ct["onset_eV"], color=RED, ls="--", lw=1.6)
        e.text(ct["onset_eV"] + 0.05, -0.44, "实验起始约 3.76", color=RED, fontsize=9)
        for j, r in enumerate(ct["results"]):
            for k, color, marker in [("first", MUTED, "s"), ("last", GOLD, "^")]:
                energy = r["release"][k]["energy_eV"]
                e.scatter(energy, j, color=color, marker=marker, s=60, zorder=3)
                e.text(
                    energy - (0.13 if k == "last" and j == 1 else 0),
                    j + 0.18,
                    f"{energy:.3f}",
                    ha="center",
                    color=color,
                    weight="bold",
                )
        e.set_yticks([0, 1], ["原结构", "键价约束"])
        e.set_ylim(1.5, -0.66)
        e.set_xlim(2.85, 6.2)
        e.set_xlabel("能量  (eV)     方块为锚定态，三角为不同驻点")
        for j, name in enumerate(("parallel", "parallel_load")):
            times = read(name)["runs"]
            orig, new = [
                median(r["wall_s"] for r in times[:4] if r["method"] == m)
                for m in ("serial", "parallel")
            ]
            f.barh(j - 0.14, orig, height=0.23, color="#c2d1df")
            f.barh(j + 0.14, new, height=0.23, color=TEAL)
            f.text(orig - 4, j - 0.14, f"{orig:.2f} s", ha="right", va="center")
            f.text(
                new + 5,
                j + 0.14,
                f"{new:.2f} s   ·   {orig / new:.2f}×",
                color=TEAL,
                va="center",
                weight="bold",
            )
        f.set_ylim(1.55, -0.55)
        f.set_yticks([0, 1], ["单独运行", "并发负载"])
        f.set_xlabel("两次墙钟中位数  (s)     灰为逐态，绿为并行")
        fig.text(
            0.026,
            0.029,
            "静态晶体以 128 样条复算。动态交换与计时均用 120 样条，分别对应 SVP 与 TZVP。Ce⁴⁺ 垂直激发与吸收起始的差值仅作诊断。",
            color=MUTED,
        )
        fig.savefig(Path(__file__).with_name("ce_screen.png"), dpi=145)
        plt.close(fig)


if __name__ == "__main__":
    plot()
