"""Replot retrospective observations without selecting the better prediction."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics.ce_ct_plot import BLUE, FAINT, INK, MUTED, RED, TEAL
from docs.branch_physics.ce_variational_plot import read


def scores():
    outer = read("outer")["rows"]
    cases = read("outer_exact")["cases"]
    for case in cases[1:]:
        name = case["geometry"]
        ctrl = outer[case["index"]]
        if name != ctrl["structure"]["geometry"]:
            raise ValueError("mismatched crystal")
        key = name if case["index"] < 10 else "series"
        yield [
            line["bands"][key]["relative"]
            for line in (ctrl["variants"][0], case["rows"][0])
        ]


def plot():
    rc = {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        fig.subplots_adjust(
            left=0.08, right=0.974, top=0.817, bottom=0.115, hspace=0.62, wspace=0.43
        )
        fig.text(
            0.023,
            0.932,
            "Ce 吸收光谱   /   逐样品误差与物理对照",
            size=20,
            weight="bold",
        )
        fig.text(
            0.025,
            0.879,
            "绝对波数   ·   不作能量平移   ·   第一排空心与实心分别为投影交换和四中心交换",
            color=MUTED,
            size=11,
        )
        fig.text(0.763, 0.911, "●   第一带", color=TEAL, size=12, weight="bold")
        fig.text(0.87, 0.911, "◆   第二带", color=BLUE, size=12, weight="bold")
        a, b, c, d, e, f = axes.flat
        for ax, title in zip(
            axes.flat,
            [
                "01   单晶与外延膜",
                "02   粉末同系列衍射结构",
                "03   外层氧基组的影响",
                "04   有限屏蔽的交换对照",
                "05   中性电荷转移振电谱",
                "06   含基态的交叉计时",
            ],
            strict=True,
        ):
            ax.set_title(title, loc="left", size=12.5, pad=13, weight="bold")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(FAINT)
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
        z = np.array(list(scores())) * 100
        u = read("outer")["rows"][1]["variants"]
        v = read("outer_exact")["cases"][0]["rows"]
        delta = np.array(
            [
                [
                    np.subtract(
                        r["bands"]["bands_cm1"][:2], u[1]["bands"]["bands_cm1"][:2]
                    )
                    for r in (u[r["control"]], r)
                ]
                for r in v
            ]
        )
        for ax, names, values, lim, label in [
            (
                a,
                ["Xu", "Assylbayev", "EFG", "外延膜"],
                z[:4],
                (-3.3, 1.3),
                "成分迁移后的相对误差  (%)",
            ),
            (
                b,
                ["x = 0.006", "x = 0.17", "x = 0.21"],
                z[4:],
                (-6, 6),
                "相对系列约值的误差  (%)",
            ),
            (
                c,
                ["DZ", "aug-DZ", "TZ"],
                delta,
                (-820, 100),
                "相对 DZ 投影交换的位移  (cm⁻¹)",
            ),
        ]:
            if ax is not c:
                ax.axvspan(-1, 1, color="#e3f3ed")
            ax.axvline(0, c=MUTED, lw=0.85)
            ax.set_yticks(range(len(names)), names)
            ax.set_ylim(len(names) - 0.48, -0.52)
            ax.grid(axis="x", c=FAINT, lw=0.55)
            ax.set_xlim(*lim)
            for j, (col, m) in enumerate(((TEAL, "o"), (BLUE, "D"))):
                y = np.arange(len(names)) - 0.13 + j * 0.26
                ax.hlines(y, values[:, 0, j], values[:, 1, j], color=col, lw=1.2)
                for k in (0, 1):
                    ax.scatter(
                        values[:, k, j],
                        y,
                        facecolor=col if k else "white",
                        edgecolor=col,
                        s=38,
                        marker=m,
                        zorder=3,
                    )
            ax.set_xlabel(label, labelpad=8)
        vertex = read("permutation")["bands"]
        ref = u[1]["bands"]["yag-xu-2007"]["observed_cm1"]
        names = ["原双侧", "反对称", "电荷腿", "Xu 实验"]
        vals = (
            np.array(
                [vertex[k]["bands_cm1"][:2] for k in ("paired", "projected", "charge")]
                + [ref]
            )
            / 1000
        )
        d.set_yticks(range(4), names)
        d.set_ylim(3.47, -0.43)
        d.grid(axis="x", c=FAINT)
        d.hlines(range(4), *vals.T, color=MUTED, lw=1)
        for i, (col, m) in enumerate(((TEAL, "o"), (BLUE, "D"))):
            d.scatter(vals[:, i], range(4), color=col, s=35, marker=m, zorder=3)
        d.set_xlabel("独立 SVP 模型  (10³ cm⁻¹)", labelpad=8)
        vib = read("ct_transport")
        for r, col, label in zip(
            vib["results"], [MUTED, TEAL], ["原始 Mg 几何", "键价约束几何"], strict=True
        ):
            stick = r["quadratic"]["sticks"]
            e.vlines(
                stick["energy_eV"],
                0,
                np.array(stick["oscillator_strength"]) * 1e4,
                color=col,
                label=label,
                lw=1.9,
            )
        e.axvline(vib["onset_eV"], color=RED, ls="--", lw=1.3, label="实验起始约值")
        e.set(xlim=(2.91, 4.55), ylim=(0, 4.55), ylabel="振子强度  (10⁻⁴)")
        e.legend(loc="upper left", frameon=False, fontsize=9)
        e.set_xlabel("光子能量  (eV)", labelpad=8)
        t = read("outer_clock")
        w = [r["wall_s"] for r in t["runs"]]
        f.barh(range(4), w, height=0.5, color=[MUTED, BLUE, BLUE, MUTED])
        for i, q in enumerate(w):
            f.text(q + 0.02 * max(w), i, f"{q:.1f}", va="center")
        f.set_yticks(range(4), ["A 原法", "B 分块", "B 分块", "A 原法"])
        f.set(xlim=(0, 1.24 * max(w)), ylim=(3.5, -0.5))
        f.set_xlabel(
            "全程实测秒数" + ("，负载超限" if not t["load_ok"] else ""), labelpad=8
        )
        fig.text(
            0.025,
            0.029,
            "绿色区间表示 ±1%。三套粉末结构共用一组近似吸收位置。振电谱为零温局域呼吸模，未拟合展宽。",
            color=MUTED,
            size=10,
        )
        fig.savefig(Path(__file__).with_name("ce_outer.png"), dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    plot()
