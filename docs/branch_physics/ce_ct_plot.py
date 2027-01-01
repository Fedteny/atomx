"""Replot compensated CT and the distinct three-state attachment benchmark."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics import transfer

ROOT = Path(__file__).resolve().parent
INK = "#1c3449"
MUTED = "#52697c"
TEAL = "#007872"
RED = "#bd492a"
BLUE = "#3e66ab"
FAINT = "#d8e3eb"


def _plot(a, b, c, d, ct, joint, clock):
    edge = ct["CeIV_edge_eV"]
    cases = ct["CeIV"]
    a.axvline(edge, color=MUTED, ls="--", lw=1)
    a.text(edge, 25.8, f"  实验起始约 {edge:.2f} eV", color=MUTED, va="top")
    x = cases["Mg_oct"]["response"]
    for selected, color, label in [
        (True, TEAL, "O p → 4f 占主导"),
        (False, "#acbcca", "其他"),
    ]:
        lines = [
            l for l in x["tdhf"]["lines"] if (l["oxygen_p_to_4f"] >= 0.5) == selected
        ]
        a.vlines(
            [l["energy_eV"] for l in lines],
            0,
            [l["oscillator_strength"] * 1e3 for l in lines],
            color=color,
            lw=1.7,
            label=label,
        )
    a.set(
        xlim=(3, 10),
        ylim=(0, 27),
        ylabel="振子强度  f × 10³",
        xlabel="垂直激发能  (eV)",
    )
    a.legend(loc="center left", bbox_to_anchor=(0.02, 0.66))
    b.axvline(edge, color=MUTED, ls="--", lw=1)
    names = [
        "六配位 Mg",
        "六配位 Al",
        "四配位 Mg",
        "四配位 Al",
        "Mg 母晶几何",
        "Mg 旧辅助基",
    ]
    for i, r in enumerate(cases.values()):
        t = r["response"]
        s = t["state_specific"]
        pts = [
            t["tdhf"]["first_bright_ct"]["energy_eV"],
            s["clamped"]["relaxed_eV"],
            s["relaxed_eV"],
        ]
        b.axhline(i, lw=0.8, color=FAINT, zorder=0)
        for z, color, marker, label in zip(
            pts,
            (TEAL, BLUE, RED),
            ("o", "|", "D"),
            ("TDHF", "固定外层", "响应外层"),
            strict=True,
        ):
            b.scatter(
                z,
                i,
                c=color,
                marker=marker,
                s=90 if marker == "|" else 37,
                label=label if not i else None,
                zorder=2,
            )
    b.set(
        yticks=range(6),
        yticklabels=names,
        ylim=(5.6, -1.6),
        xlim=(2.8, 8.3),
        xlabel="激发能  (eV)",
    )
    b.legend(ncol=3, loc="upper center", handletextpad=0.25, columnspacing=0.8)
    c.axvspan(-1, 1, color="#dfeee6", lw=0)
    c.axvline(0, color="#76948e", lw=0.8)
    names = []
    for orbital, host in joint["hosts"].items():
        for aux, r in host["results"].items():
            i = len(names)
            names.append(
                orbital[5:].upper()
                + "  "
                + {
                    "weigend": "旧辅助基",
                    "four-index": "四指标",
                    "def2-universal-jkfit": "JKfit",
                }[aux]
            )
            p = r["predictions"]["100"]
            for j, col in enumerate([TEAL, RED]):
                y = i + (2 * j - 1) * 0.12
                for sample, mark in [(transfer.PRIMARY, "o"), (transfer.SECOND, "s")]:
                    c.scatter(
                        100 * p[sample]["relative"][j],
                        y,
                        s=34,
                        marker=mark,
                        edgecolors=col,
                        facecolors=col if mark == "o" else "white",
                        label=["第一带", "第二带"][j]
                        if not i and mark == "o"
                        else None,
                    )
    c.set(
        xlim=(-13, 3),
        ylim=(4.5, -0.6),
        yticks=range(len(names)),
        yticklabels=names,
        xlabel="计算相对实测的偏差  (%)",
    )
    c.legend(loc="upper left")
    vals = clock["runs"]
    for i, key in enumerate(["serial", "batch"]):
        series = [r for r in vals if r["method"] == key]
        for j, col in enumerate([INK, TEAL]):
            y = i + 0.25 * j
            v = [r["wall_s"] if j == 0 else r["relaxation"]["wall_s"] for r in series]
            med = np.median(v)
            d.barh(
                y,
                med,
                height=0.18,
                color=col,
                label=["全程", "其中三态弛豫"][j] if not i else None,
            )
            d.scatter(v, [y] * len(v), color="white", edgecolors=col, s=23)
            d.text(max(v) + 2, y, f"{med:.2f} s", va="center", color=col, fontsize=10)
    d.set(
        ylim=(1.6, -0.6),
        yticks=(0.125, 1.125),
        yticklabels=["逐态", "共享"],
        xlim=(0, 84),
        xlabel="墙钟时间  (s)",
    )
    d.legend(ncol=2, loc="upper right")
    for ax in (a, b, c, d):
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(FAINT)


def plot():
    ct, joint, clock = [
        json.loads((ROOT / f"ce_{k}.json").read_text())
        for k in ("ct", "joint", "timing")
    ]
    with plt.rc_context(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "legend.frameon": False,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.3))
        fig.subplots_adjust(
            left=0.125, right=0.971, bottom=0.12, top=0.83, hspace=0.63, wspace=0.35
        )
        fig.text(
            0.035, 0.926, "Ce:YAG   |   电荷转移与电子附着", fontsize=20, weight="bold"
        )
        for ax, title in zip(
            axes.flat,
            [
                "A    Ce⁴⁺ 六配位 Mg 的最低 96 个 TDHF 模",
                "B    首亮态与主轨道对的弛豫对照",
                "C    Ce³⁺ 双带的基组检验，ns = 100",
                "D    三次重建的中位数与每次实测值",
            ],
            strict=True,
        ):
            ax.set_title(
                title, loc="left", fontsize=13, pad=14, color=INK, weight="bold"
            )
        _plot(*axes.flat, ct, joint, clock)
        fig.text(
            0.036,
            0.034,
            "虚线表示文献吸收起始。B 中两种外层条件都固定主跃迁轨道对。C 中圆点、方块分别为 Xu 和 Assylbayev 的样品，阴影为 ±1%。",
            color=MUTED,
            fontsize=10,
        )
        fig.savefig(ROOT / "ce_ct.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    plot()
