"""Render the independent line, band, onset and matched timing panels."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics.ce_ct_plot import BLUE, FAINT, INK, MUTED, RED, TEAL

ROOT = Path(__file__).resolve().parent


def read(key):
    return json.loads((ROOT / f"ce_{key}.json").read_bytes())


def plot():
    radial = read("radial_check")
    d = read("multid")
    charge = read("variational")
    mobile = read("mobile")
    timing = read("throughput")
    with plt.rc_context(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    ):
        fig, axs = plt.subplots(2, 2, figsize=(13, 8))
        fig.subplots_adjust(
            left=0.106, right=0.965, top=0.822, bottom=0.109, hspace=0.58, wspace=0.32
        )
        fig.text(
            0.032, 0.937, "Ce 气相线位、晶体双带与计算成本", weight="bold", fontsize=20
        )
        fig.text(
            0.033,
            0.889,
            "同一实验归属，未平移或拟合峰位    /    绝对线位、带位及吸收起始分别比较",
            color=MUTED,
            fontsize=11,
        )
        a, b, c, e = axs.ravel()
        for ax, title in zip(
            axs.ravel(),
            (
                "A    气相 Ce IV 对 NIST ASD 的偏差",
                "B    Ce³⁺ 单晶两条吸收带的相对偏差",
                "C    Ce⁴⁺ 六配位 Mg 的垂直电荷转移",
                "D    TZVP 六态附着全程，含基态与 GW",
            ),
            strict=True,
        ):
            ax.set_title(
                title, loc="left", fontsize=12, pad=11, weight="bold", color=INK
            )
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=FAINT, lw=0.8)
        labels = ["201.059 nm", "191.475 nm", "200.107 nm"]
        for row, col, marker, y, label in [
            (d, BLUE, "o", 0.12, "120 样条"),
            (radial, TEAL, "D", -0.12, "126 样条"),
        ]:
            vals = [x["error_cm1"] for x in row["ion"]["lines"].values()]
            a.scatter(
                vals,
                np.arange(3)[::-1] + y,
                color=col,
                marker=marker,
                s=36,
                label=label,
            )
            for i, v in enumerate(vals):
                a.text(
                    v + 5, 2 - i + y, f"{v:+.1f}", color=col, fontsize=9, va="center"
                )
        a.axvline(0, color=INK, lw=0.9)
        a.set(
            yticks=[2, 1, 0],
            yticklabels=labels,
            xlim=(-206, 7),
            ylim=(-0.85, 2.47),
            xlabel="计算 − 实验  (cm⁻¹)",
        )
        a.legend(loc="lower left", ncol=2, frameon=False, fontsize=9)
        items = ["yag-xu-2007", "yag-assylbayev-2025", "paterek"]
        for k, col, marker, shift, name in [
            (0, TEAL, "o", 0.12, "第一带"),
            (1, BLUE, "s", -0.12, "第二带"),
        ]:
            old = d["results"]["def2-qzvp"]["bands"]["dressed"]
            for i, item in enumerate(items):
                u, v = [100 * x[item]["relative"][k] for x in (old, radial["bands"])]
                y = 2 - i + shift
                b.plot([u, v], [y, y], color=col, lw=1.2)
                b.scatter(
                    u, y, facecolors="white", edgecolors=col, marker=marker, zorder=3
                )
                b.scatter(
                    v,
                    y,
                    color=col,
                    marker=marker,
                    zorder=3,
                    label=name if not i else None,
                )
        b.axvspan(-1, 1, color=TEAL, alpha=0.09)
        b.set(
            yticks=[2, 1, 0],
            yticklabels=["Xu", "Assylbayev", "Páterek"],
            xlim=(-8.7, 1.3),
            ylim=(-0.85, 2.47),
            xlabel="空心为原 QZVP，实心为三组 f 与三组 d  (%)",
        )
        b.legend(loc="lower left", ncol=2, frameon=False, fontsize=9)
        for i, (k, color, label) in enumerate(
            [(0, TEAL, "原结构"), (2, RED, "键价约束")]
        ):
            r = charge["results"][k]
            values = [
                r["response"]["first_bright_ct"]["energy_eV"],
                r["frozen3"]["relaxed_eV"],
                r["joint3"]["relaxed_eV"],
                mobile["results"][i]["result"]["energy_eV"],
            ]
            c.plot(
                values,
                np.arange(4)[::-1] + 0.12 - i * 0.24,
                "o-",
                ms=5,
                lw=1,
                color=color,
                label=label,
            )
            c.text(
                values[-1] + 0.14,
                0.12 - i * 0.24,
                f"{values[-1]:.3f}",
                color=color,
                va="center",
                fontsize=9,
            )
        edge = charge["onset_eV"]
        c.axvline(edge, color=MUTED, ls="--", lw=1.2)
        c.text(edge + 0.06, 2.85, "实测起始", fontsize=9, color=MUTED)
        c.set(
            yticks=[3, 2, 1, 0],
            yticklabels=["TDHF", "冻结三对", "释放空穴", "再释放粒子"],
            xlim=(3.4, 8.55),
            ylim=(-1, 3.46),
            xlabel="垂直能量与约 330 nm 的吸收起始  (eV)",
        )
        c.legend(ncol=2, loc="lower right", frameon=False, fontsize=9)
        rows = timing["runs"]
        for i, r in enumerate(rows):
            t, j = r["wall_s"], r["through_projection_s"]
            e.barh(
                3 - i,
                j,
                color=BLUE,
                height=0.54,
                label="至基态、投影与 GW 完成" if not i else None,
            )
            e.barh(
                3 - i,
                t - j,
                left=j,
                color=TEAL,
                height=0.54,
                label="其余步骤" if not i else None,
            )
            e.text(t + 5, 3 - i, f"{t:.1f}", va="center", fontsize=9, weight="bold")
        e.set(
            yticks=[3, 2, 1, 0],
            yticklabels=["逐态 1", "分块 1", "分块 2", "逐态 2"],
            xlim=(0, max(x["wall_s"] for x in rows) * 1.19),
            ylim=(-1.15, 3.55),
            xlabel="各次墙钟时间  (s)",
        )
        e.legend(ncol=2, loc="lower left", frameon=False, fontsize=9)
        fig.text(
            0.033,
            0.024,
            "A、B 为匹配气相参考的静态光学计算。C 采用 SVP。D 采用 120 样条与约束附着模型，不能用于推算 B 或 C 的加速比。",
            fontsize=9,
            color=MUTED,
        )
        fig.savefig(ROOT / "ce_variational.png", dpi=143)
        plt.close(fig)


if __name__ == "__main__":
    plot()
