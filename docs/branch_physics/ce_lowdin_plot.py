"""Replot measured and calculated quantities without spectral shifts or broadening."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.branch_physics.ce_ct_plot import BLUE, FAINT, INK, MUTED, RED, TEAL
from scripts.experimental_sources import ce_absorbance

HERE = Path(__file__).resolve().parent


def read(label):
    return json.loads((HERE / f"ce_{label}.json").read_bytes())


def panels(axes):
    a, b, c, d, e, f = axes.flat
    for ax, title in zip(
        axes.flat,
        [
            "A   逐样品双带相对误差",
            "B   四种基组的第一带偏差",
            "C   参考薄膜的实测吸收",
            "D   完整中间态传播后的双带位置",
            "E   位移后自洽的电荷转移振电棒谱",
            "F   含基态的两组交替计时",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=13, pad=14, color=INK, weight="bold")
        ax.grid(axis="x", color=FAINT, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(FAINT)
        ax.tick_params(length=0, pad=6)
    panel = read("ionpanel")
    x = np.arange(7)
    a.axvspan(-1, 1, color="#e2f3ee")
    for k, col in enumerate([BLUE, TEAL]):
        y = x + (0.12 if k else -0.12)
        old, now = (
            [s[t][k] * 100 for s in panel["samples"]] for t in ("independent", "joint")
        )
        a.hlines(y, old, now, color=col, lw=1.2)
        a.scatter(old, y, color="white", edgecolor=col, s=25)
        a.scatter(now, y, color=col, s=24, label=f"第{k + 1}带")
    a.set(
        yticks=x,
        yticklabels=[
            "Xu",
            "Assylbayev",
            "EFG",
            "外延膜",
            "粉末 0.006",
            "粉末 0.17",
            "粉末 0.21",
        ],
        ylim=(6.5, -1.6),
        xlabel="相对误差 (%)     空心为独立外氧",
        xlim=(-6, 5),
    )
    a.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    b.axvspan(-1, 1, color="#e2f3ee")
    for j, tag, name, col in [(8, "paterek", "EFG", RED), (9, "film", "外延膜", TEAL)]:
        cases = (
            next(r for r in panel["rows"] if r["index"] == j)["variants"]
            + read(f"cross{j}")["variants"]
        )
        y = np.arange(4) + (-0.12 if j == 8 else 0.12)
        error = [s["bands"][tag]["relative"][0] * 100 for s in cases]
        b.hlines(y, 0, error, color=col, lw=3)
        b.scatter(error, y, color=col, s=26, label=name)
    b.set(
        yticks=np.arange(4),
        yticklabels=["aT / D", "aT / aD", "aQ / D", "aQ / aD"],
        ylim=(3.5, -1.1),
        xlabel="内层 / 外层     第一带相对误差 (%)",
        xlim=(-5.2, 1.2),
    )
    b.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    _, nm, y = ce_absorbance.curve()
    c.scatter(nm, y, color="#c6691e", s=18, label="Gorbenko，图 3")
    c.axvline(400, ymax=0.75, c=MUTED, ls=":", lw=1)
    r = read("weight")
    for v in r["backgrounds"]["chord"]["bands"]:
        lo, hi = v["window_nm"]
        t = np.linspace(lo, hi)
        c.plot(t, np.interp(1 / t, [1 / hi, 1 / lo], v["endpoints"]), c=MUTED, lw=1)
    c.set(xlim=(297, 553), ylim=(0, 1.25), xlabel="波长 (nm)     吸光度 (相对单位)")
    c.text(
        0.035,
        0.97,
        f"第二带 / 第一带     积分 {r['backgrounds']['chord']['ratio']:.3f}\n主算例振子强度比  {r['prediction']['joint']:.3f}",
        transform=c.transAxes,
        va="top",
        color=INK,
    )
    c.legend(loc="center left", frameon=False, fontsize=9)
    for i, k in enumerate(["intermediate", "intermediate_pair"]):
        m = read(k)["bands"]
        for j, t in enumerate(["control", "constrained"]):
            z = np.array(m[t]["bands_cm1"][:2]) / 1000
            d.scatter(
                z, [2 * i + j] * 2, color=[MUTED, RED][j], s=36, marker=["o", "D"][j]
            )
    for i, q in enumerate(m["constrained"]["film"]["observed_cm1"]):
        d.axvline(q / 1000, c=TEAL, lw=1.6, label="实测膜峰位" if i == 0 else None)
    d.set(
        xlim=(19, 49),
        xticks=[20, 25, 30, 35, 40, 45],
        yticks=range(4),
        yticklabels=["电荷耦合", "反对称", "投影耦合", "反对称"],
        ylim=(3.55, -1.1),
        xlabel="120 样条 / SVP    波数 (10³ cm⁻¹)",
    )
    d.legend(loc="upper right", frameon=False, fontsize=9)
    ct = read("anharmonic")
    for z, col, tag in zip(
        ct["results"], [BLUE, RED], ["原几何", "键价约束"], strict=True
    ):
        s = z["sticks"]
        e.vlines(
            s["energy_eV"],
            0,
            np.array(s["linear_dipole_f"]) * 1e3,
            color=col,
            label=tag,
            lw=2.4,
        )
    e.axvline(
        read("displaced")["onset_eV"], color=MUTED, ls="--", lw=1.4, label="约 330 nm"
    )
    e.set(
        xlim=(2.85, 4.43),
        ylim=(0, 0.32),
        xlabel="窄模板    能量 (eV)     振子强度 × 10³",
    )
    e.legend(loc="upper left", frameon=False, fontsize=9)
    clock = read("twin")
    for i, (label, col) in enumerate([("A 原算法", MUTED), ("B 并发计算", TEAL)]):
        data = [clock["runs"][j]["wall_s"] for j in ([0, 3] if not i else [1, 2])]
        bars = f.barh(
            np.arange(2) + (i - 0.5) * 0.30, data, height=0.26, color=col, label=label
        )
        f.bar_label(bars, fmt="%.2f", padding=5, color=INK)
    f.set(
        yticks=range(2),
        yticklabels=["A → B", "B → A"],
        ylim=(1.42, -0.94),
        xlabel="气相与晶体联合总耗时 (s)",
    )
    f.set_xlim(0, max(r["wall_s"] for r in clock["runs"]) * 1.24)
    f.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)


def main():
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
        fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.8))
        fig.subplots_adjust(
            left=0.085, right=0.98, top=0.82, bottom=0.125, wspace=0.36, hspace=0.48
        )
        fig.text(0.025, 0.937, "Ce 光谱实验对照", fontsize=21, weight="bold")
        fig.text(
            0.025,
            0.892,
            "同一主基组下三份样品的两带均进入 1%    |    氧基组加密改变判定    |    完整传播和中性电荷转移各自独立验收",
            fontsize=12,
            color=MUTED,
        )
        panels(axes)
        fig.text(
            0.025,
            0.03,
            "aT、aQ、aD 为 aug-cc-pVTZ、aug-cc-pVQZ、aug-cc-pVDZ，D 为 cc-pVDZ。粉末共用系列参考值。C 取自 V. Gorbenko 等，Materials 16 (2023) 1869，CC BY 4.0，已数字化。",
            fontsize=9,
            color=MUTED,
        )
        fig.savefig(HERE / "ce_lowdin.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
