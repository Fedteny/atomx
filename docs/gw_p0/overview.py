"""Render the four independent checks from raw scores in this directory."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.gw_dyson import observations, q_si
from docs.non_xas import optics

HERE = Path(__file__).resolve().parent
INK, TEAL, RED, BLUE, GRID = "#172E45", "#007B72", "#BD4F30", "#536D99", "#DFE7EF"


def read(key):
    return json.loads((HERE / f"{key}.json").read_bytes())


def plot():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": GRID,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.9))
    fig.subplots_adjust(
        left=0.074, right=0.974, top=0.815, bottom=0.103, wspace=0.24, hspace=0.54
    )
    fig.text(0.044, 0.927, "类氦离子线位、氦振子强度与硅介电谱", size=21, weight="bold")
    fig.text(
        0.045,
        0.88,
        "直接对照实验，未做能量平移或强度缩放    /    误差取计算值减实测值    /    各图采用独立的物理模型与参照",
        size=11,
    )
    for ax, title in zip(
        axes.flat,
        [
            "A   Ar XVII   1s² → 1s2p 亮线偏差（eV）",
            "B   Ti、Fe   4 条线的 9 次测量（eV）",
            "C   He   振子强度相对参考中心值的偏差（%）",
            "D   晶体硅   6³ 网格，8 带投影，介电函数虚部",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0, pad=5)
    data = read("lines")
    ax = axes[0, 0]
    ar = next(t for t in data["development"] if t["z"] == 18 and t["n"] == 2)
    y = list(ar["error_eV"].values())
    ax.axhline(0, color=INK, lw=0.9)
    ax.bar(range(4), y, width=0.53, color=[BLUE, TEAL, TEAL, RED])
    for j, v in enumerate(y):
        ax.text(j, v + 0.075, f"{v:+.3f}", ha="center", weight="bold")
    ax.set_xticks(range(4), ["Dirac–Coulomb", "+ Breit", "+ 反冲", "+ 模型 QED"])
    ax.set_ylim(-0.18, 3.45)
    ax.text(
        0.96,
        0.86,
        "实验不确定度 ±0.008 eV",
        transform=ax.transAxes,
        ha="right",
        color=RED,
    )
    ax = axes[0, 1]
    ax.axhline(0, color=INK, lw=0.9)
    for j, r in enumerate(data["new"]):
        y = r["error_eV"]["qed"]
        ax.errorbar(
            j,
            y,
            yerr=r["u"],
            color=TEAL if r["inside"] else RED,
            fmt="o",
            capsize=3,
            ms=5,
            lw=1.3,
        )
    ax.set_xticks(range(9), [str(r["number"]) for r in data["new"]])
    ax.set_xlabel("Chantler 等，表 2 的测量编号")
    for x, t in [(1, "Ti w"), (3, "Ti y"), (5.5, "Fe w"), (8, "Fe y")]:
        ax.text(x, 0.6, t, ha="center", color=BLUE, weight="bold")
    for x in (2.5, 3.5, 7.5):
        ax.axvline(x, color=GRID)
    ax.set_ylim(-1.56, 0.84)
    ax = axes[1, 0]
    k = read("kernel")["larger"]["cases"][1]
    z = next(t for t in read("ar")["cases"] if t["mesh"] == [2, 5, 14])["stages"]["qed"]
    for i, n in enumerate([2, 3]):
        ref = observations.HE_F[n]
        h = 100 * ref.uncertainty / ref.value
        ax.fill_between([i - 0.41, i + 0.41], [-h, -h], [h, h], color="#DEE8ED")
        for j, (key, color, label) in enumerate(
            [
                (k["fixed"], BLUE, "固定 W"),
                (k["full"], RED, "含屏蔽变分"),
                (z, TEAL, "双电子投影 + 修正"),
            ]
        ):
            dy = 100 * (key["strength"][2 * i + 1] / ref.value - 1)
            ax.bar(
                i + (j - 1) * 0.22,
                dy,
                color=color,
                width=0.18,
                label=label if not i else None,
            )
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 1], ["2p  ·  Hanle", "3p  ·  IXS（依赖定标）"])
    ax.set_ylim(-19, 7.7)
    ax.legend(loc="upper center", ncol=3, columnspacing=0.9)
    ax.set_xlabel("灰带为参考区间")
    ax = axes[1, 1]
    with np.load(optics.ARCHIVE) as d:
        nk = d["nk"]
    x = optics.coordinates(nk) * q_si.EV
    exp = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    si = read("cycle")["cases"]["n6"]["spectra"]
    for name, label, col, ls in [
        ("ks", "KS", BLUE, "--"),
        ("qp", "LQSGW", RED, ":"),
        ("bse", "LQSGW + BSE", TEAL, "-"),
    ]:
        ax.plot(x, si[name]["imag"], label=label, color=col, ls=ls, lw=2)
    ax.scatter(x, exp.imag, color=INK, s=12, label="实验", zorder=3)
    ax.set_xlabel("光子能量（eV）")
    ax.set_xlim(min(x), max(x))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    fig.savefig(HERE / "overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
