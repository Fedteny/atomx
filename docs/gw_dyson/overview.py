"""Joint checks, using archived roots, loss curves and published observations."""

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from docs.gw_dyson import observations, q, score

HERE = score.HERE
ink, teal, slate, red, gray = "#182F44", "#007C74", "#647996", "#AC4923", "#E3EAF0"


def figure():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": gray,
        }
    )
    data = json.loads((HERE / "score.json").read_bytes())
    si = json.loads((HERE / "q_si.json").read_bytes())
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.3))
    fig.subplots_adjust(
        left=0.065, right=0.974, bottom=0.103, top=0.82, wspace=0.25, hspace=0.55
    )
    fig.text(0.04, 0.933, "原子亮线与晶体损失谱", fontsize=21, weight="bold")
    fig.text(
        0.04,
        0.888,
        "类氦等电子序列  /  10 个体系、20 条实测线位     ·     硅  /  14³ 网格、44 条能带、有限动量",
        fontsize=11,
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=gray, lw=0.8)
        ax.tick_params(length=0, pad=5)
    for ax, n in zip(axes[0], (2, 3), strict=True):
        rows = [r for r in data["table"] if r["n"] == n]
        ax.set_title(
            f"1s² → 1s{n}p    计算 − 实验  (eV)", loc="left", weight="bold", pad=12
        )
        ax.axhline(0, color=ink, linewidth=1)
        for j, r in enumerate(rows):
            a, b = [r["error_eV"][name] for name in ("bse", "pair")]
            ax.plot([j, j], [a, b], color="#A3B5C6", lw=1.7)
            ax.scatter(j, a, color=slate, marker="s", s=26, zorder=3)
            ax.scatter(j, b, color=teal if abs(b) < abs(a) else red, s=35, zorder=4)
        ax.set_xticks(
            range(10), ["He", "Li", "Be", "B", "C", "Na", "Mg", "Al", "S", "Ar"]
        )
        ax.set_ylim((-0.35, 3.7) if n == 2 else (-1.4, 2.86))
    fig.legend(
        [
            Line2D([], [], marker=m, ls="", color=c)
            for m, c in [("s", slate), ("o", teal), ("o", red)]
        ],
        ["静态 GW–BSE", "双电子投影改善", "双电子投影退化"],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.956),
        frameon=False,
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    ax = axes[1, 0]
    ax.set_title("氦振子强度  /  实验中心值", loc="left", weight="bold", pad=12)
    ax.axhline(1, color=ink, lw=0.8)
    for j in range(2):
        target = observations.HE_F[j + 2]
        u = target.uncertainty / target.value
        ax.fill_between([j - 0.39, j + 0.39], 1 - u, 1 + u, color="#E4F1ED")
        for i, (m, c, marker) in enumerate(
            zip(
                ("bse", "coherent", "pair"),
                (slate, red, teal),
                ("s", "^", "o"),
                strict=True,
            )
        ):
            ax.scatter(
                j + (i - 1) * 0.19,
                data["helium"][m]["f"][j] / target.value,
                s=47,
                color=c,
                marker=marker,
                label=("静态", "共用模式", "双电子")[i] if j == 0 else None,
            )
    ax.set_ylim(0.82, 1.07)
    ax.set_xticks([0, 1], ["2p · Hanle 寿命", "3p · IXS（理论定标）"])
    ax.legend(
        loc="lower right",
        ncol=3,
        frameon=False,
        columnspacing=0.55,
        handletextpad=0.15,
        fontsize=9,
    )
    ax = axes[1, 1]
    ax.set_title("硅    纵向损失函数", loc="left", weight="bold", pad=12)
    for run, c in zip(si["runs"][-2:], (red, teal), strict=True):
        direction = run["direction"]
        length = run["q_bohr_inverse"]
        ax.plot(
            si["omega_eV"],
            run["loss"],
            color=c,
            lw=2,
            label=f"[{direction[:3]}]   q = {length:.3f} / bohr",
        )
        ax.axvline(q.eels_fit(direction, length), color=c, ls="--", lw=1.2)
    ax.set_xlim(13, 24)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("能量损失  (eV)")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(
        0.04,
        0.018,
        "上排按实验中心值比较。左下色带为文献误差范围。右下虚线为实验色散拟合给出的峰位，实线为计算谱，步长 0.125 eV。",
        color=slate,
        fontsize=9,
    )
    fig.savefig(HERE / "overview.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    figure()
