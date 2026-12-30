"""Rebuild comparison.png from the archived spectra and fixed-window scores."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts import cu_k_validation as val

HERE = Path(__file__).resolve().parent
T, K = val.series.T, val.foil.GRID
INK, MUTED, TEAL = "#152f43", "#4f677b", "#00796b"
# Label, color, line style and symbol. The final series is an auxiliary control.
STYLE = {
    "baseline": ("atomx 基线", "#527dba", (0, (4, 2)), "s"),
    "feff": ("FEFF10 原输出", "#cc6322", (0, (6, 2, 1, 2)), "^"),
    "candidate": ("atomx + 内禀卫星", TEAL, "-", "o"),
    "control": ("FEFF10 + 同核（仅右栏）", "#9052a1", ":", "D"),
}
CASES = ("293", "aps92_derivative", "cooling")


def load():
    report = json.loads((HERE / "report.json").read_text())
    control = json.loads((HERE / "feff_control.json").read_text())
    path = HERE / "prediction.csv"
    if (
        not val.foil.sha256(path)
        == report["prediction"]
        == control["sources"][path.name]
    ):
        raise ValueError("mismatched satellite predictions")
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2))
    data = data.reshape(len(T), len(K), 3)
    base = val.read("atomx", 8)
    np.testing.assert_array_equal(data[:, :, :2], base[:, :, :2])
    curves = dict(
        baseline=base[:, :, 6],
        feff=val.read("feff", 5)[:, :, 4],
        candidate=data[:, :, 2],
    )
    targets = val.targets()
    rows = report["scores"]
    # In the control report 'candidate' refers to FEFF10 with the same kernel.
    if control["labels"]["candidate"] != "FEFF10 + atomx kernel":
        raise ValueError("unexpected auxiliary model")
    for case in [*map(str, T), "cooling", "aps92_derivative"]:
        row, check = rows[case], control["scores"][case]
        for key, curve in curves.items():
            for metric, value in val.score(select(curve, case), targets[case]).items():
                source = "atomx" if key == "candidate" else key
                np.testing.assert_allclose(
                    [row[key][metric], check[source][metric]], value, atol=1e-9, rtol=0
                )
        row["control"] = check["candidate"]
    return targets, curves, rows


def select(curve, case):
    if case == "cooling":
        return curve[0] - curve[-1]
    return curve[-1 if case == "aps92_derivative" else list(T).index(int(case))]


def panel(ax, title, note):
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=11)
    ax.set_title(note, loc="right", color=MUTED, fontsize=10, pad=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5eb", lw=0.7)
    ax.tick_params(length=0, pad=6)


def spectra(axes, targets, curves, rows):
    edge = val.transfer.EDGES["derivative"]
    names = (
        "A    铜箔  ·  293 K",
        f"B    APS #92  ·  室温，导数峰 {edge:.1f} eV",
        "C    冷却差谱  ·  11 K 减 293 K",
    )
    for ax, title, case in zip(axes, names, CASES, strict=True):
        score = rows[case]["candidate"]
        panel(ax, title, f"atomx + 卫星    全窗 R = {score['R']:.3f}")
        ax.axvspan(7, 9, color="#eaf4f3", zorder=-5)
        ax.axhline(0, color="#a5b7c2", lw=0.9, zorder=0)
        ax.plot(K, targets[case], color=INK, lw=1.4, marker="o", ms=3, zorder=5)
        for key, curve in curves.items():
            _, color, ls, _ = STYLE[key]
            ax.plot(
                K,
                K**2 * select(curve, case),
                color=color,
                ls=ls,
                lw=2.2 if key == "candidate" else 1.6,
            )
        ax.set(xlim=(3, 9), ylim=(-5.6, 4.6), yticks=[-4, -2, 0, 2, 4])
        ax.set_ylabel(("k²Δχ" if case == "cooling" else "k²χ") + "  (Å⁻²)")
    axes[-1].set_xlabel("k  (Å⁻¹)")


def metrics(axes, rows):
    for ax, title, metric, limits in (
        (axes[0], "D    全窗 R   ·   3–9 Å⁻¹", "R", (0.045, 0.202)),
        (axes[1], "E    高 k 窗 R   ·   7–9 Å⁻¹", "high_R", (0.0, 0.28)),
    ):
        series = {
            key: np.array([rows[str(t)][key][metric] for t in T]) for key in STYLE
        }
        wins = np.count_nonzero(series["candidate"] < series["control"])
        panel(ax, title, f"同核下 atomx 更低    {wins} / {len(T)}")
        for key, y in series.items():
            _, color, ls, marker = STYLE[key]
            ax.plot(
                T,
                y,
                marker=marker,
                ms=5,
                mec="white",
                mew=0.6,
                color=color,
                ls=ls,
                lw=1.9,
            )
        ax.set(xlim=(0, 305), ylim=limits, xticks=[11, 50, 100, 150, 200, 250, 293])
        ax.set_ylabel("相对平方残差")
    axes[1].set_xlabel("温度  (K)")
    ax = axes[2]
    panel(ax, "F    高 k 窗振幅比   ·   7–9 Å⁻¹", "实验 = 1")
    ax.axhline(1, color=INK, lw=1.1)
    for offset, (key, (_, color, _, marker)) in zip(
        np.linspace(-0.24, 0.24, 4), STYLE.items(), strict=True
    ):
        x = np.arange(3) + offset
        amp = [rows[c][key]["high_amplitude"] for c in CASES]
        ax.scatter(
            x,
            amp,
            color=color,
            marker=marker,
            s=52,
            edgecolor="white",
            lw=0.7,
            zorder=3,
        )
        if key == "candidate":
            for i, value in enumerate(amp):
                ax.annotate(
                    f"{value:.3f}",
                    (x[i], value),
                    xytext=(-5, -18),
                    textcoords="offset points",
                    ha="center",
                    color=TEAL,
                    weight="bold",
                )
    ax.set(xlim=(-0.52, 2.52), ylim=(0.54, 1.5), yticks=[0.6, 0.8, 1, 1.2, 1.4])
    ax.set_xticks(range(3), ["293 K", "APS #92", "冷却差谱"])
    ax.set_ylabel("计算范数 / 实验范数")


def draw():
    targets, curves, rows = load()
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bacad5",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10.5,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(14.2, 11.2), width_ratios=[1.55, 1])
    fig.subplots_adjust(
        left=0.083, right=0.966, bottom=0.125, top=0.812, hspace=0.51, wspace=0.235
    )
    fig.text(
        0.05,
        0.94,
        "Cu K 边 EXAFS    /    芯孔内禀卫星卷积的实验检验",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.05,
        0.899,
        "两种理论使用同一卫星核后，atomx 的高 k 残差在十个温度下均更低，冷却差谱振幅仍偏低。",
        fontsize=12,
        color=MUTED,
    )
    handles = [Line2D([], [], color=INK, lw=1.4, marker="o", ms=4, label="实验")]
    handles += [
        Line2D([], [], color=c, label=label, ls=ls, lw=2, marker=m, ms=5)
        for label, c, ls, m in STYLE.values()
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.861),
        ncol=5,
        frameon=False,
        columnspacing=2.2,
        handlelength=3.2,
    )
    spectra(axes[:, 0], targets, curves, rows)
    metrics(axes[:, 1], rows)
    fig.text(
        0.05,
        0.042,
        "浅色区为 7–9 Å⁻¹。APS #92 使用 293 K 预测。所有比较均固定能零和振幅。",
        color=MUTED,
    )
    fig.text(
        0.05,
        0.017,
        "实验来源    Zenodo 15127434    /    XASLIB #92，Matt Newville，APS 13-ID-C",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(HERE / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
