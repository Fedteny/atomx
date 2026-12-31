"""Regenerate the overview from the published, unshifted curves."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from atomx.constants import HARTREE_EV
from docs.gw_feedback import feedback

HERE = Path(__file__).resolve().parent
INK, BLUE, TEAL, RUST = "#112d44", "#496daa", "#00786c", "#b34b2a"


def read(key):
    return json.loads((HERE / f"{key}.json").read_bytes())


def plot():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#c2d0dd",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3))
    fig.subplots_adjust(
        left=0.078, right=0.964, bottom=0.106, top=0.824, wspace=0.21, hspace=0.56
    )
    fig.text(0.043, 0.92, "类氦离子线位与硅光学响应", size=21, weight="bold")
    fig.text(
        0.044,
        0.875,
        "原子按同一根计算能差，硅按 46 个实测点计分。全程保留绝对能标和强度。",
        color="#496076",
        size=11,
    )
    for ax, title in zip(
        axes.flat,
        [
            "A    Ar XVII · 2p 亮线的角向收敛",
            "B    3p 亮线 · 五组独立波长测量",
            "C    硅 4³ · 有限外频的屏蔽变分",
            "D    硅 6³ · 零频极限与独立粒子对照",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", size=12, pad=11)
        ax.grid(color="#e1e9ee", axis="y")
    r = read("radial")
    panels = r["results"]["panels"]
    w = next(
        row for row in panels["development"] if row["z"] == 18 and row["line"] == "2p"
    )
    ax = axes[0, 0]
    ax.axhspan(-8, 8, color="#e0f1ed")
    ax.axhline(0, c=TEAL, lw=0.8)
    ax.text(4.04, 2.2, "实验区间  ±8 meV", color=TEAL)
    ax.axhline(-10.6, c=BLUE, ls="--", lw=1.25)
    ax.text(6.88, -15.4, "Artemyev   −10.60", color=BLUE)
    cases = [
        c
        for k in ("angular", "higher", "base")
        for c in r["raw"][k]["cases"]
        if c["mesh"][0] == 18
    ]

    def xy(c):
        return c["mesh"][2], (
            c["stages"]["qed"]["omega"][1] * HARTREE_EV - w["target_eV"]
        ) * 1000

    ax.plot(
        *zip(*sorted(map(xy, cases)), strict=True),
        color=TEAL,
        lw=2,
        marker="o",
        ms=5,
        label="新空间，秩 14",
    )
    ax.plot(5, w["error_eV"]["previous"] * 1000, marker="x", c=RUST, ms=8, mew=2)
    ax.text(5.25, -43.6, "原空间  −42.03", color=RUST)
    joint = read("joint")["cases"][0]
    ax.scatter(*xy(joint), marker="D", color=RUST, s=36, zorder=4)
    ax.text(9.93, -28.4, "秩 18", ha="right", color=RUST)
    ax.legend(loc="lower right")
    ax.set(xlabel="角动量上限 ℓ", ylabel="计算 − 实验 (meV)", ylim=(-48, 9))
    ax = axes[0, 1]
    pts = panels["beta"]
    assert [p["z"] for p in pts] == [18, 19, 21, 23, 26]
    x = np.arange(len(pts))
    ax.axhline(0, lw=1, c=INK)
    ax.errorbar(
        x,
        [v["error_eV"]["anchored"] * 1000 for v in pts],
        yerr=[v["unc_eV"] * 1000 for v in pts],
        fmt="o",
        capsize=5,
        color=TEAL,
        ecolor=BLUE,
        lw=1.5,
    )
    ax.set_xticks(x, ["Ar", "K", "Sc", "V", "Fe"])
    ax.set(
        ylabel="计算 − 实验 (meV)",
        xlabel="测量误差按原文波长传递，统一使用 5/14 空间",
        xlim=(-0.5, 4.5),
    )
    ax.text(
        0.04, 0.10, "5 条均偏低，4 条在测量区间内", transform=ax.transAxes, color=TEAL
    )
    _, freq, exp = feedback.samples()
    energy = freq * feedback.cycle.q_si.EV
    for ax in axes[1]:
        ax.set(
            xlabel="光子能量 (eV)",
            ylabel="介电函数虚部",
            xlim=(energy.min(), energy.max()),
            ylim=(0, None),
        )
        ax.plot(
            energy, exp.imag, color=INK, lw=2, marker=".", ms=5, label="实验", zorder=4
        )
    for ax, rows, mode in [
        (axes[1, 0], read("feedback")["cases"]["n4"]["spectra"], "dynamic"),
        (axes[1, 1], read("adiabatic")["cases"]["6"]["spectra"], "static"),
    ]:
        ax.plot(energy, rows["fixed"]["imag"], lw=1.8, c=BLUE, ls="--", label="固定 W")
        ax.plot(
            energy,
            rows[mode]["imag"],
            lw=2,
            c=RUST,
            label="动态变分" if mode == "dynamic" else "零频变分",
        )
        if mode == "static":
            ks = read("connection_mesh")["cases"]["14"]["rows"][-1]
            ax.plot(energy, ks["imag"], lw=1.6, c=TEAL, ls="-.", label="KS 积分 42³")
        ax.autoscale(axis="y")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left")
    fig.text(
        0.044,
        0.023,
        "实验来源    Machado 等表 VI  ·  Beiersdorfer 等表 II  ·  Aspnes–Studna     /     KS 细网仅检验独立粒子积分。",
        size=9,
        color="#496076",
    )
    fig.savefig(HERE / "overview.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
