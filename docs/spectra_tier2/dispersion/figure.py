"""Plot four fixed Cu comparisons without aligning or rescaling amplitudes."""

from pathlib import Path

import matplotlib.pyplot as plt

from docs.spectra_tier2.dispersion import compare

HERE = Path(__file__).resolve().parent


def draw():
    data = compare.evaluate()
    table = data["scores"]
    grid = compare.K
    temps = compare.series.T
    models = compare.curves()[0]
    experiment = compare.series.targets(compare.cu.foil.ARCHIVE)
    navy, muted, new, old, feff = "#142f43", "#536e82", "#007c74", "#8394b3", "#c56825"
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.edgecolor": "#becbd3",
            "xtick.color": muted,
            "ytick.color": muted,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.5))
    fig.subplots_adjust(
        left=0.084, right=0.972, top=0.792, bottom=0.13, hspace=0.54, wspace=0.235
    )
    fig.text(
        0.046,
        0.936,
        "Cu K 边     /     固定能零与振幅的铜箔实验对照",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.046,
        0.89,
        "同一光学损失谱与屏蔽芯孔   ·   177 个位点   ·   32 极点   ·   两种色散均含 60 条共线路径弯折",
        fontsize=10.5,
        color=muted,
    )
    styles = [
        ("previous", "原色散  3/5", old, "--"),
        ("feff", "FEFF10", feff, "-."),
        ("atomx", "新色散  1/3", new, "-"),
    ]
    for ax in axes.ravel():
        ax.grid(axis="y", color="#dfe6eb", lw=0.7)
        ax.set_axisbelow(True)
    for i, (title, start) in enumerate(
        [("293 K   ·   室温谱", 3), ("11 K 减 293 K   ·   温差谱", 7)]
    ):
        ax = axes[0, i]
        take = grid >= start

        def extract(arr, diff=i == 1, mask=take):
            return (arr[0] - arr[-1] if diff else arr[-1])[mask]

        ax.axhline(0, color="#b6c4cd", lw=0.8)
        ax.plot(
            grid[take],
            extract(experiment),
            "o-",
            color=navy,
            lw=1.4,
            ms=3.1,
            label="实验",
            zorder=4,
        )
        for model, name, color, style in styles:
            ax.plot(
                grid[take],
                extract(models[model] * grid**2),
                style,
                color=color,
                lw=1.8,
                label=name,
            )
        ax.set_xlim(start, 9)
        ax.set_ylabel(("Δ(k²χ)" if i else "k²χ") + "   (Å⁻²)")
        ax.set_xlabel("k   (Å⁻¹)")
        ax.set_title(title, loc="left", weight="bold", pad=9)
        ax = axes[1, i]
        key = "high_R" if i else "R"
        for model, _name, color, style in styles:
            ys = [table[str(t)][model][key] for t in temps]
            ax.plot(
                temps,
                ys,
                style,
                color=color,
                ms=4,
                marker="o",
                lw=2 if model == "atomx" else 1.6,
            )
            ax.text(
                305,
                ys[-1],
                f"{ys[-1]:.4f}",
                color=color,
                va="center",
                size=9,
                weight="bold",
            )
        ax.set(
            xlim=(1, 351),
            xticks=[11, 50, 100, 150, 200, 250, 293],
            xlabel="温度 (K)",
            ylabel="R   越低越好",
        )
        ax.set_title(
            f"{start}–9 Å⁻¹   ·   十温度相对平方残差", loc="left", weight="bold", pad=9
        )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=4,
        frameon=False,
    )
    fig.savefig(HERE / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
