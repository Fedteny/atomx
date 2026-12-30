"""Check paired measurements and plot the measured accuracy/time comparison."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from scripts import excited_cu_score as foil

HERE = Path(__file__).resolve().parent


def summary(folder):
    rows = [
        json.loads((folder / (s + ".json")).read_text())
        for s in ("A1", "B1", "B2", "A2")
    ]
    if not all(
        r["guard"] and r["affinity"] == [8] and max(r["errors"].values()) <= 1e-9
        for r in rows
    ):
        raise ValueError("do not report a failed timing or correctness check")
    if [r["arm"] for r in rows] != list("ABBA"):
        raise ValueError("wrong run order")
    a, b = rows[::3], rows[1:3]
    for left, right in (a, b):
        if left["hashes"] != right["hashes"]:
            raise ValueError("source/input change between paired runs")
    for key, value in a[0]["hashes"].items():
        if (
            key not in {"real_space.py", "closed_paths.py", "debye.py"}
            and value != b[0]["hashes"][key]
        ):
            raise ValueError(f"unmatched input: {key}")
    records = json.loads((HERE / "verification.json").read_text())
    for key, value in b[0]["hashes"].items():
        if (
            key in records["hashes"]
            and records["hashes"][key] != value
            and key != "six_temperatures.json"
        ):
            raise ValueError(f"source change after verification: {key}")
    for r in b:
        for key, value in r["augmented_scores"].items():
            np.testing.assert_allclose(
                value, records["temperatures"]["293"]["bent"][key], rtol=0, atol=1e-9
            )
    ratios = [x["seconds"] / y["seconds"] for x, y in zip(a, b, strict=True)]
    extended = [x["seconds"] / y["augmented_s"] for x, y in zip(a, b, strict=True)]
    return dict(
        original_s=median(x["seconds"] for x in a),
        same_physics_s=median(y["seconds"] for y in b),
        increment_s=median(y["bending_s"] for y in b),
        extended_s=median(y["augmented_s"] for y in b),
        original_peak_rss_MiB=median(x["peak_KiB"] for x in a) / 1024,
        extended_peak_rss_MiB=median(y["peak_KiB"] for y in b) / 1024,
        paired=ratios,
        paired_median=median(ratios),
        paired_extended=extended,
        paired_extended_median=median(extended),
        met_speed_gate=bool(median(ratios) >= 1.5),
        extended_faster_both=bool(min(extended) > 1),
        ten_paths_s=b[1]["ten_temperature_paths_s"],
        verification_sha256=foil.sha256(HERE / "verification.json"),
    )


def draw(data, output):
    report = json.loads((HERE / "verification.json").read_text())
    temp = report["temperatures"]
    x = np.array(list(map(int, temp)))
    navy, teal, grey, red = "#142c43", "#007b76", "#60768a", "#be511c"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.edgecolor": "#a4b4be",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": grey,
            "ytick.color": grey,
            "font.size": 9,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.6))
    fig.subplots_adjust(left=0.113, right=0.98, bottom=0.235, top=0.75, wspace=0.37)
    fig.text(
        0.023,
        0.90,
        "Cu K edge    /    Cost and agreement with the foil",
        fontsize=15,
        weight="bold",
    )
    for a, title in zip(
        axes,
        ["293 K  ·  phases to score", "Full window  ·  3–9 Å⁻¹", "High k  ·  7–9 Å⁻¹"],
        strict=True,
    ):
        a.set_title(title, loc="left", fontsize=11, weight="bold", color=navy, pad=10)
        a.grid(axis="y" if a != axes[0] else "x", lw=0.6, color="#dce4e9")
        a.set_axisbelow(True)
    a = axes[0]
    times = [data[k] for k in ("original_s", "same_physics_s", "extended_s")]
    bars = a.barh([2, 1, 0], times, color=[navy, grey, teal], height=0.52)
    a.bar_label(bars, labels=[f"{t:.1f} s" for t in times], padding=4, color=navy)
    a.set(
        yticks=[2, 1, 0],
        yticklabels=["Original", "Optimized", "Optimized\n+ bending"],
        xlim=(0, max(times) * 1.25),
        xlabel="Single-thread wall time (s)",
    )
    for a, key in zip(axes[1:], ["R", "high_R"], strict=True):
        for model, label, color, style in [
            ("atomx", "Original / optimized", grey, "o-"),
            ("bent", "With bending", teal, "o-"),
            ("feff", "FEFF10", red, "^--"),
        ]:
            a.plot(
                x,
                [v[model][key] for v in temp.values()],
                style,
                color=color,
                ms=3.6,
                lw=1.75,
                label=label,
            )
        a.set(
            xlabel="Temperature (K)",
            ylabel="R   (lower is better)",
            xticks=[11, 100, 200, 293],
        )
    axes[1].legend(
        loc="upper center",
        bbox_to_anchor=(1.18, -0.25),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    fig.savefig(output, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    data = summary(args.folder)
    (args.folder / "summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    draw(data, args.folder / "performance.png")
    print(data)
