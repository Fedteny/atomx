"""Compare the final symmetry-preserving calculations with all measured points."""

import json

import matplotlib.pyplot as plt
import numpy as np

from docs.nist_dynamics import even, plot

TRACES = {
    "TDA": ("Atomic TDA", "#8f6900", "-."),
    "local": ("Fragment", "#827795", "--"),
    "bath": ("Odd mesh, 50 Ha", "#b34327", ":"),
    "even50": ("Even mesh, 50 Ha", "#006e69", "-"),
    "even65": ("Even mesh, 65 Ha", "#4488cf", (0, (4, 2))),
}


def draw():
    d = json.loads((even.HERE / "even.json").read_bytes())
    rows = even.merged(d["films"])
    ref = json.loads((even.HERE / "la.json").read_bytes())["films"]
    raw = plot.experiment.rixs.films(plot.experiment.rixs.records())
    ink = plot.INK
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(
        left=0.075, right=0.97, top=0.791, bottom=0.16, wspace=0.15, hspace=0.46
    )
    for ax, (tag, v) in zip(axes.ravel(), rows.items(), strict=True):
        meta, x, y = raw[tag]
        if (
            not all(meta[k] == ref[tag][k] for k in ("id", "sha256", "data_sha256"))
            or meta["license"] != "CC-BY-4.0"
        ):
            raise ValueError("changed scan")
        area = plot.experiment.rixs.trapezoid
        ax.plot(
            x, y / area(y, x), ".", color=ink, ms=3.8, label="Measured film", zorder=6
        )
        for key, (name, col, style) in TRACES.items():
            item = v[key]["spectrum"] if key in v else ref[tag]["models"][key]
            if key == "TDA":
                model = json.loads(
                    (even.HERE.parent / "nist_next" / "la.json").read_bytes()
                )["ns100_100Ha"]["TDA"]["decay"]
                profile = plot.experiment.rixs.profile(
                    x,
                    model["d1_eV"],
                    model["splitting_eV"],
                    model["ratio"],
                    plot.experiment.rixs.FWHM,
                )
                profile /= area(profile, x)
            else:
                profile = np.array(item["normalized_profile"])
            np.testing.assert_allclose(area(profile, x), 1.0, rtol=0, atol=1e-9)
            for k, value in plot.experiment.compare(x, y, profile).items():
                np.testing.assert_allclose(
                    item["absolute"][k], value, rtol=0, atol=1e-9
                )
            ax.plot(
                x,
                profile,
                ls=style,
                color=col,
                label=name,
                lw=2.25 if key == "even50" else 1.6,
            )
        primary = v["even50"]["spectrum"]
        ax.set_title(tag.upper(), loc="left", weight="bold", color=ink, pad=9)
        ax.set_title(
            f"50 Ha   ·   r {primary['absolute']['r']:.3f}    /    {100 * primary['window_fraction']:.1f}% in window",
            loc="right",
            fontsize=10,
            color="#006e69",
            pad=9,
        )
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Energy loss (eV)")
        ax.set_ylabel("Intensity (1/eV)")
        ax.grid(axis="y", color="#e1e9ee")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=ink)
    top = max(ax.get_ylim()[1] for ax in axes.ravel())
    for ax in axes.ravel():
        ax.set_ylim(0, top)
    fig.text(
        0.04,
        0.936,
        "La N₄,₅ RIXS   /   Restoring the body-centred translation",
        color=ink,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.04,
        0.895,
        "101.8 eV incident energy    /    214 observations per film    /    No energy shift    /    Unit area in the measured window",
        color=plot.GRAY,
        fontsize=11,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=6,
        loc="upper left",
        bbox_to_anchor=(0.032, 0.883),
        frameon=False,
    )
    fig.text(
        0.04,
        0.063,
        "Each ordered La₂CuO₄ cell uses the measured film lattice constants. The even meshes restore symmetry. Transfer energies remain grid sensitive.",
        color=ink,
        fontsize=10.5,
    )
    fig.text(
        0.04,
        0.031,
        "Original counts from K. Siewierska et al., Zenodo 17701942 (CC BY 4.0), Fig. 1B. Percentages refer to the calculated emission before window normalisation.",
        color=plot.GRAY,
        fontsize=9.5,
    )
    fig.savefig(even.HERE / "film_check.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw()
