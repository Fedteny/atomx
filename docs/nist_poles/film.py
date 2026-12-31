"""Rebuild all four measured windows and the explicit substitution envelopes."""

import argparse
import json
from pathlib import Path

import numpy as np

from docs.nist_poles import la

INK = "#153147"
GRAY = "#496779"
TEAL = "#00716B"
ORANGE = "#AE4B2C"
BLUE = "#4C72A2"
FILL = "#C3E6DC"


def bath_entries(data):
    for tag, row in data["films"].items():
        yield tag + "_host", row, "host_eV"
        if tag != "lco":
            yield tag + "_average", row["average"], "bath_eV"
            for site, block in row["positions"].items():
                yield tag + "_" + site, block, "bath_eV"


def pack(path, directory):
    """Separate dense bath arrays from the human-readable measurement archive."""
    data = json.loads(path.read_bytes())
    if data["sources"] != la.sources():
        raise ValueError("changed calculation")
    arrays = {}
    for name, block, key in bath_entries(data):
        values = np.asarray(block[key])
        if values.shape != (54, 54) or not np.isfinite(values).all():
            raise ValueError("invalid removal matrix")
        arrays[name] = values
        block[key] = name
    out = directory / "la_bath.npz"
    np.savez_compressed(out, **arrays)
    data["bath_sha256"] = la.prev.digest(out.read_bytes())
    data["unpacked_sha256"] = la.prev.digest(path.read_bytes())
    (directory / "la.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def load(directory=la.HERE):
    data = json.loads((directory / "la.json").read_bytes())
    path = directory / "la_bath.npz"
    if data["sources"] != la.sources() or la.prev.digest(path.read_bytes()) != data.pop(
        "bath_sha256"
    ):
        raise ValueError("stale spectra or bath matrices")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {name for name, _, _ in bath_entries(data)}:
            raise ValueError("incomplete bath archive")
        for name, block, key in bath_entries(data):
            if block[key] != name:
                raise ValueError("wrong bath site")
            block[key] = z[name].tolist()
    digest = data.pop("unpacked_sha256")
    if digest != la.prev.digest(
        (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    ):
        raise ValueError("changed archive")
    return data


def draw():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    data = load()
    scans = la.scan_rows()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.25))
    fig.subplots_adjust(
        left=0.076, right=0.97, bottom=0.157, top=0.79, wspace=0.16, hspace=0.47
    )
    for ax, (tag, row) in zip(axes.ravel(), data["films"].items(), strict=True):
        meta, x, y = scans[tag]
        if (
            not all(meta[k] == row[k] for k in ("id", "data_sha256", "sha256"))
            or meta["license"] != "CC-BY-4.0"
        ):
            raise ValueError("changed scan or license")
        s = row["spectra"]
        area = la.la.old.rixs.trapezoid
        ax.plot(x, y / area(y, x), ".", ms=4, color=INK, zorder=5)
        if tag != "lco":
            individuals = np.array(
                [s[i]["normalized_profile"] for i in row["positions"]]
            )
            ax.fill_between(
                x, individuals.min(axis=0), individuals.max(axis=0), color=FILL
            )
            ax.plot(x, s["host"]["normalized_profile"], lw=1.6, color=BLUE, ls="--")
        ax.plot(x, s["instant"]["normalized_profile"], color=ORANGE, ls="-.", lw=1.65)
        result = s["joint"]
        curve = np.array(result["normalized_profile"])
        for name, value in la.la.old.compare(x, y, curve).items():
            np.testing.assert_allclose(
                value, result["absolute"][name], rtol=0, atol=1e-9
            )
        ax.plot(x, curve, color=TEAL, lw=2.25)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Energy loss (eV)")
        ax.set_ylabel("Intensity (1/eV)")
        ax.set_title(tag.upper(), weight="bold", loc="left", pad=10, color=INK)
        ax.set_title(
            f"r {result['absolute']['r']:.3f}     R {result['absolute']['R']:.3f}     {100 * result['window_fraction']:.1f}% in window",
            loc="right",
            pad=10,
            color=TEAL,
            fontsize=10.5,
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#E4E9ED")
        ax.tick_params(length=0, pad=6, colors=GRAY)
    limit = max(a.get_ylim()[1] for a in axes.ravel())
    for ax in axes.ravel():
        ax.set_ylim(0, limit)
    fig.text(
        0.044,
        0.937,
        "La N₄,₅ RIXS    /    Joint relaxation and explicit A-site substitution",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.044,
        0.896,
        "101.8 eV incident energy     /     214 measurements per film     /     No energy shift     /     Unit area in the original window",
        fontsize=11,
        color=GRAY,
    )
    legend = [
        Line2D([], [], ls="", marker=".", markersize=7, color=INK, label="Measured"),
        Line2D([], [], color=ORANGE, ls="-.", label="Static response"),
        Line2D([], [], color=BLUE, ls="--", label="Joint, host bath"),
        Line2D([], [], color=TEAL, lw=2.25, label="Joint, film model"),
        Patch(fc=FILL, label="Range across 11 La sites"),
    ]
    fig.legend(
        handles=legend,
        ncol=len(legend),
        loc="upper left",
        bbox_to_anchor=(0.035, 0.885),
        frameon=False,
    )
    fig.text(
        0.044,
        0.064,
        "LCO has no substitution. Each doped model replaces one of twelve La atoms with Ca, Sr or Ba (x = 1/6, nominal x = 0.16).",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.044,
        0.032,
        "K. Siewierska et al., Zenodo 17701942, Fig. 1B (CC BY 4.0). Percentages are calculated spectral weights before window normalization.",
        fontsize=9.5,
        color=GRAY,
    )
    fig.savefig(la.HERE / "film.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.pack is not None:
        pack(args.pack, la.HERE)
    draw()
