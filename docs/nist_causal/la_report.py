"""Audit all 73 La spectra and build curves on each measured film's own energy grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import eigvalsh

from docs.nist_causal import la_bound, la_cost, la_radius
from docs.nist_poles import film, la

transfer = la_bound.transfer
scan, model, old, digest = (
    transfer.la_scan,
    transfer.model,
    transfer.old,
    transfer.digest,
)
HERE = Path(__file__).resolve().parent
TAGS = ("lco", "lcco", "lsco", "lbco")


def sources():
    return transfer.sources() | {
        p.name: digest(p.read_bytes())
        for p in (
            Path(__file__),
            Path(la_radius.__file__),
            Path(la_bound.__file__),
            Path(la_cost.__file__),
        )
    }


def check_profile(raw, row):
    _, x, y = raw
    z = np.asarray(row["normalized_profile"])
    np.testing.assert_allclose(trapezoid(z, x), 1, rtol=0, atol=1e-12)
    scores = old.compare(x, y, z)
    for key in ("R", "r"):
        np.testing.assert_allclose(
            scores[key], row["absolute"][key], rtol=0, atol=1e-10
        )
    if row["maximum_eV"] != x[z.argmax()] or min(z) < 0:
        raise ValueError("profile maximum or positivity")


def read_case(folder, tag, site, mode, row, raw, sha):
    key = f"{tag}_{site}_{mode}"
    data = json.loads((folder / (key + ".json")).read_bytes())
    if mode in ("full", "local", "block"):
        current, actual = transfer.sources(), data["mode"]
    else:
        current, actual = scan.sources(), f"{data['zeta']}_{data['count']}"
    if data["sources"] != current or (data["tag"], data["site"], actual) != (
        tag,
        site,
        mode,
    ):
        raise ValueError("spectrum provenance")
    r = data["result"]
    bath = row["host_eV"] if site == "host" else row["positions"][site]["bath_eV"]
    if (
        r["bath_sha256"] != digest(np.asarray(bath).tobytes())
        or r["local_sha256"] != sha
        or r["id"] != raw[0]["id"]
        or r["data_sha256"] != raw[0]["data_sha256"]
        or r["n"] != (8400 if mode == "3_4" else 6300)
        or not 0 <= r["residual_eV"] < 1e-8
        or not 0 < r["limits"][0] <= r["window_fraction"] <= r["limits"][1] < 1
    ):
        raise ValueError("inconsistent site, data, basis or quadrature")
    np.testing.assert_allclose(sum(r["unbroadened"]), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        r["d1_error_eV"], r["d1_eV"] - old.rixs.FILMS[tag][1], rtol=0, atol=1e-12
    )
    check_profile(raw, r)
    return r


def check_certificate(raw, row, cert):
    _, x, y = raw
    y = y / trapezoid(y, x)
    d = y - row["normalized_profile"]

    def matrix(k):
        re, im = np.asarray(cert[k])
        return re + 1j * im

    w, a, g = map(matrix, ("area", "direction", "full"))
    np.testing.assert_allclose(
        la_bound.bound(y, d, w, a), cert["lower_R"], rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(
        eigvalsh(w, g)[[0, -1]], row["limits"], rtol=0, atol=1e-11
    )
    if (
        cert["local_sha256"] != row["local_sha256"]
        or not 0 <= cert["lower_R"] <= row["absolute"]["R"] + 1e-10
    ):
        raise ValueError("inconsistent source inequality")


def average(raw, group):
    rows = list(group.values())
    r = la.average_samples(raw, rows)
    r["envelope"] = [
        min(a["limits"][0] for a in rows),
        max(a["limits"][1] for a in rows),
    ]
    r["unbroadened"] = np.average(
        [a["unbroadened"] for a in rows],
        axis=0,
        weights=[a["source_strength"] for a in rows],
    ).tolist()
    check_profile(raw, r)
    return r


def summary(films):
    means = {}
    for mode in ("previous", "dynamic", "full"):
        rows = [films[t][mode] for t in TAGS]
        means[mode] = dict(
            mae_eV=np.mean([abs(r["d1_error_eV"]) for r in rows]),
            r=np.mean([r["absolute"]["r"] for r in rows]),
            R=np.mean([r["absolute"]["R"] for r in rows]),
            window_fraction=np.mean([r["window_fraction"] for r in rows]),
        )
    return means


def collect(folder, legacy=None):
    before = sources()
    saved = film.load()
    raw = la.scan_rows()
    radius = json.loads((folder / "radius.json").read_bytes())
    if (
        radius.pop("model_sources") != model.sources()
        or radius["source"] != before["la_radius.py"]
        or radius["atoms"] != saved["gas"]["matrix_sha256"]
    ):
        raise ValueError("changed atomic reference")
    fragments = {}
    controls = ["4_3", "3_4"]
    if legacy is not None:
        controls.append("0_3")
    for tag in TAGS:
        for setting in ["3_3", "static"] + (controls if tag == "lco" else []):
            key = f"{tag}_{setting}"
            path = (
                legacy / "lco_local.npz"
                if setting == "0_3"
                else folder / (key + ".npz")
            )
            with np.load(path) as f:
                info = json.loads(str(f["info"]))
                if setting == "0_3":
                    if info != saved["films"][tag]["local"] or info[
                        "reaction_sha256"
                    ] != digest(f["reaction"].tobytes()):
                        raise ValueError("mismatched previous LCO")
                else:
                    current = (
                        transfer.sources() if setting == "static" else model.sources()
                    )
                    if info.pop("sources") != current:
                        raise ValueError("changed local model")
                if info["tag"] != tag or any(
                    digest(f[k].tobytes()) != d
                    for k, d in info["fragment_sha256"].items()
                ):
                    raise ValueError("invalid fragment")
                fragments[key] = dict(info, file_sha256=digest(path.read_bytes()))
        a, b = fragments[tag + "_3_3"], fragments[tag + "_static"]
        if a["ground"]["input_sha256"] != b["ground"]["input_sha256"] or any(
            b["fragment_delta"].values()
        ):
            raise ValueError("unmatched local Hamiltonian")
    films, sites = {}, {}
    for tag in TAGS:
        row = saved["films"][tag]
        films[tag] = {"previous": row["spectra"]["joint"]}
        check_profile(raw[tag], films[tag]["previous"])
        sites[tag] = {}
        modes = ["3_3", "full"]
        if tag == "lco":
            modes += [*controls, "local", "block"]
        for mode in modes:
            setting = "static" if mode in ("full", "local", "block") else mode
            sha = fragments[f"{tag}_{setting}"]["file_sha256"]
            name = "dynamic" if mode == "3_3" else mode
            group = sites[tag][name] = {
                site: read_case(folder, tag, site, mode, row, raw[tag], sha)
                for site in row.get("positions", {"host": None})
            }
            if len(group) != (1 if tag == "lco" else 11):
                raise ValueError("missing position")
            films[tag][name] = average(raw[tag], group)
    if legacy is not None:
        for key in ("normalized_profile", "d1_eV", "window_fraction", "d2_minus_d1_eV"):
            np.testing.assert_allclose(
                films["lco"]["0_3"][key],
                films["lco"]["previous"][key],
                rtol=0,
                atol=1e-10,
            )
    certificates = {}
    for mode in ("dynamic", "full"):
        cert = json.loads((folder / f"bound_{mode}.json").read_bytes())
        if (
            cert.pop("sources") != transfer.sources()
            or cert["script"] != before["la_bound.py"]
            or cert["mode"] != mode
        ):
            raise ValueError("changed support model")
        check_certificate(raw["lco"], sites["lco"][mode]["host"], cert)
        certificates[mode] = cert
    cost = json.loads((folder / "cost.json").read_bytes())
    if (
        cost.pop("sources") != transfer.sources()
        or cost["script"] != before["la_cost.py"]
        or cost["fragment_sha256"] != fragments["lco_static"]["file_sha256"]
    ):
        raise ValueError("unmatched kernel benchmark")
    timings = {}
    for path in sorted(folder.glob("*.time")):
        wall, user, sys, peak = path.read_text().split()
        timings[path.stem] = dict(
            wall_s=float(wall),
            user_s=float(user),
            system_s=float(sys),
            peak_KiB=int(peak),
        )
    if before != sources():
        raise ValueError("source changed")
    return dict(
        sources=before,
        legacy_lco_recomputed=legacy is not None,
        gas=saved["gas"],
        radius=radius,
        fragments=fragments,
        means=summary(films),
        films=films,
        sites=sites,
        certificates=certificates,
        cost=cost,
        external_time=timings,
    )


def plot(data, path):
    import matplotlib.pyplot as plt

    raw = la.scan_rows()
    with plt.rc_context(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), sharey=True)
        for ax, tag in zip(axes.flat, TAGS, strict=True):
            _, x, y = raw[tag]
            ax.plot(
                x,
                y / trapezoid(y, x),
                "o",
                markersize=2.8,
                color="#213340",
                label="Measurement",
                zorder=3,
            )
            for mode, label, color, ls in (
                ("previous", "Previous", "#236AA0", "-"),
                ("dynamic", "Compact 4f", "#AD4C1D", "--"),
                (
                    "full",
                    "Compact 4f + static response on transfer states",
                    "#077762",
                    "-",
                ),
            ):
                row = data["films"][tag][mode]
                ax.plot(
                    x, row["normalized_profile"], c=color, ls=ls, lw=1.9, label=label
                )
            ax.set_title(tag.upper(), loc="left", weight="bold")
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False)
        fig.supxlabel("Energy loss (eV)")
        fig.supylabel("Window-normalized intensity (1/eV)")
        fig.tight_layout(rect=(0.01, 0.01, 1, 0.94))
        fig.savefig(path, dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "legacy",
        type=Path,
        nargs="?",
        help="Original local snapshot directory, for the additional LCO repeat only",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    args.output = args.output or args.folder
    data = collect(args.folder, args.legacy)
    print(data["means"])
    (args.output / "la.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )
    plot(data, args.output / "la.png")
