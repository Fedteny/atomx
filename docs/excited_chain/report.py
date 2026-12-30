"""Assemble verified Cu and NiO results without redistributing external spectra."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

from scripts import excited_cu_score as foil


def plot(cu, ex, nio, loss, out):
    navy, green, orange, gray = "#163556", "#017c78", "#c85226", "#68788d"
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bec9d1",
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.8,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.axisbelow": True,
        }
    )
    fig, ax = plt.subplots(3, 2, figsize=(12, 10.6), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.13, h_pad=0.11, wspace=0.03, hspace=0.035)
    a, b, c, d, e, f = ax.flat
    for axis in (a, b, d, e, f):
        axis.grid(axis="y", color="#e3e9ed", linewidth=0.8)
    k = cu["k"]
    a.plot(k, k**2 * cu["single"], "--", color=gray, label="Single")
    a.plot(k, k**2 * cu["full"], color=green, label="All orders")
    a.plot(k, foil.experiment(foil.ARCHIVE), color=navy, label="293 K foil", lw=2)
    a.set(title="a   Cu K edge    /    First shell vs experiment", ylabel="k²χ  (Å⁻²)")
    b.plot(
        k,
        ex["local_100_full"] - ex["local_100_single"],
        color=navy,
        label="Local exchange",
    )
    b.plot(
        k,
        ex["fock_100_full"] - ex["fock_100_single"],
        color=orange,
        label="Fock exchange",
    )
    b.set(
        title="b   Cu K edge    /    Effect of repeated scattering",
        ylabel="χ (all orders) − χ (single)",
    )
    for axis in (a, b):
        axis.set(xlim=(3, 9), xlabel="Photoelectron wave number  (Å⁻¹)")
        axis.legend(loc="upper left", ncol=3)
        axis.set_ylim(top=axis.get_ylim()[1] * 1.32)
    det = nio["detuning_eV"]
    edges = nio["edges"]
    image = nio["kh"][-1].reshape(len(det), -1, 10).sum(axis=2)
    mesh = c.pcolormesh(
        edges[::10],
        np.r_[det - 1, det[-1] + 1],
        image,
        cmap="magma",
        norm=PowerNorm(0.5),
        shading="flat",
    )
    c.set(
        title="c   NiO    /    Full KH intensity",
        xlim=(0, 16),
        xlabel="Energy loss  (eV)",
        ylabel="Model detuning  (eV)",
        yticks=det[::2],
    )
    fig.colorbar(mesh, ax=c, pad=0.025, format="%.4f", label="Mass per 0.5 eV")
    for j, color, label in [(1, orange, "First Born"), (2, navy, "On-site only")]:
        d.plot(det, 100 * nio["l1_vs_full"][j], "o-", ms=5, color=color, label=label)
    d.set(
        title="d   NiO    /    Error relative to full KH map",
        ylabel="L1 difference  (%)",
        ylim=(0, 16),
    )
    d.legend(ncol=2, loc="upper center")
    for j, color, label in [
        (0, gray, "Free"),
        (1, orange, "Born"),
        (2, navy, "On-site"),
        (3, green, "Full"),
    ]:
        e.plot(
            det, nio["xas"][j], "o-" if j == 3 else "--", ms=4, color=color, label=label
        )
    e.set(
        title="e   NiO    /    Absorption from the same states",
        ylabel="Absorption  (model units)",
        ylim=(0, 0.022),
    )
    e.legend(ncol=4, loc="upper center")
    for axis in (d, e):
        axis.set(xlabel="Model detuning  (eV)", xticks=det, xlim=(-4.3, 12.3))
    for key, color, label, ls in [
        ("dipole", gray, "Dipole", "--"),
        ("single", navy, "Finite q", "-"),
        ("plural", orange, "+ model low loss", "-"),
    ]:
        f.plot(loss["loss_eV"], 1e9 * loss[key], ls, color=color, label=label)
    f.set(
        title="f   Cu L₂,₃    /    200 keV, 0–20 mrad",
        xlabel="Energy loss  (eV)",
        xlim=(929, 1005),
        ylabel="Mass per 0.05 eV  (×10⁻⁹)",
    )
    f.legend(loc="upper right")
    fig.savefig(out / "spectra.png", dpi=175)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = {}
    hashes = {}
    for label in ("cu-ms", "exchange", "nio", "loss"):
        path = args.run / (label + ".npz")
        with np.load(path, allow_pickle=False) as z:
            data[label] = dict(z)
        hashes[path.name] = foil.sha256(path)
    cu, ex, nio, loss = data.values()
    control = json.loads((args.run / "feff/scores.json").read_text())
    if control["theory_sha256"] != hashes["cu-ms.npz"] or control[
        "theory"
    ] != foil.check_theory(cu):
        raise ValueError("Cu scoring and theory snapshots differ")
    np.testing.assert_array_equal(ex["k"], cu["k"])
    np.testing.assert_array_equal(ex["positions_A"], cu["positions_A"])
    meta = json.loads(ex["metadata"].item())
    for name in ("config", "radius_bohr", "interstitial_Ha"):
        if meta[name] != control["theory"][name]:
            raise ValueError("changed Cu atom or reference")
    np.testing.assert_array_equal(nio["labels"], ["free", "born", "onsite", "full"])
    np.testing.assert_array_equal(nio["detuning_eV"], np.arange(-4, 13, 2))
    kh = nio["kh"]
    rel = abs(kh - kh[-1]).sum(-1) / kh[-1].sum(-1)
    np.testing.assert_allclose(rel, nio["l1_vs_full"], rtol=1e-12, atol=0)
    err = abs(nio["xas"] / nio["norm_xas"] - 1)[[0, 2, 3]].max()
    if not err <= 1e-10:
        raise ValueError("NiO norm check failed")
    for path, sha in json.loads(nio["sha256"].item()).items():
        if foil.sha256(Path(path)) != sha:
            raise ValueError(f"changed NiO dependency: {path}")
    stats = dict(
        cu_k=control,
        exchange=meta,
        elnes=json.loads(loss["metadata"].item()),
        nio=dict(
            detuning_eV=nio["detuning_eV"].tolist(),
            labels=nio["labels"].tolist(),
            max_exact_norm_error=err,
            xas=nio["xas"].tolist(),
            kh_integrals=kh.sum(-1).tolist(),
            l1_vs_full=rel.tolist(),
            sha256=json.loads(nio["sha256"].item()),
        ),
        inputs=hashes,
        report_sha256=foil.sha256(Path(__file__)),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.out / "results.npz",
        **{
            group + "_" + key: value
            for group, part in data.items()
            for key, value in part.items()
        },
    )
    plot(cu, ex, nio, loss, args.out)
    stats["results_sha256"] = foil.sha256(args.out / "results.npz")
    (args.out / "metrics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print("Cu K frozen gate:", "PASS" if control["passed"] else "FAIL")


if __name__ == "__main__":
    main()
