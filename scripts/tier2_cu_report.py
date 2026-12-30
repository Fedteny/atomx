"""Frozen Cu foil, signed changes by path order and independent APS transfer."""

import argparse
import json
from pathlib import Path
from types import ModuleType

import numpy as np

from scripts import (
    cu_k_aps as aps,
)
from scripts import (
    cu_k_temperature as series,
)
from scripts import (
    excited_cu_score as foil,
)
from scripts import (
    tier2_cu_reference as ref,
)
from scripts import (
    tier2_cu_shells as shells,
)
from scripts import (
    tier2_cu_transfer as transfer,
)

K = foil.GRID


def scores(chi, target):
    z = K**2 * chi
    high = K >= 7

    def ratio(a, b):
        return float(np.linalg.norm(a) / np.linalg.norm(b))

    return dict(
        **foil.score(K, chi, target),
        amplitude=ratio(z, target),
        high_amplitude=ratio(z[high], target[high]),
        high_R=ratio((z - target)[high], target[high]) ** 2,
    )


def compare(calcs, target):
    rows = {key: scores(y, target) for key, y in calcs.items()}
    a, b = rows["atomx"], rows["feff"]
    return {**rows, "wins": bool(a["pearson_r"] > b["pearson_r"] and a["R"] < b["R"])}


def data(d, other):
    return dict(atomx=d["chi"], matched=d["exact"].sum(0), feff=np.array(other["chi"]))


def decompose(old, new, y):
    """Exact change in squared residual, including interference terms."""

    def components(d):
        return np.vstack([d["exact"], d["full"] - d["leg"].sum(0)])

    change = K**2 * (components(new) - components(old))
    residual_sum = K**2 * (new["chi"] + old["chi"]) - 2 * y
    terms = change @ residual_sum / (y @ y)
    np.testing.assert_allclose(
        terms.sum(), scores(new["chi"], y)["R"] - scores(old["chi"], y)["R"], atol=1e-13
    )
    raw = new["full"] - old["full"]
    corr = (new["exact"] - new["leg"]) - (old["exact"] - old["leg"])
    thermal = (np.vstack([raw, corr]) * K**2) @ residual_sum / (y @ y)
    np.testing.assert_allclose(thermal.sum(), terms.sum(), atol=1e-13)
    fixed = old["chi"] + raw
    return dict(
        orders=dict(
            zip(("two", "three", "four", "remaining"), terms.tolist(), strict=True)
        ),
        covariance=dict(
            zip(("full_leg", "two", "three", "four"), thermal.tolist(), strict=True)
        ),
        fixed_covariance=scores(fixed, y),
        fixed_covariance_change=max(abs(raw)),
        covariance_only_change=max(abs(new["chi"] - fixed)),
    )


def aps_check(models):
    energy, mu, header = aps.transmission(
        aps._verified(aps.HYPER_XAS / aps.XDI, aps.XDI)
    )
    reducer = ModuleType("xasnorm")
    exec(
        compile(
            aps._verified(aps.HYPER_XAS / aps.REDUCER, aps.REDUCER), aps.REDUCER, "exec"
        ),
        reducer.__dict__,
    )
    report = {}
    for key, edge in [
        ("derivative", reducer.find_e0(energy, mu)),
        ("scan_header", header),
    ]:
        target, inputs = aps.reduce_scan(reducer, energy, mu, edge)
        report[key] = {**inputs, **compare(models, target)}
    return report


def run(work, archive, out):
    out.mkdir(parents=True, exist_ok=True)
    y = series.targets(foil.ARCHIVE)
    source = foil.sha256(archive)
    modules = [
        Path(f.__file__)
        for f in (
            aps,
            series,
            foil,
            ref,
            shells,
            transfer,
            shells.real_space,
            shells.debye,
            shells.closed_paths,
        )
    ]
    meta = dict(
        archive=source,
        foil=dict(zip(series.MEMBERS, series.DIGESTS, strict=True)),
        source={p.name: foil.sha256(p) for p in [*modules, Path(__file__)]},
        radii={},
        temperature={},
        aps_sha256={k: aps.SHA256[k] for k in (aps.XDI, aps.REDUCER)},
    )
    curves = {}
    previous = None

    def load(file):
        with np.load(file) as z:
            d = dict(z)
        if d["source"] != source or d["real_space"] != meta["source"]["real_space.py"]:
            raise ValueError("wrong model source")
        if d["code"].item() not in (
            meta["source"]["tier2_cu_shells.py"],
            "ffa65a953114e8146c0ba1d4123a5550093ce2ea39bd49478818148197437bd3",
        ):
            raise ValueError("unexpected scattering driver")
        if d["residual"].max() > 1e-9:
            raise ArithmeticError("scattering residual")
        np.testing.assert_allclose(
            d["chi"], d["full"] + (d["exact"] - d["leg"]).sum(0), rtol=0, atol=1e-13
        )
        return d

    for r in (6, 7, 8):
        job = work / "ref" / str(r)
        reference = json.loads((job / "result.json").read_text())
        d = load(work / f"cu{r}.npz")
        np.testing.assert_array_equal(d["grid"], K)
        np.testing.assert_array_equal(d["count"], reference["count"])
        np.testing.assert_array_equal(d["xyz"], shells.sites(r)[0])
        if (job / "feff.inp").read_text() != ref.feff_input(r) or any(
            foil.sha256(job / k) != v for k, v in reference["files"].items()
        ):
            raise ValueError("wrong FEFF source")
        table = np.loadtxt(job / "chi.dat")
        np.testing.assert_array_equal(
            foil.on_grid(table[:, 0], table[:, 1]), reference["chi"]
        )
        calc = data(d, reference)
        curves[r] = calc
        stats = compare(calc, y[-1])
        stats.update(
            lmax_change=np.max(abs(d["refine_chi"] - d["chi"][::30])),
            max_residual=d["residual"].max(),
            counts=d["count"].tolist(),
            channels=int(d["channels"]),
            execution_code=d["code"].item(),
            solver_file=foil.sha256(work / f"cu{r}.npz"),
            reference=reference,
        )
        if r > 6:
            stats["delta_R"] = decompose(previous, d, y[-1])
            stats["max_change"] = {
                key: np.max(abs(v - curves[r - 1][key])) for key, v in calc.items()
            }
        previous = d
        meta["radii"][r] = stats
    extra = work / "six.npz"
    if extra.exists():
        with np.load(extra) as f:
            if (
                f["base"] != foil.sha256(work / "cu8.npz")
                or f["paths"] != meta["source"]["closed_paths.py"]
            ):
                raise ValueError("wrong six-leg source")
            delta = np.max(abs(f["chi"] - curves[8]["atomx"]))
            meta["six_legs"] = dict(
                count=f["count"].tolist(),
                classes=f["classes"].tolist(),
                code=f["code"].item(),
                max_change=delta,
                passed=bool(delta < 0.005),
                scores=scores(f["chi"], y[-1]),
                matched=scores(f["exact"].sum(0), y[-1]),
            )
            np.savetxt(
                out / "covariance.csv",
                np.column_stack((K, f["chi"], (f["exact"] - f["leg"]).T)),
                delimiter=",",
                comments="",
                header="k_inv_A,chi_six,d2,d3,d4,d5,d6",
            )
    meta["aps"] = aps_check(curves[8])
    base = work / "temperatures"
    history = json.loads((base / "feff.json").read_text())
    meta["transfer_sha256"] = foil.sha256(base / "feff.json")
    meta["paths"] = history["paths"]
    if any(foil.sha256(work / "ref/8" / k) != v for k, v in history["paths"].items()):
        raise ValueError("temperature path cache changed")
    rows = []
    for i, t in enumerate(series.T):
        trace = history["temperature"][str(t)]
        if t == 293:
            d = previous
            np.testing.assert_array_equal(trace["chi"], curves[8]["feff"])
        else:
            d = load(base / f"t{t}.npz")
            np.testing.assert_array_equal(d["count"], previous["count"])
            if int(d["t"]) != t:
                raise ValueError("wrong temperature")
        if foil.sha256(base / str(t) / "chi.dat") != trace["chi.dat"]:
            raise ValueError("temperature reference changed")
        model = data(d, trace)
        stats = compare(model, y[i])
        stats.update(
            residual=d["residual"].max(),
            reference={k: v for k, v in trace.items() if k != "chi"},
        )
        meta["temperature"][int(t)] = stats
        if i == 0:
            cold = model
        rows.append(np.column_stack((np.full_like(K, t), K, *model.values())))
    meta["cooling"] = compare(
        {k: v - curves[8][k] for k, v in cold.items()}, y[0] - y[-1]
    )
    meta["wins_K"] = [t for t, v in meta["temperature"].items() if v["wins"]]
    meta["passed_shell"] = bool(meta["radii"][8]["max_change"]["atomx"] < 0.005)
    np.savetxt(
        out / "temperatures.csv",
        np.vstack(rows),
        header="T_K,k_inv_A,chi_atomx,chi_matched,chi_feff",
        delimiter=",",
        comments="",
    )
    np.savetxt(
        out / "shells.csv",
        np.column_stack((K, *[v for c in curves.values() for v in c.values()])),
        header="k_inv_A,"
        + ",".join(f"chi_{k}_{r}A" for r, c in curves.items() for k in c),
        delimiter=",",
        comments="",
    )
    (out / "metrics.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    status = run(args.work, args.archive, args.out)
    print(status["wins_K"], status["passed_shell"])
