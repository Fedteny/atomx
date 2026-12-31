"""Pack and verify explicit, projected, and optically measured Si diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.embedding import band_bse, band_optics, density_vertices
from atomx.methods import finite_q, gw_moments, gw_moments_batch
from docs.gw_dyson import q_si
from docs.gw_p0 import si, si_batch, si_fresh, si_matrix, si_optical, si_projector
from docs.non_xas import mesh, optics

HERE = Path(__file__).resolve().parent
OLD = Path(q_si.__file__).with_suffix(".json")
ARCHIVE = HERE / "si.json"
TAGS = tuple(q_si.TRANSFER)


def sources():
    paths = [
        Path(m.__file__)
        for m in (
            band_bse,
            band_optics,
            density_vertices,
            finite_q,
            gw_moments,
            gw_moments_batch,
            q_si,
            si,
            si_batch,
            si_fresh,
            si_matrix,
            si_optical,
            si_projector,
            mesh,
            optics,
        )
    ]
    return {
        p.name: optics.digest(p)
        for p in [*paths, Path(__file__), mesh.ARCHIVE, optics.ARCHIVE, OLD]
    }


def load_stats(path):
    lines = path.read_text().splitlines()

    def value(key):
        return next(t.strip().split(": ", 1)[1] for t in lines if key in t)

    if int(value("Exit status")):
        raise ValueError("SCF failure")
    parts = value("Elapsed (wall clock)").split(":")
    return dict(
        cpu=float(value("User time (seconds)")) + float(value("System time (seconds)")),
        seconds=sum(float(t) * 60**i for i, t in enumerate(reversed(parts))),
        peak_KiB=int(value("Maximum resident set size")),
    )


def pack(directory, abacus):
    def read(name):
        return json.loads((directory / f"{name}.json").read_bytes())

    if optics.digest(abacus) != si_fresh.BINARY:
        raise ValueError("changed ABACUS executable")
    return dict(
        sources=sources(),
        cutoffs=list(si.CUTS),
        abacus=si_fresh.BINARY,
        eta_ha=optics.ETA,
        scf={str(n): load_stats(directory / f"s{n}/stats") for n in (7, 14)},
        head=[read(f"head{n}_{tag}") for n in (7, 14) for tag in TAGS],
        matrix=[read(f"matrix_{tag}") for tag in TAGS],
        batch=[read(f"batch_{tag}") for tag in TAGS],
        timing={
            key: [read(f"{key}_{i + 1}") for i in range(4)]
            for key in ("abba", "baab", "perf", "recheck")
        },
        optical=[read(f"opt{n}") for n in (7, 8, 12, 14)],
    )


def replay_optical(data):
    # Recompute the four experimental gates at both previously registered
    # grids. These are development data. Neither sampling nor smearing is fit.
    nk = np.load(optics.ARCHIVE, allow_pickle=False)["nk"]
    x = optics.coordinates(nk)
    exp = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    old = mesh.report()["runs"]
    wins = {"kb": 0, "bare": 0}
    scores = {}
    for row in data["optical"]:
        n = row["mesh"]
        scores[n] = {}
        for result in row["results"]:
            pred = np.array(result["real"]) + 1j * np.array(result["imag"])
            t = result["operator"]
            if pred.shape != (46,) or min(pred.imag) < 0:
                raise ValueError("unexpected optical sample")
            values = optics.score(pred, exp)
            weight = trapezoid(x * pred.imag, x) / trapezoid(x * exp.imag, x)
            np.testing.assert_allclose(weight, result["window_ratio"], rtol=1e-12)
            for side in ("real", "imag"):
                for metric in ("MAE", "R"):
                    a = values[side][metric]
                    np.testing.assert_allclose(
                        a, result["score"][side][metric], rtol=1e-12
                    )
                    if n in (8, 12):
                        if t == "bare":
                            np.testing.assert_allclose(
                                a, old[str(n)]["atomx"][side][metric], rtol=1e-12
                            )
                        wins[t] += int(a < old[str(n)]["exciting"][side][metric])
            scores[n][t] = values
    stable = all(
        abs(scores[12]["kb"][s][m] / scores[8]["kb"][s][m] - 1) < 0.05
        for s in ("real", "imag")
        for m in ("R", "MAE")
    )
    return dict(wins=wins, stable=stable)


def verify(data):
    if (
        data["sources"] != sources()
        or data["abacus"] != si_fresh.BINARY
        or data["eta_ha"] != optics.ETA
    ):
        raise ValueError("changed Si archive")
    previous = {
        (r["mesh"], r["direction"]): r for r in json.loads(OLD.read_bytes())["runs"]
    }
    heads = {(t["mesh"], t["direction"]): t for t in data["head"]}
    if previous.keys() != heads.keys() or len(heads) != 8:
        raise ValueError("incomplete direction set")
    max_change = 0.0
    for key, t in heads.items():
        previous_curve = previous[key]["loss_head_only"]
        max_change = max(
            max_change,
            max(abs(np.array(previous_curve) - t["cases"][0]["direct"]["loss"])),
        )
        src = next(r["source"] for r in data["optical"] if r["mesh"] == key[0])
        if src != t["source"] or [r["cut_eV"] for r in t["cases"]] != list(si.CUTS):
            raise ValueError("changed basis or cutoff")
        for r in t["cases"]:
            for field in ("direct", "quadrature"):
                y = r[field]
                loss = np.array(y["loss"])
                w = q_si.OM / q_si.EV
                integ = (2 / np.pi) * trapezoid(w * loss, w)
                np.testing.assert_allclose(
                    integ / y["raw_moment_ha2"], y["window_fraction"], rtol=1e-12
                )
                np.testing.assert_allclose(
                    q_si.peak_position(loss), y["peak_eV"], atol=1e-12
                )
            np.testing.assert_allclose(
                r["quadrature"]["raw_moment_ha2"], t["target_ha2"], rtol=1e-11
            )
            np.testing.assert_allclose(
                r["direct"]["raw_moment_ha2"]
                + 2 * r["tail_weight_ha"] * r["tail_eV"] / q_si.EV,
                t["target_ha2"],
                rtol=1e-11,
            )
    error = 0.0
    reference = {t["direction"]: t for t in data["matrix"]}
    for r in data["matrix"] + data["batch"] + sum(data["timing"].values(), []):
        tag = r["direction"]
        t = heads[(7, tag)]
        if r["source"] != t["source"] or r["cutoff_eV"] != 120:
            raise ValueError("matrix snapshot")
        for a, b in (
            (r["loss"], reference[tag]["loss"]),
            (r["head"], t["cases"][-1]["direct"]["loss"]),
        ):
            error = max(error, float(np.max(abs(np.array(a) - b))))
    trials = data["timing"]["abba"] + data["timing"]["baab"]
    seq = [a["grouped"] for a in trials]
    if seq != [False, True, True, False, True, False, False, True]:
        raise ValueError("timing order")
    t = np.array([a["seconds"] for a in trials])
    ratio = np.mean(t[~np.array(seq)], axis=0) / np.mean(t[seq], axis=0)
    repeat = data["timing"]["recheck"]
    if [r["grouped"] for r in repeat] != [False, True, True, False]:
        raise ValueError("recheck order")
    tt = np.asarray([r["seconds"][-1] for r in repeat])
    return dict(
        optical=replay_optical(data),
        curve_error=error,
        changed_scf_40=max_change,
        speed_ratio=ratio.tolist(),
        recheck_ratio=float((tt[0] + tt[3]) / (tt[1] + tt[2])),
        recheck_load=all(
            max(r["loads"]) <= 8 and r["cpu"] / r["seconds"][-1] >= 0.85 for r in repeat
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", nargs=2, type=Path, metavar=("DIRECTORY", "ABACUS"))
    args = p.parse_args()
    dataset = pack(*args.pack) if args.pack else json.loads(ARCHIVE.read_bytes())
    print(verify(dataset))
    if args.pack:
        ARCHIVE.write_text(json.dumps(dataset, allow_nan=False) + "\n")
