"""Fixed Cu K foil spectra. Partition signed errors without fitting the data."""

import json
from pathlib import Path

import numpy as np

from docs.spectra_tier2.satellites import feff_control as control
from scripts import cu_k_heldout as held
from scripts import cu_k_satellites as sat
from scripts import cu_k_validation as val

HERE = Path(__file__).resolve().parent
SCORES = HERE.parent / "p0_routes/scores.json"
SCORES_SHA = "872e8b8d5f439e5380e8f52728910415a8ca8f528bfc39352efe09c4d990e58a"
K = val.foil.GRID
WINDOWS = {"middle": K < 7, "high": K >= 7, "full": K >= 3}
TEMPS = [str(t) for t in val.series.T]
TERMS = ("fixed", "change", "cross")


def check(actual, expected, atol=1e-12):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ArithmeticError("nonfinite foil diagnostic")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def spectra():
    """Re-extract targets and verify both common-kernel models against published scores."""
    archive = json.loads(val.transfer.checked(SCORES, SCORES_SHA))
    control_path = sat.D / "feff_control.json"
    external_path = held.HERE / "report.json"

    def published(file):
        digest = archive["references"][str(file.relative_to(HERE.parents[1]))]
        return json.loads(val.transfer.checked(file, digest))

    common = published(control_path)
    extra = published(external_path)["cases"]
    for module in (
        val,
        val.report,
        val.series,
        val.aps,
        val.transfer,
        val.foil,
        control,
        sat,
        sat.sat,
        sat.loss,
    ):
        path = Path(module.__file__)
        if sat.sha(path) != common["sources"][path.name]:
            raise ValueError(f"changed scoring or convolution source {path.name}")
    prediction = sat.D / "prediction.csv"
    if (
        sat.sha(prediction) != control.PREDICTION_SHA
        or sat.sha(control.ARCHIVE) != control.ARCHIVE_SHA
    ):
        raise ValueError("Cu prediction or FEFF10 inputs changed")
    native, _ = control.spectra(common["feff_input"])
    feff, _ = sat.apply(native, sat.kernel())
    table = np.loadtxt(prediction, delimiter=",", skiprows=1).reshape(10, 61, -1)
    np.testing.assert_array_equal(table[:, :, :2], val.read("atomx", 8)[:, :, :2])
    atomx = table[:, :, 2]
    check(atomx, sat.apply(sat.spectra()[0], sat.kernel())[0])
    # Reuse the verified reductions without computing any new scattering.
    targets = val.targets()
    curves = {
        name: np.stack(pair) for name, *pair in zip(TEMPS, atomx, feff, strict=True)
    }
    curves["cooling"] = curves["11"] - curves["293"]
    for key in targets.keys() - curves.keys():
        if not key.startswith("aps"):
            raise ValueError(key)
        curves[key] = curves["293"]
    reference = {key: row["candidate"] for key, row in common["scores"].items()}
    nsls, cold = held.inputs()
    for edge, y in nsls.items():
        key = "nsls91_" + edge
        targets[key] = y
        curves[key] = np.stack([cold["atomx_kernel"], cold["feff_kernel"]])
        reference[key] = extra[edge]["scores"]["feff_kernel"]
    if not (
        len(targets) == 17
        and targets.keys()
        == curves.keys()
        == archive["scores"].keys()
        == reference.keys()
    ):
        raise ValueError("unexpected experimental cases")
    errors = []
    for key, y in targets.items():
        for chi, published in zip(
            curves[key], (archive["scores"][key], reference[key]), strict=True
        ):
            observed = val.score(chi, y)
            if len(observed) != 6 or observed.keys() != published.keys():
                raise ValueError("score fields changed")
            errors.extend(abs(value - published[k]) for k, value in observed.items())
    check(errors, np.zeros(len(errors)), 1e-9)
    files = (
        Path(__file__),
        SCORES,
        prediction,
        control_path,
        external_path,
        held.XDI,
        held.HERE / "frozen.json",
        sat.loss.POLES,
        Path(sat.sat.__file__),
        Path(sat.__file__),
        Path(val.__file__),
        Path(control.__file__),
        Path(held.__file__),
        control.ARCHIVE,
    )
    return (
        targets,
        curves,
        dict(
            inputs={p.name: sat.sha(p) for p in files},
            max_score_error=max(errors),
            checked_scores=len(errors),
        ),
    )


def partition(error, fixed, y):
    """Rows are atomx and FEFF10. The same target normalizes all three terms."""
    denominator = y @ y
    change = error - fixed
    components = np.stack((fixed, change))
    projections = components @ y / denominator
    transverse = components - projections[..., None] * y

    def terms(vectors):
        u, v = vectors
        return np.array([(u * u).sum(-1), (v * v).sum(-1), 2 * (u * v).sum(-1)])

    parts = terms(components) / denominator
    along = terms(projections[..., None])
    normal = terms(transverse) / denominator
    check(parts, along + normal)
    check(parts.sum(0), (error**2).sum(1) / denominator)
    return {
        "atomx": parts[:, 0].tolist(),
        "feff": parts[:, 1].tolist(),
        "delta": (parts[:, 0] - parts[:, 1]).tolist(),
        "delta_along": (along[:, 0] - along[:, 1]).tolist(),
        "delta_transverse": (normal[:, 0] - normal[:, 1]).tolist(),
    }


def observation(y, error, anchors):
    rows = {}
    for name, mask in WINDOWS.items():
        v, e = y[mask], error[:, mask]
        norm = v @ v
        r = (e**2).sum(1) / norm
        delta = r[0] - r[1]
        projection = e @ v / norm
        residual = e - projection[:, None] * v
        transverse = (residual**2).sum(1) / norm
        check(r, projection**2 + transverse)
        rows[name] = dict(
            R=r.tolist(),
            delta_R=delta,
            signed_projection=projection.tolist(),
            delta_along=projection[0] ** 2 - projection[1] ** 2,
            delta_transverse=transverse[0] - transverse[1],
            minimum_relative_change=max(0.0, np.sqrt(r[0]) - np.sqrt(r[1])),
            weight=norm / (y @ y),
            contribution=delta * norm / (y @ y),
            **{key: partition(e, b[:, mask], v) for key, b in anchors.items()},
        )
    bands = [rows["middle"], rows["high"]]
    check(sum(row["contribution"] for row in bands), rows["full"]["delta_R"])
    for key in anchors:
        for model in ("atomx", "feff", "delta"):
            check(
                sum(row["weight"] * np.asarray(row[key][model]) for row in bands),
                rows["full"][key][model],
            )
    return rows


def pooled(y, errors):
    """Cross-check the temperature-centered partition with all pair differences."""
    denominator = np.sum(y**2)
    mean = errors.mean(0)
    fixed = len(y) * (mean**2).sum(-1) / denominator
    change = ((errors - mean) ** 2).sum((0, 2)) / denominator
    cross = 2 * ((errors - mean) * mean).sum((0, 2)) / denominator
    check(cross, np.zeros(2))
    i, j = np.triu_indices(len(y), 1)
    contrasts = ((errors[i] - errors[j]) ** 2).sum(-1)
    check(contrasts.sum(0) / (len(y) * denominator), change)
    total = (errors**2).sum((0, 2)) / denominator
    check(fixed + change + cross, total)
    return dict(
        R=total.tolist(),
        fixed=fixed.tolist(),
        change=change.tolist(),
        delta_fixed=fixed[0] - fixed[1],
        delta_change=change[0] - change[1],
        lower_contrasts=int(np.sum(contrasts[:, 0] < contrasts[:, 1])),
        contrasts=len(i),
        other_pairs_K=[
            [int(TEMPS[a]), int(TEMPS[b])]
            for a, b, (atomx, feff) in zip(i, j, contrasts, strict=True)
            if atomx >= feff
        ],
    )


def run():
    np.testing.assert_array_equal(K, np.arange(30, 91) / 10)
    targets, curves, audit = spectra()
    errors = {key: curves[key] * K**2 - y for key, y in targets.items()}
    y = np.stack([targets[k] for k in TEMPS])
    e = np.stack([errors[k] for k in TEMPS])
    anchors = {"from_11": e[0], "from_mean": e.mean(0)}
    cases = {
        key: observation(obs, errors[key], anchors if key in TEMPS else {})
        for key, obs in targets.items()
    }
    # Cooling interchanges the sign of both changes and the experimental contrast.
    for name, mask in WINDOWS.items():
        endpoint = cases["293"][name]["from_11"]
        expected = [endpoint[m][1] for m in ("atomx", "feff")]
        check(
            np.asarray(cases["cooling"][name]["R"])
            * np.sum(targets["cooling"][mask] ** 2)
            / np.sum(y[-1, mask] ** 2),
            expected,
        )
    aggregate = {}
    for name, mask in WINDOWS.items():
        group = pooled(y[:, mask], e[:, :, mask])
        weights = np.sum(y[:, mask] ** 2, axis=1)
        for index, model in enumerate(("atomx", "feff")):
            rows = [cases[k][name]["from_mean"][model] for k in TEMPS]
            check(
                np.average(rows, axis=0, weights=weights),
                [group["fixed"][index], group["change"][index], 0.0],
            )
        aggregate[name] = group
    warm = [cases[k] for k in TEMPS if int(k) >= 100]
    verdict = dict(
        middle_loss_high_gain=all(
            c["middle"]["delta_R"] > 0 > c["high"]["delta_R"] for c in warm
        )
    )
    for name in ("middle", "full"):
        _, change, cross = np.array([c[name]["from_11"]["delta"] for c in warm]).T
        verdict[name] = dict(
            change_dominates=int(np.sum(change > abs(cross))),
            cross_dominates=int(np.sum(cross > abs(change))),
            cases=len(warm),
        )
    middle = [row["middle"] for row in cases.values()]
    verdict["projection_counts"] = dict(
        cases=len(middle),
        atomx_more_negative=sum(
            bool(a < f < 0) for a, f in (r["signed_projection"] for r in middle)
        ),
        atomx_lower_transverse=sum(bool(r["delta_transverse"] < 0) for r in middle),
    )
    return dict(
        audit=audit,
        models=["atomx", "feff"],
        terms=TERMS,
        verdict=verdict,
        pooled=aggregate,
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
