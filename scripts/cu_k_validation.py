"""Fixed-window Cu foil and APS scoring shared by post-dispersion diagnostics."""

from pathlib import Path
from types import ModuleType

import numpy as np

from scripts import cu_k_aps as aps
from scripts import cu_k_temperature as series
from scripts import cu_k_transfer_validation as transfer
from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report

D = transfer.HERE.parent


def targets():
    """Recompute both APS energy zeros without changing any fit window."""
    reducer = ModuleType("xasnorm")
    exec(
        compile(
            aps._verified(aps.HYPER_XAS / aps.REDUCER, aps.REDUCER), aps.REDUCER, "exec"
        ),
        reducer.__dict__,
    )
    y = series.targets(foil.ARCHIVE)
    cases = {str(int(t)): z for t, z in zip(series.T, y, strict=True)}
    cases["cooling"] = y[0] - y[-1]
    for sid, (e, mu, header) in [
        (89, aps.transmission(aps._verified(aps.HYPER_XAS / aps.XDI, aps.XDI))),
        (
            92,
            transfer.transmission(transfer.checked(transfer.XDI, transfer.XDI_SHA))[:3],
        ),
    ]:
        edges = {"derivative": float(reducer.find_e0(e, mu)), "scan_header": header}
        if sid == 92 and edges != transfer.EDGES:
            raise ValueError("changed APS 92 energy zero")
        for key, e0 in edges.items():
            target, _ = aps.reduce_scan(reducer, e, mu, e0)
            if sid == 92:
                np.testing.assert_allclose(
                    target, transfer.independent(e, mu, e0)[0], atol=1e-9, rtol=0
                )
            cases[f"aps{sid}_{key}"] = target
    return cases


def read(name, shape):
    filename, _, sha = transfer.TABLES[name]
    path = D / filename
    if foil.sha256(path) != sha:
        raise ValueError("frozen Cu prediction changed")
    a = np.loadtxt(path, delimiter=",", skiprows=1).reshape(10, 61, shape)
    np.testing.assert_array_equal(
        a[:, :, 0], np.broadcast_to(series.T[:, None], (10, 61))
    )
    np.testing.assert_array_equal(a[:, :, 1], np.broadcast_to(foil.GRID, (10, 61)))
    return a


def score(chi, target):
    s = report.scores(chi, target)
    high = foil.GRID >= 7
    s["high_pearson_r"] = float(
        np.corrcoef((chi * foil.GRID**2)[high], target[high])[0, 1]
    )
    return s


def evaluate(curves, *, amplitude_cases):
    """Every model and temperature is compared on the same two grids."""
    models = dict(
        baseline=read("atomx", 8)[:, :, 6], feff=read("feff", 5)[:, :, 4], **curves
    )
    cases = targets()
    scores = {}
    checks = {}
    for case, target in cases.items():
        if case == "cooling":
            rows = {key: x[0] - x[-1] for key, x in models.items()}
        else:
            j = -1 if case.startswith("aps") else list(series.T).index(int(case))
            rows = {key: x[j] for key, x in models.items()}
        values = {key: score(z, target) for key, z in rows.items()}
        scores[case] = values
        a, b = values["candidate"], values["baseline"]
        check = {k: a[k] <= b[k] for k in ("R", "high_R")}
        if case in amplitude_cases:
            check["high_amplitude"] = abs(a["high_amplitude"] - 1) < abs(
                b["high_amplitude"] - 1
            )
        checks[case] = check
    return dict(
        scores=scores,
        checks=checks,
        passed=all(all(row.values()) for row in checks.values()),
        sources={
            p.name: foil.sha256(p)
            for p in [
                Path(__file__),
                *(Path(m.__file__) for m in (report, series, aps, transfer, foil)),
            ]
        },
        inputs={
            **dict(zip(series.MEMBERS, series.DIGESTS, strict=True)),
            **{k: aps.SHA256[k] for k in (aps.XDI, aps.REDUCER)},
            transfer.XDI.name: transfer.XDI_SHA,
            **{p: h for p, _, h in [transfer.TABLES[k] for k in ("atomx", "feff")]},
        },
    )
