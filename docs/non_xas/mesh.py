"""Repeat the cubic optical comparison as a function of k-space sampling."""

import argparse
import json
from pathlib import Path

import numpy as np

from docs.non_xas import optics as op

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "mesh.npz"
SIZES = (4, 8, 12)


def export(root, archive, abacus, exciting):
    """Freeze only computed oscillator weights and interpolated comparisons."""
    data = dict(np.load(op.ARCHIVE, allow_pickle=False))
    model = json.loads(str(data["sources"]))
    x = op.coordinates(data["nk"])
    stored = {}
    raw = {"abacus": op.digest(abacus), "exciting": op.digest(exciting)}
    for n in SIZES:
        run = root / f"ex{n}"
        if (
            f'ngridk="{n} {n} {n}"' not in (run / "input.xml").read_text()
            or "Convergence targets achieved" not in (run / "INFO.OUT").read_text()
        ):
            raise ValueError("unexpected external model or convergence")
        for filename in ("input.xml", "Si.xml", "EPSILON_33.OUT"):
            raw[f"ex{n}/{filename}"] = op.digest(run / filename)
        w, r, i = np.loadtxt(run / "EPSILON_33.OUT", skiprows=1).T
        np.testing.assert_allclose(w, data["omega"], atol=1e-10, rtol=0)
        stored[f"ex{n}"] = np.interp(x, w, r + 1j * i)
        if n > 4:
            vol, de, s, files, _ = op.inputs(root, 100, mesh=n)
            if vol != data["volume"] or any(
                files[f"ab{n}/{key}"] != model[f"si_pw/{key}"]
                for key in ("Si.UPF", "STRU", "INPUT")
            ):
                raise ValueError("ABACUS physical inputs changed")
            raw.update(files)
            stored[f"de{n}"] = de
            stored[f"s{n}"] = s.mean(axis=1)
    np.savez_compressed(archive, **stored, sources=json.dumps(raw, sort_keys=True))


def report(archive=ARCHIVE):
    data = dict(np.load(op.ARCHIVE, allow_pickle=False))
    mesh = dict(np.load(archive, allow_pickle=False))
    nk = data["nk"]
    x = op.coordinates(nk)
    exp = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    w = data["omega"]
    if w[0] != 0 or np.any(np.diff(w) <= 0) or x.min() < w[0] or x.max() > w[-1]:
        raise ValueError("unexpected optical grid or extrapolation")
    scores = {}
    for n in SIZES:
        de = data["de100"] if n == 4 else mesh[f"de{n}"]
        s = data["weights100"].mean(axis=1) if n == 4 else mesh[f"s{n}"]
        eps = op.check(de, s, w, float(data["volume"]))
        scores[str(n)] = dict(
            transitions=len(de),
            atomx=op.score(np.interp(x, w, eps), exp),
            exciting=op.score(mesh[f"ex{n}"], exp),
        )
    metrics = [(a, k) for a in ("real", "imag") for k in ("R", "MAE")]
    stable = {
        name: bool(
            all(
                abs(scores["12"][name][a][k] / scores["8"][name][a][k] - 1) < 0.05
                for a, k in metrics
            )
        )
        for name in ("atomx", "exciting")
    }
    beats = all(
        scores[str(n)]["atomx"][a][k] < scores[str(n)]["exciting"][a][k]
        for a, k in metrics
        for n in (8, 12)
    )
    return dict(
        sources={
            p.name: op.digest(p)
            for p in (
                Path(__file__),
                Path(op.__file__),
                Path(op.bo.__file__),
                op.ARCHIVE,
            )
        },
        mesh_sha256=op.digest(archive),
        raw=json.loads(str(mesh["sources"])),
        runs=scores,
        stable=stable,
        beats_exciting=beats,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--export", type=Path, nargs=3, metavar=("ROOT", "ABACUS", "EXCITING")
    )
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    if a.export:
        root, abacus, exciting = a.export
        export(root, a.archive, abacus, exciting)
    result = report(a.archive)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["runs"], result["stable"], result["beats_exciting"])
