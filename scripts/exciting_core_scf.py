"""ABACUS outer fixed point for an isolated band manifold (Cu or Ni 3p).

Keep a prescribed spin-averaged 3p population. Recompute all metallic
valence occupations at their common chemical potential after every SCF.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

from atomx.embedding.band_optics import read_eig_occ

CU = Path(__file__).resolve().parents[1] / "docs/exciting_2026_12_30/cu"
NI = CU.parent / "nio"
RY_EV = 13.605698  # source_base/constants.h in both ABACUS builds


def cu_mesh():
    """Unfold 2^3 supercell k-points, retaining all 32 translations."""
    a = (1 - np.eye(3)) / 2
    grid = np.indices((8, 8, 8)).reshape(3, -1).T
    k = np.unique((grid @ a / 4) % 1, axis=0)
    _, count = np.unique((k @ np.linalg.inv(a) * 2) % 1, axis=0, return_counts=True)
    np.testing.assert_array_equal(count, [32] * 8)
    return k


def update(energy, weights, sigma, holes, nelec):
    """Per-band occupations before weighting. First four bands are 3s,3p."""
    if not (
        0 <= holes <= 6
        and sigma > 0
        and np.all(weights > 0)
        and abs(weights.sum() - 1) < 1e-10
    ):
        raise ValueError("invalid population, width or mesh")
    if (
        energy[:, 0].max() >= energy[:, 1:4].min()
        or energy[:, 1:4].max() >= energy[:, 4:].min()
    ):
        raise ValueError("3p manifold not isolated")

    def distribution(mu):
        f = erfc((energy - mu) / sigma)
        f[:, 0] = 2
        f[:, 1:4] = 2 - holes / 3
        return f

    mu = brentq(
        lambda x: weights @ distribution(x).sum(axis=1) - nelec,
        energy.min(),
        energy.max(),
        xtol=1e-13,
    )
    return distribution(mu), mu


def run(args):
    cu = args.material == "cu"
    template = CU if cu else NI
    out = "OUT.ABACUS" if cu else "OUT.NiO_PM"
    binary = Path(
        "/data/code/abacus-develop/build-latest/abacus_basic_para"
        if cu
        else "/data/code/abacus-v3.11.0-beta15/build/abacus_std_para"
    )
    hole, nelec, width = (1 / 32, 19 - 1 / 32, 0.02) if cu else (1.0, 24.0, 0.01)
    sigma = width * RY_EV
    files = ["INPUT", "STRU"]
    if cu:
        files.append("Cu-sp-high.UPF")
    else:
        files.append("KPT")
    root = args.work.resolve()
    root.mkdir(exist_ok=True, parents=True)
    base = root / "ground"
    if any(root.iterdir()):
        raise ValueError("use a fresh work directory")
    base.mkdir()
    for name in files:
        src = Path("/data/runs/abacus_cu_ch") if name.endswith("UPF") else template
        shutil.copy(src / name, base / name)
    if cu:
        k = cu_mesh()
        (base / "KPT").write_text(
            "K_POINTS\n256\nDirect\n"
            + "\n".join(" ".join(map(str, row)) + " 0.00390625" for row in k)
            + "\n"
        )
        files.append("KPT")

    def solve(folder):
        log = folder / out / "running_scf.log"
        if not log.exists():
            with (folder / "run.log").open("w") as f:
                subprocess.run(
                    [str(binary)],
                    cwd=folder,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=360,
                )
        if "#SCF IS CONVERGED#" not in log.read_text():
            raise ValueError(f"SCF failed: {log}")
        return read_eig_occ(folder / out / "eig_occ.txt")

    energies, occ = solve(base)
    wk = occ[:, 0] / 2
    target, mu = update(energies, wk, sigma, hole, nelec)
    history = []
    records = []
    for i in range(20):
        folder = root / f"hole{i:02d}"
        occ_text = " ".join(f"{x:.16g}" for x in (target * wk[:, None]).ravel())
        inp = (
            base / "INPUT"
        ).read_text() + f"\nnelec {nelec}\nocp 1\nocp_set {occ_text}\n"
        if not folder.exists():
            folder.mkdir()
            for name in files:
                if name != "INPUT":
                    shutil.copy(base / name, folder / name)
            (folder / "INPUT").write_text(inp)
        if (folder / "INPUT").read_text() != inp:
            raise ValueError("mismatched cached input")
        energy, actual = solve(folder)
        if (folder / out / "KPT.info").read_bytes() != (
            base / out / "KPT.info"
        ).read_bytes():
            raise ValueError("k identity changed")
        np.testing.assert_allclose(actual / wk[:, None], target, atol=1e-10, rtol=0)
        np.testing.assert_allclose(actual.sum(), nelec, atol=1e-10, rtol=0)
        new, mu = update(energy, wk, sigma, hole, nelec)
        res = new - target
        records.append(
            dict(
                step=i,
                mu_eV=mu,
                occupation_residual=float(abs(res).max()),
                electrons=float(actual.sum()),
                holes=float(6 - actual[:, 1:4].sum()),
            )
        )
        print(records[-1], flush=True)
        if abs(res).max() < 1e-6:
            paths = [Path(__file__), binary]
            if not cu:
                for row in (base / "STRU").read_text().splitlines():
                    if row.strip().endswith((".orb", ".upf")):
                        paths.append(
                            Path("/home/zzhang/code/abacus-develop/tests/PP_ORB")
                            / row.split()[-1]
                        )
            for dr in (base, *(root / f"hole{j:02d}" for j in range(i + 1))):
                paths.extend(dr / f for f in files)
                paths.extend(
                    dr / out / f for f in ["eig_occ.txt", "KPT.info", "running_scf.log"]
                )
                paths.extend([dr / "run.log"])
                paths.extend((dr / out).glob("wfk*dat" if cu else "*csr"))
            report = dict(
                final=folder.name,
                history=records,
                sha256={
                    str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths
                },
            )
            (root / "summary.json").write_text(json.dumps(report, indent=2))
            return
        # Minimum residual combination in a short history. Keep populations
        # in [0,2] by mixing positive distributions if extrapolation fails.
        history = (history + [(new, res)])[-5:]
        x = np.array([r.ravel() for _, r in history]).T
        c = np.linalg.lstsq(x[:, :-1] - x[:, [-1]], -x[:, -1], rcond=1e-10)[0]
        candidate = new + sum(
            a * (y - new) for a, (y, _) in zip(c, history[:-1], strict=True)
        )
        target = candidate if candidate.min() >= 0 and candidate.max() <= 2 else new
    raise RuntimeError("metal occupations did not converge")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("material", choices=["cu", "nio"])
    p.add_argument("work", type=Path)
    run(p.parse_args())
