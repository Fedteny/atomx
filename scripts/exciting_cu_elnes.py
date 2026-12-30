"""Constrained Cu host -> unpolarized 2p XAS and finite-q dynamic structure factor."""

import argparse
import hashlib
import inspect
import json
import re
from pathlib import Path

import numpy as np

from atomx.embedding.band_optics import EV_PER_HA, read_eig_occ, read_wavefunc, signed_g
from atomx.embedding.core_elnes import CoreP
from atomx.methods.dirac_fock import DFSolver
from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays
from scripts.fp_xas_crosscheck_kyushu import score_against
from scripts.fp_xas_experiment_features_ext import CU_ZIP, WINDOWS, extract, read_cu_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    info = json.loads((args.work / "summary.json").read_text())
    for f, digest in info["sha256"].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise ValueError(f"snapshot changed: {f}")
    run = args.work / info["final"]
    out = run / "OUT.ABACUS"
    fft = np.array(
        re.search(
            r"UNIFORM GRID DIM\s*:\s*(\d+)\s*\*\s*(\d+)\s*\*\s*(\d+)",
            (run / "run.log").read_text(),
        ).groups(),
        int,
    )
    eig, occ = read_eig_occ(out / "eig_occ.txt")
    ks = np.loadtxt(out / "KPT.info", skiprows=3, max_rows=len(eig), usecols=(1, 2, 3))
    mu = info["history"][-1]["mu_eV"]
    if (
        abs(occ.sum() - 18.96875) > 1e-9
        or info["history"][-1]["occupation_residual"] >= 1e-6
    ):
        raise ValueError("unconverged Cu")
    solver = DFSolver.from_configuration(
        29, "1s2 2s2 2p6 3s2 3p6 3d10 4s1", ns=100, ks=7, r_max=50, nuclear="point"
    )
    res = solver.solve(tol=1e-8, max_iter=300, mode="orbital")
    if not res.converged:
        raise ValueError("Cu atomic DF failed")
    split = (
        abs(res.orbital_energies["2p1/2"] - res.orbital_energies["2p3/2"]) * EV_PER_HA
    )
    print("DF splitting eV", split)
    r, wt = workspace_arrays(solver.bsp_data)
    qgrid = np.array([0.0, 0.001, 0.25, 1.0, 2.0, 4.0, 8.0])
    # 0 denotes dipole, positive q denotes raw S(q,w).
    weights = np.zeros((2, len(qgrid), *eig.shape))
    for edge, kap in enumerate((-2, 1)):
        p, _ = eval_orbital_pair(
            *res.orbitals_by_subshell()[(2, kap)][:2], solver.bsp_data
        )
        core = CoreP(r.ravel(), wt.ravel(), p.ravel(), 18)
        for i in range(len(eig)):
            wf = read_wavefunc(out / f"wfk{i + 1}_pw.dat")
            _, g = signed_g(wf["gidx"], fft, wf["rec"], wf["tpiba"])
            gk = g + wf["k"] * wf["tpiba"]
            vol = (2 * np.pi) ** 3 / abs(np.linalg.det(wf["rec"] * wf["tpiba"]))
            c = wf["bands"]
            if wf["ikstot"] != i or wf["nkstot"] != len(eig):
                raise ValueError("inconsistent wavefunction index")
            np.testing.assert_allclose(
                wf["k"] @ np.linalg.inv(wf["rec"]), ks[i], rtol=0, atol=1e-8
            )
            np.testing.assert_allclose(
                c @ c.conj().T, np.eye(len(c)), rtol=0, atol=1e-9
            )
            # Trace over spin of P_j is (2j+1)/3 times orbital identity.
            # occ already counts both spins with k weights.
            hole = wf["wk"] - occ[i]
            hole[:4] = 0
            if np.min(hole) < -1e-10 or abs(wf["wk"] - occ[i, 0]) > 1e-10:
                raise ValueError("inconsistent k-weight")
            pref = hole * (2 - edge) / 3
            weights[edge, 0, i] = (
                pref * np.sum(abs(core.dipole(c, gk, vol)) ** 2, axis=(1, 2)) / 3
            )
            for n, q in enumerate(qgrid[1:], 1):
                for axis in np.vstack((np.eye(3), -np.eye(3))):
                    m = core.vertex(c, gk, vol, q * axis)
                    weights[edge, n, i] += pref * np.sum(abs(m) ** 2, axis=1) / 6
    data = cu_spectra(qgrid, weights, np.stack([eig - mu, eig - mu]), split)
    data["mu"] = mu
    save(args, data, [DFSolver, read_wavefunc, eval_orbital_pair])


def cu_spectra(qgrid, weights, delta, split):
    """Same broadening and experimental score for PW and LAPW inputs."""
    limit = np.linalg.norm(
        weights[:, 1] / qgrid[1] ** 2 - weights[:, 0]
    ) / np.linalg.norm(weights[:, 0])
    print("relative q->0 error", limit)
    if limit > 1e-5:
        raise ValueError("dipole limit")
    x, y = read_cu_csv("Cu metal")
    window = WINDOWS["Cu metal"]
    scan = extract(x, y, window, label="Cu metal", source="zenodo cu_xas")
    # Fixed edge anchor, not an absolute binding-energy prediction.
    grid = np.arange(-10, 95, 0.02)
    data = dict(
        q=qgrid, grid=grid, weights=weights, delta=delta, split=split, limit=limit
    )
    for widths in ((0.2, 0.2), (0.5, 3.5)):
        spec = np.zeros((len(qgrid), len(grid)))
        for edge, width in enumerate(widths):
            centers = (delta[edge] + edge * split).ravel()
            shape = np.exp(
                -0.5 * ((grid[None, :] - centers[:, None]) / (width / 2.3548)) ** 2
            )
            shape /= np.sqrt(2 * np.pi) * (width / 2.3548)
            spec += weights[edge].reshape(len(qgrid), -1) @ shape
        score = score_against(
            np.array(scan["energy_eV"]),
            np.array(scan["mu"]),
            grid + 932.7,
            spec[0],
            window,
        )
        score.pop("_curves")
        data["metrics_" + str(widths[0])] = json.dumps(score)
        print(widths, score)
        data["spectrum_" + str(widths[0])] = spec
    return data


def save(args, data, sources):
    paths = [args.work / "summary.json", Path(__file__), CU_ZIP]
    paths.extend(
        Path(inspect.getfile(item))
        for item in [
            CoreP,
            *sources,
            score_against,
            extract,
        ]
    )
    data["sha256"] = json.dumps(
        {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    )
    np.savez(args.output, **data)


if __name__ == "__main__":
    main()
