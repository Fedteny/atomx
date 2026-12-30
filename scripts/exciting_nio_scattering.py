"""NiO spectator sensitivity at fixed incoming energy. Constrained SCF potential in eV."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

from atomx.embedding import abacus_hr as hr
from atomx.embedding.band_optics import read_eig_occ
from atomx.embedding.charge_transfer_multiplet import (
    BlockParameters,
    cubic_crystal_field,
)
from atomx.embedding.cluster_band_rixs import (
    channel_response,
    core_dipole_source,
    ct_spectator_inputs,
)
from scripts.exciting_core_scf import NI, RY_EV


def load_pair(work, ks):
    info = json.loads((work / "summary.json").read_text())
    if (
        info["history"][-1]["occupation_residual"] >= 1e-6
        or abs(info["history"][-1]["holes"] - 1) > 1e-9
    ):
        raise ValueError("expected converged full Ni 3p hole")
    for f, digest in info["sha256"].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise ValueError(f"snapshot changed: {f}")
    snapshots = []
    for name in ("ground", info["final"]):
        run = work / name
        for fname in ("KPT", "STRU"):
            if (run / fname).read_bytes() != (NI / fname).read_bytes():
                raise ValueError("requires the registered NiO rocksalt cell and k mesh")
        if (run / "INPUT").read_text().split("\nnelec")[0].strip() != (
            NI / "INPUT"
        ).read_text().strip():
            raise ValueError("inconsistent basis or host physics")
        out = run / "OUT.NiO_PM"
        hp, sp = hr.hr_sr_paths(out)
        overlap = hr.read_csr(sp)
        if not snapshots:
            metric = overlap
        elif (
            max(
                np.max(abs(overlap.get(k, 0) - metric.get(k, 0)))
                for k in set(metric) | set(overlap)
            )
            > 1e-10
        ):
            raise ValueError("inconsistent overlap")
        h = hr.lowdin_hk(hr.read_csr(hp), overlap, ks)[0] * (RY_EV / hr.RY_EV)
        e, _ = read_eig_occ(out / "eig_occ.txt")
        k = np.loadtxt(out / "KPT.info", skiprows=3, max_rows=len(e), usecols=(1, 2, 3))
        idx = np.ravel_multi_index(np.rint(k * 8).astype(int).T % 8, (8, 8, 8))
        residual = abs(np.linalg.eigvalsh(h[idx]) - e).max()
        print(name, "max CSR error (eV)", residual, flush=True)
        if residual > 1e-3:
            raise ValueError("CSR failed to reproduce bands")
        snapshots.append(h)
    return snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.work / "ground"
    config = {
        row[0]: row[1]
        for line in (run / "INPUT").read_text().splitlines()
        if len(row := line.split()) >= 2
    }
    layout = hr.parse_layout(run / "STRU", Path(config["orbital_dir"]))
    log = run / "OUT.NiO_PM/running_scf.log"
    ks = hr.kmesh(8)
    h, hc = load_pair(args.work, ks)
    en, bands = np.linalg.eigh(h)
    # Same Gaussian smearing as both PM snapshots, no hard band cut at EF.
    width = float(config["smearing_sigma"]) * RY_EV

    def occupation(mu):
        return 0.5 * erfc((en - mu) / width)

    mu = brentq(lambda x: occupation(x).sum() / len(ks) - 12, en.min(), en.max())
    reported_mu = float(log.read_text().split("#FERMI ENERGY#")[-1].split()[0])
    np.testing.assert_allclose(mu, reported_mu, atol=1e-4, rtol=0)
    rho = np.einsum(
        "kin,kn,kjn->ij", bands, occupation(mu), bands.conj(), optimize=True
    ) / len(ks)
    ni, _, _ = hr.natural_d_from_density(rho, layout, 0)
    holes = 0.5 * erfc((mu - en) / width)
    # All O p zetas at all six nearest neighbours in the Lowdin basis.
    oxygen = np.eye(len(ni))[
        :,
        [
            i
            for i, (atom, _, l, _, _) in enumerate(layout.labels)
            if atom == 1 and l == 1
        ],
    ]
    cells = np.array(
        [
            r
            for r in itertools.product((-1, 0, 1), repeat=3)
            if np.linalg.norm((np.array(r) + 0.5) @ ((1 - np.eye(3)) / 2)) == 0.5
        ]
    )
    if len(cells) != 6:
        raise ValueError("incomplete oxygen shell")
    cluster = [((0, 0, 0), ni), *((r, oxygen) for r in cells)]
    potential, sites, shift = hr.projected_core_difference(
        h, hc, ks, cluster, reference_band=4
    )
    groups = np.repeat(np.arange(len(cluster)), [w.shape[1] for _, w in cluster])
    onsite = potential * (groups[:, None] == groups)
    print(
        "O2s alignment, norm, offsite norm (eV)",
        shift,
        np.linalg.norm(potential),
        np.linalg.norm(potential - onsite),
        flush=True,
    )
    u = (bands.conj().transpose(0, 2, 1) @ sites).reshape(-1, sites.shape[2]) / np.sqrt(
        len(ks)
    )
    u *= np.sqrt(holes.ravel()[:, None])
    eps = (en - mu).ravel()
    print(
        "states,channels",
        u.shape,
        "indirect gap",
        en[:, 12].min() - en[:, 11].max(),
        "mu",
        mu,
    )

    params = dict(
        h_d=cubic_crystal_field(1.2), F0dd=0.0, F2dd=10.0, F4dd=6.0, zeta_d=0.1
    )
    core = BlockParameters(
        **params,
        pd={"F0pd": 6.0, "F2pd": 3.0, "G1pd": 2.0, "G3pd": 1.0},
        eps_p=-67.0,
        zeta_p=8.0,
    )
    inp, sec = ct_spectator_inputs(8, BlockParameters(**params), core)
    # Hold the same absolute denominator as the earlier -123.5 eV R5 demo.
    omega = -123.5 - inp.e_g
    dd = sec["evals_f"] - inp.e_g
    data = dict(k=ks, eps=eps, dd=dd, omega=omega, mu=mu, holes=holes)
    data.update(
        potential=potential, onsite_matrix=onsite, cells=cells, ni=ni, shift=shift
    )
    cases = [
        ("free", 0, potential),
        ("born", 1, potential),
        ("onsite", None, onsite),
        ("full", None, potential),
    ]
    edges = np.arange(
        np.floor(eps.min() + dd.min()), np.ceil(eps.max() + dd.max()) + 0.05, 0.05
    )
    data["edges"] = edges
    grounds = sec["evecs_g"][:, sec["evals_g"] - inp.e_g < 1e-9].T
    print("ground multiplicity", len(grounds))
    coefficients = np.zeros(
        (len(grounds) * 2, len(potential), len(inp.evals_c)), complex
    )
    for i, ground in enumerate(grounds):
        for spin in (0, 1):
            coefficients[2 * i + spin, :5] = core_dipole_source(
                inp, dict(sec, g=ground), np.eye(5), 0, spin
            )
    for label, _, xas, amps in channel_response(
        inp, omega, eps, coefficients, 2.0, u, cases
    ):
        wt = (abs(amps.reshape(len(eps), 3, len(dd))) ** 2).sum(axis=1)
        data[label] = data.get(label, 0) + wt / len(grounds)
        data[label + "_xas"] = data.get(label + "_xas", 0) + xas / len(grounds)
        del amps
    for label, _, _ in cases:
        wt = data[label]
        hist = np.histogram(
            (eps[:, None] + dd).ravel(), bins=edges, weights=wt.ravel()
        )[0]
        np.testing.assert_allclose(hist.sum(), wt.sum(), rtol=1e-10, atol=0)
        data[label + "_hist"] = hist
        print(
            label,
            "absorption",
            data[label + "_xas"],
            "total KH",
            wt.sum(),
            "peak bin",
            edges[hist.argmax()],
        )
    for label in ("born", "onsite", "free"):
        print(
            label,
            "relative L1 loss histogram difference vs full",
            abs(data[label + "_hist"] - data["full_hist"]).sum() / data["full"].sum(),
        )
    paths = [Path(__file__), args.work / "summary.json"]
    paths += [
        Path(hr.__file__).parent / f
        for f in [
            "abacus_hr.py",
            "abacus_cf.py",
            "cluster_band_rixs.py",
            "charge_transfer_multiplet.py",
        ]
    ]
    data["sha256"] = json.dumps(
        {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        sort_keys=True,
    )
    np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()
