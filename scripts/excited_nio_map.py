"""Energy-resolved NiO absorption and KH maps from the phase-2 SCF pair.

Energies are in eV. absolute_eV denotes omega + E_g in the model's energy
zero, not a calibrated photon energy. Compare the unnormalized KH histograms.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import eye
from scipy.special import erfc

from atomx.embedding import abacus_hr as hr
from atomx.embedding.charge_transfer_multiplet import (
    BlockParameters,
    cubic_crystal_field,
)
from atomx.embedding.cluster_band_rixs import (
    channel_response,
    core_dipole_source,
    ct_spectator_inputs,
)
from scripts import exciting_nio_scattering as phase2
from scripts.exciting_core_scf import RY_EV

ANCHOR = -123.5
GAMMA = 2.0
DETUNING = np.arange(-4.0, 12.1, 2.0)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _host(work, reference):
    """Rebuild band projectors, checking the phase-2 basis, energy and potential."""
    ks = hr.kmesh(8)
    np.testing.assert_array_equal(ks, reference["k"])
    h, hc = phase2.load_pair(work, ks)
    en, bands = np.linalg.eigh(h)
    eps = en - reference["mu"]
    ground = work / "ground"
    config = {
        fields[0]: fields[1]
        for line in (ground / "INPUT").read_text().splitlines()
        if len(fields := line.split()) >= 2
    }
    layout = hr.parse_layout(ground / "STRU", Path(config["orbital_dir"]))
    holes = 0.5 * erfc(-eps / (float(config["smearing_sigma"]) * RY_EV))
    np.testing.assert_allclose(eps.ravel(), reference["eps"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(holes, reference["holes"], atol=1e-10, rtol=0)
    oxygen = np.eye(en.shape[1])[
        :,
        [i for i, (a, _, ell, _, _) in enumerate(layout.labels) if a == 1 and ell == 1],
    ]
    cluster = [((0, 0, 0), reference["ni"])]
    cluster.extend((cell, oxygen) for cell in reference["cells"])
    v, p, offset = hr.projected_core_difference(h, hc, ks, cluster, reference_band=4)
    groups = np.repeat(np.arange(len(cluster)), [b.shape[1] for _, b in cluster])
    onsite = v * (groups[:, None] == groups)
    for x, name in [(v, "potential"), (onsite, "onsite_matrix"), (offset, "shift")]:
        np.testing.assert_allclose(x, reference[name], atol=1e-10, rtol=0)
    u = bands.conj().transpose(0, 2, 1) @ p
    u *= np.sqrt(holes[..., None] / len(ks))
    cases = [
        ("free", 0, v),
        ("born", 1, v),
        ("onsite", None, onsite),
        ("full", None, v),
    ]
    return eps.ravel(), u.reshape(-1, v.shape[0]), cases


def _sources(n_channels, reference):
    """Reconstruct d8, keeping both spins for all three ground states."""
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
    np.testing.assert_allclose(reference["omega"] + inp.e_g, ANCHOR, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        inp.evals_f - inp.e_g, np.tile(reference["dd"], 3), atol=1e-10, rtol=0
    )
    grounds = sec["evecs_g"][:, sec["evals_g"] - inp.e_g < 1e-9].T
    if len(grounds) != 3:
        raise ValueError("expected the complete d8 ground triplet")
    c = np.zeros((2 * len(grounds), n_channels, len(inp.evals_c)), complex)
    for i, ground in enumerate(grounds):
        for spin in (0, 1):
            c[2 * i + spin, :5] = core_dipole_source(
                inp, dict(sec, g=ground), np.eye(5), 0, spin
            )
    return inp, c, len(grounds)


def _loss_bins(eps, dd, edges):
    """Cache exact histogram indices, including a closed upper endpoint."""
    energy = (eps[:, None] + dd).ravel()
    if not (
        np.all(np.diff(edges) > 0)
        and np.all((energy >= edges[0]) & (energy <= edges[-1]))
    ):
        raise ValueError("loss bins must cover every final energy")
    return np.minimum(np.searchsorted(edges, energy, side="right") - 1, len(edges) - 2)


def response_row(inp, absolute, eps, c, gamma, u, cases, n_ground, bins, n_bins):
    """One row per case. Average degenerate grounds and sum orthogonal spins.

    The identity readout exposes psi without squaring across intermediate
    poles. Its norm tests -Im <s|G|s> = gamma ||G s||² independently
    of the physical emission contraction. The first Born amplitude need
    not satisfy the exact norm identity.
    """
    n = len(inp.evals_c)
    readout = replace(inp, dip2_fm=eye(n, format="csr"), evals_f=inp.evals_c)
    labels = {name: j for j, (name, _, _) in enumerate(cases)}
    absorption = np.zeros(len(cases))
    norm = np.zeros_like(absorption)
    kh = np.zeros((len(cases), n_bins))
    totals = np.zeros_like(absorption)
    for name, _, xas, psi in channel_response(
        readout, absolute - inp.e_g, eps, c, gamma, u, cases
    ):
        j = labels[name]
        norm_xas = gamma * np.vdot(psi, psi).real / np.pi
        if cases[j][1] != 1:
            np.testing.assert_allclose(xas, norm_xas, atol=0, rtol=1e-10)
        absorption[j] += xas
        norm[j] += norm_xas
        amps = psi @ inp.dip2_fm.T
        # Same d7 multiplets repeated in blocks, one per outgoing polarization.
        weights = (abs(amps.reshape(len(eps), 3, -1)) ** 2).sum(axis=1).ravel()
        kh[j] += np.bincount(bins, weights, minlength=n_bins)
        totals[j] += weights.sum()
        del amps, psi, weights
    np.testing.assert_allclose(kh.sum(axis=-1), totals, atol=0, rtol=1e-10)
    return absorption / n_ground, norm / n_ground, kh / n_ground


def _check_anchor(reference, cases, xas, hist):
    for j, (name, _, _) in enumerate(cases):
        np.testing.assert_allclose(xas[j], reference[name + "_xas"], rtol=1e-10, atol=0)
        old = reference[name + "_hist"]
        if not np.abs(hist[j] - old).sum() <= 1e-10 * old.sum():
            raise ValueError(f"{name} KH row does not reproduce phase 2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.reference) as reference:
        sources = json.loads(reference["sha256"].item())
        needed = [phase2.__file__, args.work / "summary.json"]
        if any(str(Path(p).resolve()) not in sources for p in needed):
            raise ValueError(
                "phase 2 reference does not identify this SCF pair and driver"
            )
        for path, digest in sources.items():
            if _digest(path) != digest:
                raise ValueError(f"phase 2 dependency changed: {path}")
        for path in (
            Path(__file__),
            args.reference,
            Path(hr.__file__).with_name("band_optics.py"),
        ):
            sources[str(path.resolve())] = _digest(path)
        eps, u, cases = _host(args.work, reference)
        inp, c, n_ground = _sources(u.shape[1], reference)
        edges = reference["edges"]
        bins = _loss_bins(eps, reference["dd"], edges)
        print("U, sources, emission", u.shape, c.shape, inp.dip2_fm.shape, flush=True)
        rows = {}
        for detuning in sorted(DETUNING, key=abs):
            xas, norm, kh = response_row(
                inp,
                ANCHOR + detuning,
                eps,
                c,
                GAMMA,
                u,
                cases,
                n_ground,
                bins,
                len(edges) - 1,
            )
            if detuning == 0:
                _check_anchor(reference, cases, xas, kh)
            l1 = np.abs(kh - kh[-1]).sum(axis=1) / kh[-1].sum()
            print(
                "detuning",
                detuning,
                "xas",
                xas,
                "KH",
                kh.sum(axis=1),
                "L1",
                l1,
                "norm error",
                (norm - xas) / norm,
                flush=True,
            )
            rows[detuning] = (xas, norm, kh, l1)
    xas, norm, kh, l1 = (
        np.stack([rows[d][i] for d in DETUNING], axis=1) for i in range(4)
    )
    np.savez_compressed(
        args.output,
        labels=[case[0] for case in cases],
        absolute_eV=ANCHOR + DETUNING,
        omega_eV=ANCHOR + DETUNING - inp.e_g,
        detuning_eV=DETUNING,
        gamma_eV=GAMMA,
        edges=edges,
        xas=xas,
        norm_xas=norm,
        kh=kh,
        l1_vs_full=l1,
        sha256=json.dumps(sources, sort_keys=True),
    )


if __name__ == "__main__":
    main()
