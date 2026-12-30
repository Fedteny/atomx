"""All-electron Cu ELNES with ground-state 2p and separate L3/L2 final states."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

from atomx.embedding.band_optics import EV_PER_HA
from atomx.embedding.core_elnes import partial_wave_vertices
from scripts.exciting_cu_elnes import cu_spectra, save


def read_wave(path, i):
    with (path / f"ax_cu_{i:04d}").open("rb") as f:
        ik, nb, nlm, nr = np.fromfile(f, "<i4", 4)
        if (ik, nb, nlm, nr) != (i, 29, 81, 350):
            raise ValueError("unexpected Cu wavefunction record")
        k = np.fromfile(f, "<f8", 3)
        wk = np.fromfile(f, "<f8", 1)[0]
        e = np.fromfile(f, "<f8", nb)
        r = np.fromfile(f, "<f8", nr)
        core = np.fromfile(f, "<f8", 4 * nr).reshape(2, 2, nr)
        wave = np.fromfile(f, "<c16").reshape(nb, nr, nlm)
    return k, wk, e, r, core, wave


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summary = json.loads((args.work / "summary.json").read_text())
    for f, digest in summary["sha256"].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise ValueError(f"snapshot changed: {f}")
    _, _, _, r, core, _ = read_wave(args.work / "ground", 1)
    np.testing.assert_allclose(simpson(core**2, x=r).sum(axis=1), 1, rtol=0, atol=1e-6)
    levels = summary["ground"]["EF_minus_core_eV"]
    split = levels["1"] - levels["2"]
    q = np.array([0.0, 0.001, 0.25, 1.0, 2.0, 4.0, 8.0])
    axes = np.vstack([np.eye(3), -np.eye(3)])
    weights = np.empty((2, len(q), 29, 29))
    delta = np.empty((2, 29, 29))
    for j, edge in enumerate(("L3", "L2")):
        dr = args.work / edge
        op = partial_wave_vertices(r, core[1 - j, 0], 8, axes, q).reshape(
            -1, len(r) * 81
        )
        points = ET.parse(dr / "eigval.xml").findall("kpt")
        if len(points) != 29:
            raise ValueError("unexpected k mesh")
        nelec = total = 0
        for i, point in enumerate(points):
            k, wk, e, r1, _, wave = read_wave(dr, i + 1)
            np.testing.assert_array_equal(r, r1)
            np.testing.assert_allclose(
                k, np.fromstring(point.get("vkl"), sep=" "), atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                e, [float(x.get("eigenvalue")) for x in point], atol=1e-10, rtol=0
            )
            occ = np.array([float(x.get("occupancy")) for x in point])
            nelec += wk * occ.sum()
            total += wk
            # Spin trace of a filled j shell, times the vacancy per spin.
            pref = wk * (2 - occ) * (2 - j) / 3
            amp = (op @ wave.reshape(len(e), -1).T).reshape(len(q), 6, 3, len(e))
            weights[j, :, i] = pref * (abs(amp) ** 2).sum(axis=2).mean(axis=1)
            delta[j, i] = (e - summary[edge]["fermi_Ha"]) * EV_PER_HA
        np.testing.assert_allclose([total, nelec], [1.0, 17.0], atol=1e-7, rtol=0)
        del op
    data = cu_spectra(q, weights, delta, split)
    save(args, data, [read_wave])


if __name__ == "__main__":
    main()
