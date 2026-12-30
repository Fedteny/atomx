"""Exact orientational average of the frozen scalar Cu LAPW core vertices."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from atomx.embedding import core_elnes, elnes_aperture
from scripts import excited_cu_transport as cu
from scripts import exciting_cu_lapw_elnes as lapw
from scripts.excited_cu_score import sha256


def run(work, archive, output):
    summary = json.loads((work / "summary.json").read_text())
    for name, digest in summary["sha256"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"wrong source {name}")
    verified = {Path(p).resolve() for p in summary["sha256"]}
    required = [work / "ground" / "ax_cu_0001"]
    for edge in ("L3", "L2"):
        required.append(work / edge / "eigval.xml")
        required.extend(work / edge / f"ax_cu_{i:04d}" for i in range(1, 30))
    if any(path.resolve() not in verified for path in required):
        raise ValueError("Cu wavefunctions must belong to the verified snapshot")
    _, old, delta, split = cu.read_cu(archive)
    _, _, _, r, core, _ = lapw.read_wave(work / "ground", 1)
    levels = summary["ground"]["EF_minus_core_eV"]
    np.testing.assert_allclose(levels["1"] - levels["2"], split, atol=1e-10, rtol=0)
    q = np.r_[0.0, 0.001, np.arange(1, 41) / 40]
    strength = np.zeros((2, len(q), 29, 29))
    for j, edge in enumerate(("L3", "L2")):
        directory = work / edge
        v = core_elnes.partial_wave_vertices(r, core[1 - j, 0], 8, [[0.0, 0.0, 1.0]], q)
        points = ElementTree.parse(directory / "eigval.xml").findall("kpt")
        if len(points) != 29:
            raise ValueError("wrong k mesh")
        total = electrons = 0.0
        for i, pt in enumerate(points):
            k, w, e, mesh, _, wave = lapw.read_wave(directory, i + 1)
            np.testing.assert_array_equal(mesh, r)
            np.testing.assert_allclose(
                k, np.fromstring(pt.get("vkl"), sep=" "), rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                (e - summary[edge]["fermi_Ha"]) * lapw.EV_PER_HA,
                delta[j, i],
                rtol=0,
                atol=1e-10,
            )
            occ = np.array([float(x.get("occupancy")) for x in pt])
            np.testing.assert_allclose(
                e, [float(x.get("eigenvalue")) for x in pt], rtol=0, atol=1e-10
            )
            total += w
            electrons += w * occ.sum()
            strength[j, :, i] = (
                w * (2 - occ) * (2 - j) / 3 * elnes_aperture.powder_strength(v, wave)
            )
        np.testing.assert_allclose([total, electrons], [1, 17], rtol=0, atol=1e-7)
    np.testing.assert_allclose(strength[:, 0], old[:, 0], atol=1e-18, rtol=1e-10)
    np.savez_compressed(
        output,
        q=q,
        weights=strength,
        split=split,
        delta=delta,
        archive=sha256(archive),
        inputs=sha256(work / "summary.json"),
        powder=sha256(Path(elnes_aperture.__file__)),
        core=sha256(Path(core_elnes.__file__)),
        lapw=sha256(Path(lapw.__file__)),
        code=sha256(Path(__file__)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "archive", "output"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    run(args.work, args.archive, args.output)
