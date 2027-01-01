"""External theory control for the FIRST-band envelope only.

Use Fig. 3b, not the shifted optical spectrum in Fig. 3a. The plotted
partial Huang–Rhys sticks refer to the 4f to lowest 5d transition of bulk
YAG:Ce. Applying their second cumulant to all seven initial doublets in a
film is a transfer hypothesis. No DFT broadening for the second 5d band is
known here. No spectrum or optical density is used to determine a width.
"""

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_structure, ce_transmit

PDF = "dda0737df4ab77b1cf0f534e096abf85afa5c5d3ea8f223e63a91a7a26451080"


def extract(pdf, svg):
    """Run mutool draw -F svg -o lind-%d.svg lind.pdf 5 with MuPDF 1.27.0."""
    if ce_structure.sha(pdf) != PDF:
        raise ValueError("changed source document")
    paths = ElementTree.parse(svg).findall(".//{*}path")
    sticks = []
    for path in paths:
        transform = path.get("transform", "")
        if path.get("stroke-width") != ".881" or not transform.endswith("372.218)"):
            continue
        command = path.get("d")
        if not (
            transform.startswith("matrix(1,0,0,-1,") and command.startswith("M0 0V")
        ):
            raise ValueError("unexpected spectral marker")
        x = float(transform.split(",")[-2])
        y = list(map(float, command[5:].split()))
        if any(y[:-1]) or y[-1] < 0:
            raise ValueError("unresolved overlapping sticks")
        # Axis ticks in page points: bottom 0 and 100 meV; right 0 and 2%.
        sticks.append(
            [(x - 102.803) * 100 / (252.012 - 102.803), y[-1] * 2 / (372.218 - 351.666)]
        )
    v = np.asarray(sticks, dtype="<f8")
    if not (
        v.shape == (933, 2)
        and np.count_nonzero(v[:, 1]) == 433
        and np.all(v[v[:, 1] > 0, 0] > 0)
        and abs(v[:, 1].sum() - 100) < 0.01
        and v[:, 1].max() < 4
    ):
        raise ValueError("inconsistent vector-path extraction")
    return dict(
        url="https://research.chalmers.se/publication/522272/file/522272_Fulltext.pdf",
        doi="10.1021/acs.chemmater.0c02449",
        source_sha256=PDF,
        source="C. Linderälv, D. Åberg, P. Erhart, Chem. Mater. 33 (2021) 73–80",
        license="CC BY, article p. 73",
        locator="pp. 75–76, §3.2 (S=5.5) and Fig. 3b (partial HR, right axis)",
        sample="Bulk Ce:YAG 4f–lowest 5d theory; ground-state vibrational modes",
        kind="digitized calculation",
        processing="MuPDF 1.27.0 page 5, vector path coordinates converted by axis ticks. No rescaling. Zero strokes retained; path count is not a count of distinct phonons.",
        total_HR=5.5,
        columns=["meV", "percent_of_total_HR"],
        numeric_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
        data=v.tolist(),
    )


@lru_cache(maxsize=1)
def spectral_density():
    r = json.loads((ce_transmit.HERE / "ce_transmit_phonons.json").read_bytes())
    v = np.array(r["data"], dtype="<f8")
    if not (
        r["source_sha256"] == PDF
        and r["total_HR"] == 5.5
        and hashlib.sha256(v.tobytes()).hexdigest() == r["numeric_sha256"]
    ):
        raise ValueError("changed phonon response")
    a, b = v[v[:, 1] > 0].T
    return a * HARTREE_CM1 / (1000 * HARTREE_EV), b * r["total_HR"] / 100


def moments(temperature_K):
    if not (np.isfinite(temperature_K) and temperature_K >= 0):
        raise ValueError("invalid temperature")
    omega, s = spectral_density()
    coth = (
        1
        if temperature_K == 0
        else 1 / np.tanh(omega / (2 * ce_transmit.KT * temperature_K))
    )
    return dict(
        S=float(s.sum()),
        lambda_cm1=float(s @ omega),
        sigma_cm1=float(np.sqrt(s @ (omega**2 * coth))),
        skew_cm3=float(s @ (omega**3)),
    )


def transfer(lines, temperature_K):
    """Keep each Condon branch's population, vertical centroid and f integral.

    Replace the first-band width, without adding a breathing variance a
    second time. Omit the obsolete 1D sideband lists on replaced branches.
    """
    m = moments(temperature_K)
    out = []
    if [(r["i"], r["j"]) for r in lines] != list(np.ndindex(7, 2)):
        raise ValueError("expected 7 x 2 branches")
    for r in lines:
        if r["j"] == 1:
            out.append(r)
            continue
        out.append(
            dict(
                i=r["i"],
                j=0,
                population=r["population"],
                area=r["area"],
                center=r["center"],
                sigma=m["sigma_cm1"],
                zpl=r["center"] - m["lambda_cm1"],
                S=m["S"],
            )
        )
    return out


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], extract(Path(sys.argv[1]), Path(sys.argv[2])))
