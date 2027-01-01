"""Film sensitivity scenarios. Neither path length is measured for sample 1.

Keep the instrument's 56 signed digitized points, evaluate the full forward
model at those original wavelengths, and score the two stated windows. Dense
integrals are separate diagnostics because a narrow line can fall between
printed dashes. No shift, amplitude rescaling or fitted blur.
"""

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx import constants
from atomx.embedding import vibronic
from docs.branch_physics import (
    ce_outer,
    ce_structure,
    ce_transmit,
    ce_transmit_mode,
    ce_transmit_multi,
    ce_weight,
)
from scripts.experimental_sources import ce_absorbance, ce_film

HERE = ce_outer.HERE
THICKNESS_UM = (1.0, 10.0, 100.0)
SUBSTRATE_MM = 2.0


def areas(nm, y, flat=False):
    a = [ce_weight.area(nm, y, w, flat=flat) for w in ce_weight.WINDOWS]
    v = [b["signed"] for b in a]
    return dict(
        signed=v,
        negative=[b["negative"] for b in a],
        ratio=v[1] / v[0] if min(v) > 0 else None,
    )


def _profile(nm, y, dense, od, obs, reference):
    bands = []
    for lo, hi in ce_weight.WINDOWS:
        choose = (dense >= lo) & (dense <= hi)
        bands.append(float(1e7 / dense[choose][od[choose].argmax()]))
    selected = (nm >= 300) & (nm <= 550)
    err = np.subtract(bands, reference) / reference
    return dict(
        dense_peak_cm1=bands,
        relative=err.tolist(),
        inside_one_percent=bool(np.all(abs(err) <= 0.01)),
        dense=areas(dense, od),
        coarser=areas(dense[::2], od[::2]),
        sampled=areas(nm, y),
        sampled_flat=areas(nm, y, True),
        values=y.tolist(),
        pearson_300_550=float(np.corrcoef(y[selected], obs[selected])[0, 1]),
    )


def _scenario(lines, nm, y, reference, cell, *, all_thicknesses):
    dense = np.linspace(300.0, 550.0, 25001)
    z = np.r_[nm, dense]
    n = ce_transmit.index(z)
    density = 8 * 0.05 / (cell * 1e-10) ** 3
    film = np.sqrt(n**2 + ce_transmit.susceptibility(lines, 1e7 / z, density))
    blank = ce_transmit.stack(z, n, n, 0.0, SUBSTRATE_MM)["T"]
    cases = []
    for d in THICKNESS_UM if all_thicknesses else (10.0,):
        optical = ce_transmit.stack(z, film, n, d, SUBSTRATE_MM)
        od = -np.log10(optical["T"] / blank)
        air = -np.log10(optical["T"])
        cases.append(
            dict(
                thickness_um=d,
                optical_depth_max=float(np.max(4 * np.pi * film.imag * d * 1000 / z)),
                T_min=float(optical["T"].min()),
                A_min=float(optical["A"].min()),
                substrate_blank=_profile(
                    nm, od[: len(nm)], dense, od[len(nm) :], y, reference
                ),
                air_blank=_profile(
                    nm, air[: len(nm)], dense, air[len(nm) :], y, reference
                ),
            )
        )
    return cases


def score(thermal, mode, db):
    """Joint replay from a 7×2 optical frame, matching probes and sample DB."""
    t = perf_counter()
    meta, nm, y = ce_absorbance.read(db)
    observations = ce_film.read(db)
    if not all(
        r["metadata"]["scan_id"] == meta["scan_id"] for r in observations.values()
    ):
        raise ValueError("different positions and trace")
    reference = np.array([1e7 / observations[k]["nm"] for k in ("5d1", "5d2")])
    scenarios = {}
    for temp in (77.0, 295.0, 473.0):
        for ht in (False, True):
            if ht and temp != 295.0:
                continue
            fine = ce_transmit.resolved(thermal, mode, temp, ht=ht)
            coarse = ce_transmit.resolved(thermal, mode, temp, ht=ht, nmax=96)
            error = max(
                abs(a[k] - b[k])
                for a, b in zip(fine, coarse, strict=True)
                for k in ("center", "sigma")
            )
            if not error < 1e-7:
                raise ArithmeticError("nonconverged vibrational moments")
            for transfer in (False, True) if not ht else (False,):
                lines = ce_transmit_multi.transfer(fine, temp) if transfer else fine
                tag = (
                    "external_first" if transfer else "bare_slope" if ht else "condon"
                ) + f"_{temp:g}"
                w = (
                    np.array([r["population"] * r["area"] * r["center"] for r in lines])
                    .reshape(7, 2)
                    .sum(0)
                )
                scenarios[tag] = dict(
                    temperature_K=temp,
                    external_first=transfer,
                    bare_derivative=ht,
                    total_f=w.tolist(),
                    ratio=float(w[1] / w[0]),
                    cutoff_delta_cm1=float(error),
                    max_single_mode_closure=float(max(a["closure"] for a in fine)),
                    branches=[
                        {
                            k: float(r[k])
                            for k in (
                                "center",
                                "sigma",
                                "area",
                                "zpl",
                                "S",
                                "population",
                            )
                        }
                        for r in lines
                    ],
                    films=_scenario(
                        lines,
                        nm,
                        y,
                        reference,
                        mode["cell_A"],
                        all_thicknesses=temp == 295.0,
                    ),
                )
    return dict(
        cluster=mode["cluster"],
        measurement=meta["id"],
        scan_id=meta["scan_id"],
        nm=nm.tolist(),
        observed_cm1=reference.tolist(),
        observed=areas(nm, y),
        observed_flat=areas(nm, y, True),
        substrate_mm=SUBSTRATE_MM,
        ce_per_formula=0.05,
        scenarios=scenarios,
        wall_s=perf_counter() - t,
    )


def run(modes, db):
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    refs = json.loads(modes.read_bytes())
    sha = dict(refs["source"]["sha256"])
    for k, h in sha.items():
        if ce_structure.sha(ce_outer.ROOT / k) != h:
            raise ValueError(f"changed probe input {k}")
    files = [
        __file__,
        ce_transmit.__file__,
        ce_transmit_multi.__file__,
        ce_weight.__file__,
        ce_absorbance.__file__,
        ce_absorbance.TABLE,
        ce_film.FACTS,
        ce_film.__file__,
        constants.__file__,
        vibronic.__file__,
        modes,
        HERE / "ce_transmit_yag.json",
        HERE / "ce_transmit_phonons.json",
    ]
    for f in files:
        path = Path(f).resolve()
        sha[str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    results = {}
    for k, mode in refs["modes"].items():
        optical = json.loads((HERE / ce_transmit_mode.INPUT[int(k)]).read_bytes())
        results[k] = score(optical["prediction"]["thermal"], mode, db)
        load.append(os.getloadavg()[0])
    return dict(
        sha256=sha,
        database_sha256=ce_structure.sha(db),
        results=results,
        load=load,
        wall_scoring_s=perf_counter() - t,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    ce_structure.dump(
        sys.argv[2], run(HERE / "ce_transmit_modes.json", Path(sys.argv[1]))
    )
