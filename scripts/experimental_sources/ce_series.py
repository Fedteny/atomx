"""One series of absorption positions from diffuse reflection and paired XRD."""

from __future__ import annotations

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_efg, ce_film, ce_mg

FACTS = experimental_spectra.ROOT / "docs/branch_physics/ce_series.json"
DIGEST = "7ad210552fadf340c012b567e868aaae320f6017d86302e857f753aabf04fa4f"


def facts():
    raw = FACTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unreviewed powder YAG:Ce transcription")
    return json.loads(raw)


def records():
    data = facts()
    for key, edge, nm in data["positions_nm"]:
        yield (
            dict(
                id=f"yag-nakamura-2020-reflect-{key}",
                scan_id=data["acquisition_group"],
                technique="Optics",
                material="YAG:Ce powder",
                element="Ce",
                edge=edge,
                channel="absorption band from diffuse reflectance",
                kind="line",
                axis="wavelength",
                x_unit="nm",
                signal="position",
                y_unit="none",
                source="Article",
                url=data["article"],
                paper_url="https://doi.org/" + data["doi"],
                citation=data["source"],
                locator=data["locator"] + ", ce_series.json positions_nm/" + key,
                license=data["rights"],
                access="bundled",
                sha256=DIGEST,
                processing="Approximate positions for the whole powder series. No digitization, excitation maxima, peak fitting or intensities.",
                conditions=dict(
                    charge=3,
                    hash_scope="transcription",
                    sample=data["specimen"],
                    instrument=data["instrument"],
                    approximate=True,
                    split="external retrospective transfer",
                    group="one series, not three position measurements",
                ),
            ),
            np.array([float(nm)]),
            None,
        )


def read(db):
    """Verify position bytes and the assignment of both bands to the powder series."""
    result = {}
    with spectra.connect(db) as con:
        for record in records():
            expected, _ = spectra.describe(*record)
            saved, wavelength, _ = spectra.read(con, expected["id"])
            if saved != expected:
                raise ValueError("changed powder YAG:Ce sample or observable")
            key = saved["id"].rsplit("-", 1)[-1]
            result[key] = dict(nm=float(wavelength[0]), metadata=saved)
    return result


def build(path):
    """Build v1 plus the Mg, EFG, film and powder supplements in a new file."""
    extra = [*ce_mg.records(), *ce_efg.records(), *ce_film.records(), *records()]
    expected = experimental_spectra.catalog() + [spectra.describe(*r)[0] for r in extra]
    spectra.create(path, chain(experimental_spectra.records(), extra))
    with spectra.connect(path) as con:
        spectra.verify(con, catalog=expected)
        if len(list(spectra.find(con))) != len(expected):
            raise ValueError("unexpected records")
    return read(path)


if __name__ == "__main__":
    import sys

    print({k: v["nm"] for k, v in build(Path(sys.argv[1])).items()})
