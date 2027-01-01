"""Reported Ce(III) absorption bands in the EFG crystal without Ho.

This optional snapshot adds one sample to the Mg supplement. Both positions
were known during development and constitute one retrospective check.
"""

from __future__ import annotations

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_mg

FACTS = experimental_spectra.ROOT / "docs/branch_physics/ce_efg.json"
DIGEST = "4cb4343241309f0d9a38eeb21b785125cfc40f451c5b549bfa1cc6cb29041c97"


def records():
    raw = FACTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unreviewed EFG YAG:Ce transcription")
    data = json.loads(raw)
    for key, edge, nm in data["positions_nm"]:
        yield (
            dict(
                id=f"yag-paterek-2019-x0-{key}",
                scan_id=data["acquisition_group"],
                technique="Optics",
                material="YAG:Ce",
                element="Ce",
                edge=edge,
                channel="absorption band position",
                kind="line",
                axis="wavelength",
                x_unit="nm",
                signal="position",
                y_unit="none",
                source="Article",
                url=data["article"],
                paper_url="https://doi.org/" + data["doi"],
                citation=data["source"],
                locator=data["locator"] + ", ce_efg.json positions_nm/" + key,
                license=data["rights"],
                access="bundled",
                sha256=DIGEST,
                processing="Approximate band positions as stated in the text citing refs. 6 and 26. No digitization, intensity or peak fitting.",
                conditions=dict(
                    charge=3,
                    approximate=True,
                    hash_scope="transcription",
                    sample=data["specimen"],
                    growth="EFG",
                    Ho_x=data["Ho_x"],
                    instrument=data["instrument"],
                    thickness_note=data["thickness_note"],
                    split="external retrospective",
                    group="one non-codoped specimen",
                ),
            ),
            np.array([float(nm)]),
            None,
        )


def read(db):
    """Verify position bytes and the assignment of both bands to the x=0 sample."""
    result = {}
    with spectra.connect(db) as con:
        for record in records():
            expected, _ = spectra.describe(*record)
            saved, wavelength, _ = spectra.read(con, expected["id"])
            if saved != expected:
                raise ValueError("changed EFG YAG:Ce sample or observable")
            key = saved["id"].rsplit("-", 1)[-1]
            result[key] = dict(nm=float(wavelength[0]), metadata=saved)
    return result


def build(path):
    """Build v1 plus the Zapadlík and Páterek supplements in a new file."""
    extra = [*ce_mg.records(), *records()]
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
