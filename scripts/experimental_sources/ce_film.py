"""Optional LPE film transfer check, separate from bulk crystals and Mg series."""

from __future__ import annotations

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_efg, ce_mg

FACTS = experimental_spectra.ROOT / "docs/branch_physics/ce_film.json"
DIGEST = "57f523bee927f9b24e5c123b15cea974a4e4a479d8ab88309af33eeac6af368f"


def records():
    raw = FACTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unreviewed LPE YAG:Ce transcription")
    data = json.loads(raw)
    for key, edge, nm in data["positions_nm"]:
        yield (
            dict(
                id=f"yag-gorbenko-2023-film-{key}",
                scan_id=data["acquisition_group"],
                technique="Optics",
                material="YAG:Ce film",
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
                locator=data["locator"] + ", ce_film.json positions_nm/" + key,
                license=data["rights"],
                access="bundled",
                sha256=DIGEST,
                processing="Reported room-temperature absorption maxima. No curve digitization, intensity or fitting.",
                conditions=dict(
                    charge=3,
                    hash_scope="transcription",
                    sample=data["specimen"],
                    growth="LPE",
                    temperature="room temperature",
                    split="external retrospective transfer",
                    group="one reference film without Mg/Si codoping",
                ),
            ),
            np.array([float(nm)]),
            None,
        )


def read(db):
    """Verify position bytes and the assignment of both bands to the reference film."""
    result = {}
    with spectra.connect(db) as con:
        for record in records():
            expected, _ = spectra.describe(*record)
            saved, wavelength, _ = spectra.read(con, expected["id"])
            if saved != expected:
                raise ValueError("changed LPE YAG:Ce sample or observable")
            key = saved["id"].rsplit("-", 1)[-1]
            result[key] = dict(nm=float(wavelength[0]), metadata=saved)
    return result


def build(path):
    """Build v1 plus the Mg, EFG and reference film supplements in a new file."""
    extra = [*ce_mg.records(), *ce_efg.records(), *records()]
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
