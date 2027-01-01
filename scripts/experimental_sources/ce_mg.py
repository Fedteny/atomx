"""Optional YAG:Ce,Mg optical positions on top of the frozen v1 catalog.

One source group, no redistribution of article figures or measured curves.
The three facts were known in development. They do not define new holdouts.
"""

from __future__ import annotations

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra
from scripts import experimental_spectra

FACTS = experimental_spectra.ROOT / "docs/branch_physics/ce_mg.json"
DIGEST = "e6daef9220df5f95ddc55ba400d2425a9a6c557d8c0435e577c3daeb12065541"


def records():
    raw = FACTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unreviewed YAG:Ce,Mg transcription")
    data = json.loads(raw)
    for key, charge, edge, channel, nm in data["positions_nm"]:
        yield (
            dict(
                id=f"yag-zapadlik-2022-{key}",
                scan_id=data["acquisition_group"],
                technique="Optics",
                material="YAG:Ce,Mg",
                element="Ce",
                edge=edge,
                channel=channel,
                kind="line",
                axis="wavelength",
                x_unit="nm",
                signal="position",
                y_unit="none",
                source="Article",
                url=data["article"],
                paper_url="https://doi.org/" + data["doi"],
                citation=data["source"],
                locator=data["locator"] + ", ce_mg.json positions_nm/" + key,
                license=data["article_license"],
                access="bundled",
                sha256=DIGEST,
                processing="Published approximate positions only, no intensity or digitization. Grouped over the series, not individual concentrations.",
                conditions=dict(
                    charge=charge,
                    approximate=True,
                    hash_scope="transcription",
                    sample=data["specimen"],
                    instrument=data["instrument"],
                    anneal_temperature_note=data["anneal_temperature_note"],
                    Ce_melt_wt_percent=data["Ce_melt_wt_percent"],
                    Mg_melt_ppm_by_weight=data["Mg_melt_ppm_by_weight"],
                    split="development",
                    group="publication series",
                ),
            ),
            np.array([float(nm)]),
            None,
        )


def read(db):
    """Return the verified position records, including both SHA-256 identities."""
    result = {}
    with spectra.connect(db) as con:
        for meta, x, _ in records():
            saved, wavelength, _ = spectra.read(con, meta["id"])
            if saved != spectra.describe(meta, x, None)[0]:
                raise ValueError("changed YAG:Ce,Mg sample or observable")
            key = saved["id"].rsplit("-", 1)[-1]
            result[key] = dict(nm=float(wavelength[0]), metadata=saved)
    return result


def build(path):
    """Create and verify a new, additive database without mutating frozen v1."""
    spectra.create(path, chain(experimental_spectra.records(), records()))
    expected = experimental_spectra.catalog() + [
        spectra.describe(*r)[0] for r in records()
    ]
    with spectra.connect(path) as con:
        spectra.verify(con, catalog=expected)
        if len(list(spectra.find(con))) != len(expected):
            raise ValueError("unexpected records")
    return read(path)


if __name__ == "__main__":
    import sys

    print({k: v["nm"] for k, v in build(Path(sys.argv[1])).items()})
