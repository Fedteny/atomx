"""Digitized film absorbance, grouped with its two published peak positions.

Optional extraction from the publisher's palette PNG. No network access.
The CSV contains one unweighted pixel centroid per printed orange dash.
"""

from __future__ import annotations

import hashlib
import io
import json
from itertools import chain
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_efg, ce_film, ce_mg, ce_series

SOURCE = "https://mdpi-res.com/materials/materials-16-01869/article_deploy/html/images/materials-16-01869-g003.png"
ORIGINAL = "3d1925494953a813f699d23775f9aedd37ba845196ab218daddb8a7cc2cd4648"
TABLE = ce_film.FACTS.with_name("ce_absorbance.csv")
DIGEST = "462635678e211363c90a8fcd7dc6429f63a1beddb7ec351da463318e1b0df1a7"
HEADER = "x_px,y_px,wavelength_nm,absorbance_arb"


def calibration(x, y):
    """Top-left pixel at (0,0), linear abscissa and base-ten log ordinate."""
    return 200 + 400 * (x - 255) / 1615, 10 ** ((953 - y) / 318)


def extract(png):
    from PIL import Image
    from scipy.ndimage import center_of_mass, label

    raw = Path(png).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL:
        raise ValueError("unreviewed Figure 3")
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape != (1502, 1935, 3):
        raise ValueError("changed figure coordinate frame")
    orange = np.all(rgb == [255, 128, 0], axis=2)
    groups, n = label(orange)
    if n != 56:
        raise ArithmeticError("unresolved dashes")
    y, x = np.array(center_of_mass(orange, groups, np.arange(1, n + 1))).T
    xy = np.column_stack((x, y, *calibration(x, y)))[np.argsort(x)]
    out = io.StringIO()
    np.savetxt(out, xy, delimiter=",", fmt="%.9f", comments="", header=HEADER)
    return out.getvalue().encode("ascii")


def curve():
    raw = TABLE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unreviewed film curve")
    x, y, nm, z = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1).T
    if len(x) != 56 or not np.allclose(calibration(x, y), (nm, z), rtol=0, atol=1e-9):
        raise ArithmeticError("changed axis calibration")
    # Validate the shared specimen and attribution before inheriting metadata.
    positions = list(ce_film.records())
    meta = positions[0][0]
    group = meta["scan_id"]
    data = json.loads(ce_film.FACTS.read_bytes())
    return (
        dict(
            meta,
            id="yag-gorbenko-2023-film-absorbance",
            edge="Ce optical",
            kind="curve",
            channel="reference film absorbance",
            signal="digitized absorbance",
            y_unit="relative",
            locator=data["locator"]
            + ", orange dashed absorbance trace, ce_absorbance.csv",
            url=SOURCE,
            license="CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Digitized from Figure 3, reference curve only.",
            sha256=DIGEST,
            processing="Each printed dash contributes its center, linear wavelength and logarithmic absorbance converted to linear units. No interpolation or background removal in the database.",
            conditions=dict(
                meta["conditions"],
                digitized=True,
                hash_scope="digitized CSV",
                figure_sha256=ORIGINAL,
                shared_acquisition=group,
                calibration="x=255,1870 for 200,600 nm. y=953,635 for 1,10 arb. Zero-based pixels from upper left.",
            ),
        ),
        nm,
        z,
    )


def read(db):
    expected, _ = spectra.describe(*curve())
    with spectra.connect(db) as con:
        saved, x, y = spectra.read(con, expected["id"])
    if (
        saved != expected
        or ce_film.read(db)["5d1"]["metadata"]["scan_id"] != saved["scan_id"]
    ):
        raise ValueError("changed film measurement or group")
    return saved, x, y


def build(target):
    extra = [
        *ce_mg.records(),
        *ce_efg.records(),
        *ce_film.records(),
        *ce_series.records(),
        curve(),
    ]
    expected = experimental_spectra.catalog() + [spectra.describe(*r)[0] for r in extra]
    spectra.create(target, chain(experimental_spectra.records(), extra))
    with spectra.connect(target) as con:
        spectra.verify(con, catalog=expected)
        if len(list(spectra.find(con))) != len(expected):
            raise ValueError("unexpected curve supplement")
    return read(target)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "verify-png":
        if extract(sys.argv[2]) != TABLE.read_bytes():
            raise ValueError("different digitization")
        print("All 56 dash centroids reproduced")
    else:
        print(build(Path(sys.argv[1]))[0]["id"])
