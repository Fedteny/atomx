"""Local-only thermal panel, two fixed wavelengths at each temperature.

Use the embedded JPX rather than a resampled PDF page. One acquisition group,
eight sparse observations, never interpolate between the two wavelengths.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra
from scripts.experimental_sources import ce_absorbance

URL = "https://dl.ndl.go.jp/view/prepareDownload?contentNo=1&itemId=info%3Andljp%2Fpid%2F8308933"
PDF = "83e035032c59b220c3befffc2137159087f35961885ebfab9a823db8e71fba89"
SCAN = "yag-motokoshi-2010-fig1"
FACTS = ce_absorbance.TABLE.with_name("ce_temperature.json")
TEMPERATURES = (123, 173, 223, 298, 323, 373, 423, 473)


def centroids(rgb, threshold=65):
    """Blue, red marker centers in Fig. 1, zero-based pixels from upper left."""
    from scipy.ndimage import center_of_mass, label

    if rgb.shape != (372, 407, 3):
        raise ValueError("wrong Fig. 1 coordinate frame")
    a = rgb.astype(int)
    centers = []
    for i in (2, 0):
        mask = a[:, :, i] - np.delete(a, i, axis=2).max(axis=2) > threshold
        mask[:102] = mask[270:] = False
        mask[:, :90] = mask[:, 335:] = False
        labels, _ = label(mask)
        ids = np.flatnonzero(np.bincount(labels.ravel())[1:] >= 30) + 1
        if len(ids) != 8:
            raise ArithmeticError("missing or merged marker")
        y, x = np.array(center_of_mass(mask, labels, ids)).T
        centers.append(np.column_stack((x, y))[np.argsort(x)])
    xy = np.stack(centers, axis=1)
    x, y = xy.transpose(2, 0, 1)
    if not (
        np.max(abs(x[:, 0] - x[:, 1])) < 1.5
        and np.max(abs((x - 58) * (600 / 317) - np.array(TEMPERATURES)[:, None])) < 3
    ):
        raise ValueError("temperature outside calibration tolerance")
    return xy, (324.5 - y) * (50 / 271.5)


def records(path):
    from PIL import Image

    path = Path(path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != PDF:
        raise ValueError("unreviewed Laser Cross PDF")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(
            ["pdfimages", "-png", "-f", "1", "-l", "1", str(path), f"{d}/fig"],
            check=True,
        )
        with Image.open(f"{d}/fig-002.png") as im:
            rgb = np.asarray(im.convert("RGB"))
    xy, signal = centroids(rgb)
    for t, coord, y in zip(TEMPERATURES, xy, signal, strict=True):
        meta = dict(
            id=f"{SCAN}-{t}k",
            scan_id=SCAN,
            technique="Optics",
            material="Ce:YAG ceramic",
            element="Ce",
            edge="Ce optical",
            channel="340 and 460 nm",
            kind="curve",
            axis="wavelength",
            x_unit="nm",
            signal="absorption coefficient",
            y_unit="relative",
            source="Institute for Laser Technology, National Diet Library",
            url=URL,
            citation="本越伸二, Ce:YAGセラミックスの蛍光温度依存性, Laser Cross 269 (Aug 2010)",
            locator="p.1 Fig. 1, blue 340 and red 460 nm markers, PDF object 132",
            license="unverified",
            access="local",
            sha256=PDF,
            temperature_K=float(t),
            processing="Linear axes. Pair color centroids by temperature. Endpoints from text, interior inferred to nearest 5 C and converted with 273 K offset. No interpolation or baseline removal.",
            conditions=dict(
                ce="0.1 mol%",
                method="Normal-strike",
                digitized=True,
                pixel_xy=coord.tolist(),
                calibration="x=58,375 at 0,600 K and y=324.5,53 at 0,50 au",
                hash_scope="source PDF",
                temperature_from_text=t in (123, 473),
            ),
        )
        yield meta, [340.0, 460.0], y


def manifest(rows):
    meta = [spectra.describe(*r)[0] for r in rows]
    return dict(
        citation=meta[0]["citation"],
        url=URL,
        locator=meta[0]["locator"],
        scan_id=SCAN,
        pdf_sha256=PDF,
        access="local",
        license="unverified",
        temperature_K=TEMPERATURES,
        wavelengths_nm=[340, 460],
        approximate_hot_over_cold_from_text=[1.5, 0.6],
        data_sha256={m["id"]: m["data_sha256"] for m in meta},
        metadata_sha256=hashlib.sha256(
            json.dumps(meta, sort_keys=True).encode()
        ).hexdigest(),
    )


def read(target):
    with spectra.connect(target) as con:
        rows = [spectra.read(con, f"{SCAN}-{t}k") for t in TEMPERATURES]
    if json.loads(json.dumps(manifest(rows))) != json.loads(FACTS.read_bytes()):
        raise ValueError("changed specimen, calibration or numerical points")
    return np.stack([r[2] for r in rows])


def build(path, target):
    rows = list(records(path))
    if json.loads(json.dumps(manifest(rows))) != json.loads(FACTS.read_bytes()):
        raise ValueError("unreviewed digitization")
    ce_absorbance.build(target)
    with spectra.connect(target, writable=True) as con:
        for r in rows:
            spectra.append(con, *r)
        spectra.verify(con)
    return read(target)


if __name__ == "__main__":
    print(build(Path(sys.argv[1]), Path(sys.argv[2])).shape)
