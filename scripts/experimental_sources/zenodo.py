"""Open P XANES and Li-doped MoS2 XPS, using only the authors' numeric exports."""

import hashlib
import io
import re
import zipfile
from pathlib import Path

import numpy as np


def _record(record, key, locator, raw):
    uid = f"zenodo-{record}-" + re.sub("[^a-z0-9]+", "-", key.lower()).strip("-")
    return dict(
        id=uid,
        scan_id=uid,
        kind="curve",
        source="Zenodo",
        url=f"https://doi.org/10.5281/zenodo.{record}",
        locator=locator,
        access="bundled",
        license="CC-BY-4.0",
        sha256=hashlib.sha256(raw).hexdigest(),
        x_unit="eV",
    )


def phosphorus(root):
    files = sorted((root / "zenodo").glob("7837362_*.txt"))
    if len(files) != 22:
        raise ValueError("expected 18 solid and 4 aqueous P XANES spectra")
    for path in files:
        raw = path.read_bytes()
        name = path.name.removeprefix("7837362_")
        if (
            raw.splitlines()[0].replace(b"Absorption.", b"Absorption")
            != b"# Excitation Energy (eV)\tNormalized Absorption (a.u.)"
        ):
            raise ValueError(name)
        sample, region = name.split("_exp_")
        solution = sample.startswith("aqueous_")
        edge = {"PKedge.txt": "K", "PL23edge.txt": "L2,3", "PK_XAS.txt": "K"}[region]
        material = sample.split("_", 1)[1].replace("_", " ") if solution else sample[2:]
        if material.lower() == "redp":
            material = "red P"
        x, y = np.loadtxt(io.BytesIO(raw)).T
        info = _record(7837362, path.stem[8:], name, raw)
        info.update(
            technique="XANES",
            material=material,
            element="P",
            edge=edge,
            channel="PFY" if not solution else "XANES",
            axis="photon_energy",
            signal="normalized absorption",
            y_unit="a.u.",
            citation="R. E. Wibowo et al. (2023), phosphorus compounds, experimental XANES dataset, Zenodo 7837362.",
            paper_url="https://doi.org/10.1021/acs.jpcc.3c04704",
            conditions={"phase": "aqueous" if solution else "solid"},
            processing="Author-normalized absorption. Both columns retained, including negative intensities.",
        )
        yield info, x, y


# Comparing the published file checksums also excludes partial downloads.
_XPS = {
    "Two-step-synthesis": "e81f2e08b74e6fd4e92a1a0bef5e49c8",
    "Three-step-synthesis": "25aa3c005f665fcaf33c64c331bf28c7",
    "After-2-years": "5eb2e7f2f2dc740b024b8ff13a3c7fdc",
}


def _photoemission(z, stage, name):
    raw = z.read(name)
    companion = name.replace("/Data/", "/Metadata/").replace(".dat", "_meta.txt")
    header = z.read(companion)
    fields = dict(
        line.split("=", 1)
        for line in header.decode("latin1").splitlines()
        if "=" in line
    )
    sample, block = Path(name).stem.rsplit("-", 1)
    if (
        raw.splitlines()[0] != b"Binding energy (eV)\tNormalized intensity"
        or fields["Block id"] != block
        or fields["Sample id"] != sample
        or fields["Abscissa label"] != "Binding energy"
        or fields["Abscissa units"] != "eV"
        or fields["Variable label"] != "Normalised cps"
    ):
        raise ValueError(f"unmatched XPS metadata for {name}")
    x, y = np.loadtxt(io.BytesIO(raw), skiprows=1).T
    nominal = float(fields["Abscissa start"]) + float(
        fields["Abscissa increment"]
    ) * np.arange(len(x))
    np.testing.assert_allclose(x, nominal, rtol=0, atol=1e-9)
    info = _record(
        7709466, stage + "-" + Path(name).stem, f"XPS-Li-MoS2-{stage}.zip!{name}", raw
    )
    info.update(
        technique="XPS",
        material="Li-doped MoS2",
        element=fields["Species label "],
        edge=fields["Core level label"] or "Survey",
        channel=block,
        axis="binding_energy",
        signal="normalized intensity",
        y_unit="normalized cps",
        citation="Igor Píš (2023), Li-doped MoS2 few-layer films, BACH, Elettra. Zenodo 7709466.",
        paper_url="https://doi.org/10.1021/acs.chemmater.3c00669",
        conditions=dict(
            sample=sample,
            series=stage,
            beamline=fields["Institution"],
            photon_energy_eV=float(fields["Photon energy"]),
            nominal_photon_energy_eV=float(fields["Value of exp variable 1"]),
            analyzer_resolution_eV=float(fields["Energy resolution (eV)"]),
            metadata_member=companion,
            metadata_sha256=hashlib.sha256(header).hexdigest(),
        ),
        processing="Published binding energy and normalized intensity, no additional alignment. Nominal photon energy is the block label.",
    )
    return info, x, y


def iter_records(root):
    yield from phosphorus(root)
    for stage, digest in _XPS.items():
        path = root / "zenodo" / f"7709466_XPS-Li-MoS2-{stage}.zip"
        if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != digest:
            raise ValueError(f"changed XPS archive: {path.name}")
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".dat"):
                    yield _photoemission(z, stage, name)
