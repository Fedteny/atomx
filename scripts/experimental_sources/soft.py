"""Import only the local experimental inputs of the 22 L-edge atlas entries.

NIMS records use the UUIDs of the downloaded MDR datasets. No discovery by
sample name: several records can share a sample and a file can hold two yields.
"""

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from atomx.reference_data.soft_xray_l_edge import CHANNELS, read_bl11_scan
from scripts import fp_xas_experiment_features_ext as ext

_ATLAS = Path(__file__).resolve().parents[2] / "docs/spectra_atlas/matched.json"
# MDR lists the DOI, authors and licence on each individual dataset.
_NIMS = {
    "6d8d2c63-6e40-4da5-a720-cdfd19f98914": 4191,
    "c7c8a33f-e754-4b87-8c4b-49b463e72b54": 4192,
    "5812be74-854f-47fc-b3e0-901c302ed0d1": 4190,
    "9d3101cf-ba6f-4c9d-aed3-26fc784e8d23": 4189,
    "2b5af702-e59d-42a2-a357-65960a63eeef": 4188,
    "fdd0d3e2-904f-4be1-b4bb-fae33e2bfc23": 4187,
    "9b267eea-9f16-4e50-841c-ae08512128ce": 3343,
    "04fa9cbf-7cd8-4862-a9b3-54251ac83dea": 3338,
    "0806fec7-4e87-471c-a85f-93abaca2e206": 3341,
    "e9f3e974-98d6-4702-9e56-3079f94483e5": 3336,
}
_BL11 = {
    "rutile-TiO2": "9b267eea-9f16-4e50-841c-ae08512128ce/21020420.dat",
    "a-Fe2O3": "04fa9cbf-7cd8-4862-a9b3-54251ac83dea/21031109.dat",
    "NiO": "0806fec7-4e87-471c-a85f-93abaca2e206/21033034.dat",
    "CuO": "e9f3e974-98d6-4702-9e56-3079f94483e5/21032604.dat",
}


def _nims(path, root, material):
    uuid = path.parent.name
    md = json.loads(path.with_name("metadata.json").read_bytes())
    info = md["data_info"]
    base = dict(
        scan_id=f"nims-{uuid}",
        material=material,
        kind="curve",
        source="NIMS Materials Data Repository",
        url=f"https://doi.org/10.48505/nims.{_NIMS[uuid]}",
        locator=path.relative_to(root).as_posix(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        signal="I/I0",
        y_unit="a.u.",
    )
    if path.suffix == ".tey":
        line = md["facility"]["beamline"]
        [edge] = md["measurement"]["edges"]
        if (
            edge["edge"] != "L-edge"
            or md["files"][0]["columns"][0]["additional_data"] != "Uncalibrated"
        ):
            raise ValueError(f"Unexpected SAGA-LS edge or energy convention in {uuid}")
        yield (
            dict(
                **base,
                channel="TEY",
                element=edge["element"],
                license="CC-BY-NC-SA-4.0",
                atlas_label=f"Kyushu {uuid[:8]}",
                citation=f"Masashi Ishii and SAGA-LS, Kyushu Synchrotron Light Research Center (2017), {info['title']}, {line}",
                processing="Provided TEY I/I0 sorted by energy. Uncalibrated energy, shape only.",
                conditions=dict(
                    beamline=line, facility=md["facility"]["name"], calibrated=False
                ),
            ),
            *ext.read_kyushu_tey(path),
        )
    else:
        scan = read_bl11_scan(path)
        if scan.sample != material:
            raise ValueError(f"Unexpected BL-11 material in {uuid}")
        measurement = md["measurement"]
        [calibration] = measurement["energy_calibration"]
        for channel in ("PEY", "TEY"):
            yield (
                dict(
                    **base,
                    channel=channel,
                    element=measurement["absorption_edge"].split()[0],
                    license="CC-BY-4.0",
                    atlas_label=f"BL-11 {channel}",
                    citation=f"Masashi Ishii and Ritsumeikan SR Center (2021), {info['id']}",
                    processing=f"Real eV, {CHANNELS[channel]} sorted by energy. Development beamtime, paired PEY/TEY.",
                    conditions=dict(
                        beamline="BL-11",
                        facility=info["facility"],
                        date=scan.date,
                        incident_angle_deg=measurement["incident_angle"],
                        calibration=calibration,
                    ),
                ),
                scan.energy_eV,
                scan.yields[channel],
            )


def _cu_bins(raw):
    """Replay the atlas 0.1 eV left-closed bins. Both axes are bin means."""
    data = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1)
    lo = np.floor(data[:, 0].min() * 10) / 10
    hi = np.ceil(data[:, 0].max() * 10) / 10
    grid = np.arange(lo, hi + 0.05, 0.1)
    index = np.digitize(data[:, 0], grid)
    labels = np.unique(index)
    bins = labels[(labels > 0) & (labels < len(grid))]
    return tuple(np.array([a[index == i].mean() for i in bins]) for a in data.T)


def _proxies(root):
    path = root / "zenodo" / ext._CGS_TAR.name
    with tarfile.open(path) as archive:
        for name in ext.CGS2024:
            member = f"CGS2024-FeL-data/kkcalc_products/{name}_kkcalc_input.dat"
            with archive.extractfile(member) as f:
                raw = f.read()
            x, y = np.loadtxt(io.BytesIO(raw), skiprows=1).T
            order = np.argsort(x)
            yield (
                dict(
                    scan_id="cgs2024-" + name.replace("_", "-"),
                    element="Fe",
                    material=ext.WINDOW_KEY.get(name, name),
                    channel="f2",
                    atlas_label="CGS2024 "
                    + (
                        "metallic Fe"
                        if name == "metallic_iron"
                        else name.replace("_", " ")
                    ),
                    source="Zenodo",
                    url="https://doi.org/10.5281/zenodo.10823180",
                    citation="Lee et al. (2009), absorption inputs distributed by L. Corrales (2024), Fe L shell XAFS",
                    paper_url="https://arxiv.org/abs/2402.06726",
                    signal="f2",
                    y_unit="dimensionless",
                    locator=f"zenodo/{path.name}!{member}",
                    sha256=hashlib.sha256(raw).hexdigest(),
                    kind="proxy",
                    license="CC-BY-4.0",
                    processing="Measured kkcalc input sorted by energy. Uncalibrated f2 proxy, shape only.",
                ),
                x[order],
                y[order],
            )
    path = root / "zenodo" / ext.CU_ZIP.name
    with zipfile.ZipFile(path) as archive:
        for name in ("Cu2O", "Cu metal", "CuO"):
            member = (
                "Data For Supervised Machine Learning Prediction of the Cu "
                "Oxidation State from EELS Spectra /" + ext.CU_FILES[name]
            )
            raw = archive.read(member)
            yield (
                dict(
                    scan_id="zenodo-18142209-" + name.lower().replace(" ", "-"),
                    element="Cu",
                    material=name,
                    channel="XAS",
                    atlas_label="zenodo18142209 " + name.split()[0],
                    source="Zenodo",
                    url="https://doi.org/10.5281/zenodo.18142209",
                    citation="S. Gleason, D. Lu and J. Ciston, Prediction of the Cu oxidation state from EELS and XAS spectra using supervised machine learning",
                    paper_url="https://www.nature.com/articles/s41524-024-01408-1",
                    signal="Intensity",
                    y_unit="a.u.",
                    locator=f"zenodo/{path.name}!{member}",
                    sha256=hashlib.sha256(raw).hexdigest(),
                    kind="proxy",
                    license="CC-BY-4.0",
                    processing="Published XAS CSV proxy. Mean energy and intensity per nonempty 0.1 eV bin, original detector unspecified.",
                ),
                *_cu_bins(raw),
            )


def _inputs(root):
    folder = root / "nims_raw_data"
    for name, uuids in ext.KYUSHU.items():
        for uuid in uuids:
            yield from _nims(folder / uuid / ext.KYUSHU_FILE[name], root, name)
    yield from _proxies(root)
    for name, path in _BL11.items():
        yield from _nims(folder / path, root, name)


def iter_records(root: Path):
    """Require exact (material, channel, curve) agreement with the frozen atlas."""
    rows = json.loads(_ATLAS.read_bytes())["edges"]
    expected = {(r["material"], r["scan"]): r["observation"] for r in rows}
    if len(rows) != 22 or len(expected) != len(rows):
        raise ValueError("Inconsistent L-edge cohort")
    for meta, x, y in _inputs(root):
        key = (meta["material"], meta["atlas_label"])
        digest = hashlib.sha256(np.stack([x, y]).astype("<f8").tobytes()).hexdigest()
        if expected.pop(key, None) != digest:
            raise ValueError(f"Unknown, repeated or changed L-edge curve {key}")
        yield (
            dict(
                **meta,
                id=meta["scan_id"] + "-" + meta["channel"].lower(),
                access="local",
                technique="XAS",
                edge="L2,3",
                axis="photon_energy",
                x_unit="eV",
            ),
            x,
            y,
        )
    if expected:
        raise ValueError(f"Missing L-edge records {list(expected)}")
