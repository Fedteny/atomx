"""Cu foil XDI scans and complete measured k series from the EXAFS benchmarks."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

from scripts import cu_k_aps as aps
from scripts import cu_k_heldout as nsls
from scripts import cu_k_temperature as cu
from scripts import cu_k_transfer_validation as rt
from scripts import excited_cu_score as foil
from scripts import tier2_nio_exafs as nio


def _xdi(number, beamline, date, name, digest, columns, processing):
    key = f"xaslib-{number}"
    meta = dict(
        id=key,
        scan_id=key,
        technique="XAS",
        kind="curve",
        material="Cu",
        element="Cu",
        edge="K",
        channel="transmission",
        axis="photon_energy",
        x_unit="eV",
        signal="mutrans",
        y_unit="1",
        source="XASLIB",
        url=f"https://www.xaslib.xrayabsorption.org/spectrum/{number}/",
        citation=f"Matt Newville, Cu foil, {beamline}, {date}, XASLIB #{number}",
        locator=f"{name} (XDI, {columns})",
        sha256=digest,
        license="CC0-1.0",
        access="bundled",
        processing=processing,
        conditions={"beamline": beamline, "date": date},
    )
    if number == 91:
        meta["temperature_K"] = 10
    else:
        meta["conditions"]["temperature"] = "room temperature"
    return meta


def _scans(root):
    # Keep one record per acquisition even when two E0 choices were scored.
    energy, mu = nsls.scan()
    yield (
        _xdi(
            91,
            "NSLS X11A",
            "1992-09-15",
            nsls.XDI.name,
            nsls.XDI_SHA,
            "energy, mutrans",
            "直接保留第 2 列透射吸收，无能移或归一化。",
        ),
        energy,
        mu,
    )

    raw = rt.checked(rt.XDI, rt.XDI_SHA)
    energy, _, _, _ = rt.transmission(raw)
    mu = np.loadtxt(io.BytesIO(raw), usecols=3)
    yield (
        _xdi(
            92,
            "APS 13-ID-C",
            "2001-06-26",
            rt.XDI.name,
            rt.XDI_SHA,
            "energy, I0, Itrans, mutrans",
            "保留第 4 列 mutrans，以 ln(I0/Itrans) 核验。室温未给具体数值。",
        ),
        energy,
        mu,
    )

    name = Path(aps.XDI).name
    digest = aps.SHA256[aps.XDI]
    energy, mu, _ = aps.transmission(rt.checked(root / "xaslib" / name, digest))
    yield (
        _xdi(
            89,
            "APS 13-ID-E",
            "2016-07-05",
            name,
            digest,
            "energy, Itrans, I0",
            "按 ln(I0/Itrans) 转换透射强度，未减背景。室温未给具体数值。",
        ),
        energy,
        mu,
    )


def _exafs(record, temperature, archive, member, raw):
    key = f"zenodo-{record}-{temperature}k"
    return dict(
        id=key,
        scan_id=key,
        technique="EXAFS",
        kind="curve",
        edge="K",
        channel="EXAFS",
        axis="k",
        x_unit="Å⁻¹",
        temperature_K=temperature,
        source="Zenodo",
        url=f"https://doi.org/10.5281/zenodo.{record}",
        locator=f"{archive.name}!{member} (SHA-256 of member)",
        sha256=hashlib.sha256(raw).hexdigest(),
        license="CC-BY-4.0",
        access="bundled",
    )


def _cu_series(archive):
    with zipfile.ZipFile(archive) as z:
        for t, name, digest in zip(cu.T, cu.MEMBERS, cu.DIGESTS, strict=True):
            raw = z.read(name)
            meta = _exafs("15127434", int(t), archive, name, raw)
            if meta["sha256"] != digest:
                raise ValueError(f"changed Cu foil member: {name}")
            meta.update(
                material="Cu",
                element="Cu",
                signal="k²χ",
                y_unit="Å⁻²",
                citation="Alexei Kuzmin, Zenodo 15127434. A. Kuzmin, V. Dimitrijevs, I. Pudza, A. Kalinko, Phys. Status Solidi A (2024) 2400623.",
                paper_url="https://doi.org/10.1002/pssa.202400623",
                processing="保留原始第 1、2 列。第 2 列已加权 k²χ，未再加权或插值。",
                conditions={"E0_eV": 8981, "energy_shift_eV": 0, "k_power": 2},
            )
            k, weighted = np.loadtxt(io.BytesIO(raw)).T
            yield meta, k, weighted


def _nio_series(archive):
    raw = rt.checked(archive, nio.DIGEST)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for t in nio.TEMPERATURES:
            name = f"NiO_green_{t}K_Ni_K_EXAFS_aver_EXAFS_best_fit.dat"
            data = z.read(name)
            # The scorer checks the header, then retains just 115 of the 400 points.
            nio.read_member(data)
            k, exp = np.loadtxt(io.BytesIO(data), usecols=(0, 2), encoding="latin-1").T
            meta = _exafs("19785544", t, archive, name, data)
            meta.update(
                material="NiO",
                element="Ni",
                signal="chi_exp",
                y_unit="unknown",
                citation="Alexei Kuzmin, Pjotrs Žguns, EXAFS Thermometry via Digital Twins from Machine Learning Interatomic Potentials, Zenodo 19785544.",
                processing="仅取第 1 列 k 与第 3 列 chi_exp，跳过拟合列。k 权重未注明，仅作符号和变号比较。",
            )
            yield meta, k, exp


def iter_records(root: Path):
    """Import the three foil energy scans and both full temperature series."""
    yield from _scans(root)
    yield from _cu_series(root / "zenodo" / foil.ARCHIVE.name)
    yield from _nio_series(root / "zenodo" / nio.ARCHIVE.name)
