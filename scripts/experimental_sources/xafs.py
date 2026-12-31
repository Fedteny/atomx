"""Cu foil and sulfur fluorescence XDI scans and measured EXAFS k series."""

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


_SULFUR_XDI = {
    "154_CaS_rt_001.xdi": "1dda039c694fc04eeba03a21bf5a0ea24252364c77bb62521c224d7e520898e4",
    "155_CaS_rt_002.xdi": "6521078853e28de51079865885270a84d88b97d0425e41038bed1ce4722de892",
    "156_CaS_rt_003.xdi": "607186f47c75c6221faf9eb2fa8fe8160e81cda7e75425816414b31759d797b6",
    "157_CaS_rt_004.xdi": "9c7c81952773d7a61da83d973c901e615ffa987facc8eb71a843d3638a17af2a",
    "162_MgS_rt_001.xdi": "95d67ae10256b52ac4422c88a05baeb71bffe3e8c6dcef8d4fe17a0709dd604a",
    "163_MgS_rt_002.xdi": "af23b6e3b398661d4effd50b79d2dd5ead8a1dab416611dd04b19220f81fcaa8",
    "164_MgS_rt_003.xdi": "54fbbdd57646a9d48dd4286efcafaf9bf3b09bc81b8ac091d709611c5144b20e",
    "165_MgS_rt_004.xdi": "f8697afd9fab1c68d3a448222cbb1208d90c7e61c5b4755f6cbe8b0fc9ceaa91",
    "167_NiSO4_rt_01.xdi": "f4208bf33e3bf619119f3fae1c837ba78ea0049e03dbb572537b7a1d8cf82e03",
}


def sulfur_scans(root: Path):
    """Report the measured fluorescence/monitor ratio, not an absolute μ."""
    for name, digest in _SULFUR_XDI.items():
        raw = rt.checked(root / "xaslib" / name, digest)
        number, filename = name.split("_", 1)
        header = {}
        for line in raw.decode("ascii").splitlines():
            if line.startswith("#") and ":" in line:
                key, value = line[1:].split(":", 1)
                header[key.strip().lower()] = value.strip()
        columns = [header[f"column.{i}"] for i in (1, 2, 3)]
        if columns != ["energy eV", "ifluor", "i0"] or (
            header["element.symbol"], header["element.edge"]
        ) != ("S", "K"):
            raise ValueError(f"unexpected sulfur XDI schema: {name}")
        energy, fluorescence, monitor = np.loadtxt(io.BytesIO(raw)).T
        if not np.isfinite(monitor).all() or np.any(monitor <= 0):
            raise ValueError(f"invalid incident monitor: {name}")
        sample = header["sample.formula"]
        start = header["scan.start_time"]
        station = f"{header['facility.name']} {header['beamline.name']}"
        key = f"xaslib-{number}"
        meta = dict(
            id=key,
            scan_id=key,
            technique="XAS",
            kind="curve",
            material=sample,
            element="S",
            edge="K",
            channel="fluorescence",
            axis="photon_energy",
            x_unit="eV",
            signal="ifluor/i0",
            y_unit="a.u.",
            source="XASLIB",
            url=f"https://www.xaslib.xrayabsorption.org/spectrum/{number}/",
            citation=f"Matt Newville, {sample}, {station}, {start[:10]}, XASLIB #{number}",
            locator=f"{name} (XDI: {filename}, energy, ifluor, i0)",
            sha256=digest,
            license="CC0-1.0",
            access="bundled",
            processing="保留原始能量网格，第 2 列 ifluor 除以第 3 列 i0；未作能移、边阶归一化或自吸收修正。",
            conditions=dict(
                beamline=station,
                start_time=start,
                temperature=header["sample.temperature"],
                preparation=header["sample.prep"],
                monochromator=header["mono.name"],
                detector=header["beamline.if"],
                incident_monitor=header["beamline.i0"],
            ),
        )
        yield meta, energy, fluorescence / monitor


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
    """Import foil and sulfur energy scans and both full temperature series."""
    yield from _scans(root)
    yield from sulfur_scans(root)
    yield from _cu_series(root / "zenodo" / foil.ARCHIVE.name)
    yield from _nio_series(root / "zenodo" / nio.ARCHIVE.name)
