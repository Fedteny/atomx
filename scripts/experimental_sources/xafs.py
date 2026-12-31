"""XASLIB K-edge scans and measured EXAFS k series."""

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


def _xdi_header(raw):
    header = {}
    for line in raw.decode("ascii").splitlines():
        if line.startswith("#") and ":" in line:
            key, value = line[1:].split(":", 1)
            header[key.strip().lower()] = value.strip()
    return header


def sulfur_scans(root: Path):
    """Report the measured fluorescence/monitor ratio, not an absolute μ."""
    for name, digest in _SULFUR_XDI.items():
        raw = rt.checked(root / "xaslib" / name, digest)
        number, filename = name.split("_", 1)
        header = _xdi_header(raw)
        columns = [header[f"column.{i}"] for i in (1, 2, 3)]
        if columns != ["energy eV", "ifluor", "i0"] or (
            header["element.symbol"],
            header["element.edge"],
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


_CHROMIUM_XDI = {
    "43_cr2o3_100K_001.xdi": "0b3cd6460a4f24f403c9ab40ce92733b5365d28c39d93f4c81660347d5ff2d46",
    "44_cr2o3_100K_002.xdi": "c376032b6993035cb3a3c007ca52b47b019a4ab88e5ce0a4a4a277b38c1067f3",
    "45_cr2o3_100K_004.xdi": "b2f781bf6a0e03f9f4344c233e425819cd57578288d3c67de2d39f4208bd70ff",
    "46_cr2o3_15K_001.xdi": "7f46e6b70ca4e3585459082251243a3fd8d59d769d60c14ab553bf82d44e26a2",
    "47_cr2o3_rt_001.xdi": "93ad1040a7e3bcbbaf27b31d2ef265b0a7125ee66796d480e5909cd7df410b2d",
    "48_cr2o3_rt_002.xdi": "b0c8ebd77f8513acb149efdfb4d97bb921cc9560c5196cf83c6a00ff72093f05",
    "49_cr2o3_rt_003.xdi": "89825a7e1445abfbf3e4c3d9f7b38250e2326cedf0adbf6b76e0ee2f5b199159",
    "72_k2cro4_15K_001.xdi": "5f98749fadb857572a851967291041fc30c06ecd2f24e23b9b6a9f0cfe7cbec1",
    "73_k2cro4_15K_002.xdi": "f02c13120f519c69666bd474c74b53fe68d5ed465fe4e1e132e864e678b00387",
    "74_k2cro4_15K_003.xdi": "5729f80ae8615dd3e2c2a82b625aea91576a18ecda1e94464c0f4a8e509ef96e",
    "75_k2cro4_rt_001.xdi": "13d4aef1e077d37645223e4ba859b066036f8eea8d84fc5f7b350cb50b543290",
    "76_k2cro4_rt_002.xdi": "3bad35fbe0ed972fc74f01da2a1f51aa2ca6b61dfecff1ea1a911651004603a4",
    "77_k2cro4_rt_003.xdi": "95c0303d878a40ff34ff52a939dec1751df88972a113b422a76369af58f47c81",
    "81_na2cro4_15K_001.xdi": "d627f135bcb825b42af50698738089226e7b93d2b87f59dbec8880ba8ae13186",
    "82_na2cro4_15K_002.xdi": "d89fcb58103c9ba6445adf312f03b1a6cd02f826e6750a64f4e81cf89cee574a",
}


def chromium_scans(root: Path):
    """Keep the SSRL 2-3 sample and downstream foil on one acquisition grid."""
    for name, digest in _CHROMIUM_XDI.items():
        raw = rt.checked(root / "xaslib" / name, digest)
        h = _xdi_header(raw)
        columns = [h[f"column.{i}"] for i in range(1, 5)]
        if (
            columns != ["energy eV", "i0", "itrans", "irefer"]
            or h["element.symbol"] != "Cr"
            or h["element.edge"] != "K"
            or h["sample.reference"] != "Cr foil"
            or h["beamline.name"] != "SSRL 2-3"
        ):
            raise ValueError(f"unexpected chromium XDI schema: {name}")
        energy, i0, itrans, irefer = np.loadtxt(io.BytesIO(raw)).T
        for intensity in (i0, itrans, irefer):
            if not np.isfinite(intensity).all() or np.any(intensity <= 0):
                raise ValueError(f"invalid transmission intensity: {name}")

        number = name.split("_", 1)[0]
        key = f"xaslib-{number}"
        sample = h["sample.formula"]
        conditions = dict(
            beamline=h["beamline.name"],
            start_time=h["scan.start_time"],
            monochromator=h["mono.name"],
            monochromator_notes=h["mono.notes"],
            beamline_notes=h["beamline.notes"],
        )
        common = dict(
            scan_id=key,
            technique="XAS",
            kind="curve",
            element="Cr",
            edge="K",
            axis="photon_energy",
            x_unit="eV",
            y_unit="1",
            source="XASLIB",
            url=f"https://www.xaslib.xrayabsorption.org/spectrum/{number}/",
            citation=f"Matt Newville, {sample} / Cr foil, SSRL 2-3, 1997, XASLIB #{number}",
            sha256=digest,
            license="CC0-1.0",
            access="bundled",
        )
        temperature = h["sample.temperature"]
        meta = dict(
            common,
            id=key,
            material=sample,
            channel="transmission",
            signal="mutrans",
            locator=f"{name} (XDI: energy, i0, itrans)",
            processing="原能量网格，样品透射 ln(i0/itrans)，未能移或归一化。",
            conditions=dict(
                conditions,
                temperature=temperature,
                preparation=h["sample.prep"],
                incident_monitor=h["detector.i0"],
                detector=h["detector.i1"],
                reference=h["sample.reference"],
            ),
        )
        if temperature.endswith("K"):
            meta["temperature_K"] = int(temperature[:-1])
        yield meta, energy, np.log(i0 / itrans)

        # The sample's cryostat temperature does not describe the downstream foil.
        foil_meta = dict(
            common,
            id=key + "-ref",
            material="Cr",
            channel="reference",
            signal="murefer",
            locator=f"{name} (XDI: energy, itrans, irefer)",
            processing="原能量网格，下游铬箔 ln(itrans/irefer)，未能移或归一化。",
            conditions=dict(
                conditions,
                reference=h["sample.reference"],
                incident_monitor=h["detector.i1"],
                detector=h["detector.i2"],
            ),
        )
        yield foil_meta, energy, np.log(itrans / irefer)


_STRONTIUM_XDI = {
    "203_SrCO3_12K_01.xdi": "3e2e45df0f2a57127299ffa270a8ea5ca6ad9d43e9e544c86fe15e118eb210a9",
    "204_SrCO3_12K_02.xdi": "f7656e74da06bf7b3da8a5256323cc1863e9f008dd800963fc1d6e963059d6d0",
    "205_SrCO3_12K_03.xdi": "645984bf54f7cd5b2777ba31c654d825313d4f0a84569c0dace26c77808dd593",
    "206_SrCO3_rt_01.xdi": "b08deb5de3d65489196239ee4e79cfc384c674ce269ba0339053b5e325c170f5",
    "207_SrO_10K_01.xdi": "97e356626cd27636dc78a6f516916deb32a38607bbad58cf16efe5c00a203bdd",
    "208_SrO_10K_02.xdi": "169b74e88ba466a33124ab4e7d4880a5981ad4cf2123206c95718ecc6b1c32f8",
    "209_SrO_10K_03.xdi": "9eacdfd22d38323eaead10133cbf36de945438998e0e51a61cc4a871b9d25b29",
    "210_SrO_rt_01.xdi": "743e10454472cb130a0c8e6cab0c5d03a85ab7b54bc1ba5f637f9b4d1ec86bb0",
    "211_SrO_rt_02.xdi": "658db5fd66a787ef46134ec13455cd4fd8886f7a7fa3f4ae495d018cf6286155",
    "212_SrO_rt_03.xdi": "e51a1cb6788543e96fe172d7f04e74371faf9741ca5ad7797256ea414fa73c6b",
    "219_SrTiO3_10K_01.xdi": "8f2747893e4e3378997e10fd6aaebe3cff0dfd7f06a0b2577c375170a0515be3",
    "220_SrTiO3_10K_02.xdi": "bcd0eb6167ff820e6df584044df6023e085950afab16e7f286108084db4ff759",
    "221_SrTiO3_10K_03.xdi": "14747e197a944cf6f59de816b602a7b24d1db0dbfabc398789f68cc939d98752",
    "222_SrTiO3_rt_01.xdi": "e3815b54838f6f0c723c7fa3b48aecefec95a4b31b543376dbfed4e7121bca81",
    "223_SrTiO3_rt_02.xdi": "0ae4e00da8d3f088f87bf920338456fde34930b55ab70dfa0e861e177ab09b7c",
    "224_SrTiO3_rt_03.xdi": "b547c82bef9d2324ef5ff2ae635f61a007423dc48cdb97a66247bf3f469b20c7",
}


def strontium_scans(root: Path):
    """Keep SSRL Sr K absorption columns as published, including negative values."""
    channels = {
        "mutrans": ("transmission", "", "detector.i1"),
        "murefer": ("reference", "-ref", "detector.i2"),
        "mufluor": ("fluorescence", "-fluor", "detector.if"),
    }
    for name, digest in _STRONTIUM_XDI.items():
        raw = rt.checked(root / "xaslib" / name, digest)
        h = _xdi_header(raw)
        number, sample, temp, _ = name.split("_")
        # The room-temperature oxide and titanate add fluorescence before
        # the reference; the carbonate has no downstream reference.
        signals = ["mutrans"]
        if sample != "SrCO3":
            if temp == "rt":
                signals.append("mufluor")
            signals.append("murefer")
        columns = ["energy eV", *signals, "i0"]
        if (
            (h["element.symbol"], h["element.edge"]) != ("Sr", "K")
            or h["sample.formula"] != sample
            or h["sample.reference"] != ("none" if sample == "SrCO3" else "SrCO3")
            or [h.get(f"column.{i}") for i in range(1, len(columns) + 1)] != columns
        ):
            raise ValueError(f"unexpected strontium XDI schema: {name}")
        data = np.loadtxt(io.BytesIO(raw)).T
        if data.shape != (len(columns), 336 if number == "206" else 331):
            raise ValueError(f"unexpected strontium XDI shape: {name}")

        key = f"xaslib-{number}"
        station = h["beamline.name"]
        start = h["scan.start_time"]
        for i, signal in enumerate(signals, 1):
            channel, suffix, detector = channels[signal]
            conditions = dict(
                beamline=station,
                start_time=start,
                monochromator=h["mono.name"],
                monochromator_notes=h["mono.notes"],
                nominal_d_spacing=h["mono.d_spacing"],
                reference=h["sample.reference"],
            )
            if detector in h:
                conditions["detector"] = h[detector]
            meta = dict(
                id=key + suffix,
                scan_id=key,
                technique="XAS",
                kind="curve",
                material=h["sample.reference"] if channel == "reference" else sample,
                element="Sr",
                edge="K",
                channel=channel,
                axis="photon_energy",
                x_unit="eV",
                signal=signal,
                y_unit="unknown",
                source="XASLIB",
                url=f"https://www.xaslib.xrayabsorption.org/spectrum/{number}/",
                citation=f"Matt Newville, {sample}, {station}, {start[:10]}, XASLIB #{number}",
                locator=f"{name} (XDI: energy, {signal})",
                sha256=digest,
                license="CC0-1.0",
                access="bundled",
                processing=f"原样保留第 1 列能量与第 {i + 1} 列 {signal} 的带符号数值，未能移、取对数或归一化。",
                conditions=conditions,
            )
            if channel != "reference":
                temperature = h["sample.temperature"]
                conditions.update(temperature=temperature, preparation=h["sample.prep"])
                if "detector.i0" in h:
                    conditions["incident_monitor"] = h["detector.i0"]
                if temperature.endswith("K"):
                    meta["temperature_K"] = int(temperature[:-1])
            yield meta, data[0], data[i]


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
    """Import Cu, S, Cr and Sr K-edge scans, then both EXAFS series."""
    yield from _scans(root)
    yield from sulfur_scans(root)
    yield from chromium_scans(root)
    yield from strontium_scans(root)
    yield from _cu_series(root / "zenodo" / foil.ARCHIVE.name)
    yield from _nio_series(root / "zenodo" / nio.ARCHIVE.name)
