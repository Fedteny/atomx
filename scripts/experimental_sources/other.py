"""Measured EELS pairs, CeO₂ transmission scans and CORE65 line positions.

Only read the experimental columns of the archived comparisons. Source hashes
refer to the named file before parsing. Never recenter a spectrum for scoring.
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_TIER = _REPO / "docs/spectra_tier2"

# CORE65 Table S1, Ref. column. Parenthesized entries identify sources
# behind the compilation (e.g. relative binding energies and calibrants).
_S1 = {
    "methane": ("CH4", {"C": "2"}),
    "carbon monoxide": ("CO", {"O": "3", "C": "2"}),
    "fluoromethane": ("CH3F", {"F": "6", "C": "2"}),
    "methanol": ("CH3OH", {"O": "7 (8,9)", "C": "3,7"}),
    "formaldehyde": ("CH2O", {"O": "7 (8,9)", "C": "7"}),
    "water": ("H2O", {"O": "9"}),
    "ammonia": ("NH3", {"N": "7 (4,8)"}),
    "hydrogen cyanide": ("HCN", {"N": "7 (4,13)", "C": "7"}),
    "methylamine": ("CH3NH2", {"N": "7 (4,8)"}),
}


def _checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"source SHA-256 mismatch: {path.name}")
    return raw


def iter_xps():
    """Vacuum-referenced, gas-phase 1s binding energies, without intensities."""
    atlas = json.loads((_REPO / "docs/spectra_atlas/matched.json").read_text())
    file = "docs/spectra_tier2/xps/core65.json"
    sha = atlas["sources"][file]
    data = json.loads(_checked(_REPO / file, sha))
    if data["table_sha256"] != atlas["table_sha256"]:
        raise ValueError("different CORE65 supplement")
    if data["molecules"].keys() != _S1.keys():
        raise ValueError("different CORE65 cohort")
    for molecule, item in data["molecules"].items():
        formula, refs = _S1[molecule]
        if item["holes"].keys() != refs.keys():
            raise ValueError(f"different CORE65 sites in {molecule}")
        for atom, hole in item["holes"].items():
            if hole["label"] != f"{atom} 1s":
                raise ValueError(f"unexpected CORE65 site in {molecule}")
            key = f"core65-{molecule.replace(' ', '-')}-{atom.lower()}-1s"
            meta = dict(
                id=key,
                scan_id=key,
                technique="XPS",
                material=molecule,
                element=atom,
                edge="1s",
                channel="gas-phase",
                kind="line",
                axis="binding_energy",
                x_unit="eV",
                signal="position",
                y_unit="none",
                source="CORE65 Table S1",
                url="https://doi.org/10.1021/acs.jpclett.9b03423.s001",
                paper_url="https://doi.org/10.1021/acs.jpclett.9b03423",
                citation="D. Golze, L. Keller, P. Rinke, J. Phys. Chem. Lett. 11 (2020), Table S1, Exp.",
                locator=f"{file}#/molecules/{molecule}/holes/{atom}/experiment_eV",
                license="unverified",
                access="bundled",
                sha256=sha,
                processing="Experimental 1s binding energy relative to vacuum. No energy shift or intensity.",
                conditions={
                    "CAS": item["cas"],
                    "formula": formula,
                    "table_S1_refs": refs[atom],
                    "table_sha256": data["table_sha256"],
                },
            )
            yield meta, np.array([hole["experiment_eV"]]), None


def iter_eels(eels: Path):
    """Read the EMSA XY channels as stored, before zero-loss or background operations."""
    hashes = json.loads((_TIER / "eels/metrics.json").read_text())["experiment_sha256"]
    for record, partner, page, file, edge in [
        (21635, 21634, "copper-2", "Dspec16f4H0.msa", "L2,3"),
        (21634, 21635, "copper", "DspeciDRgmA.msa", "low-loss"),
        (21614, 21611, "hexagonal-boron-nitride-2", "DspecnOA4UQ.msa", "K"),
        (21611, 21614, "hexagonal-boron-nitride", "DspecEIn4Xv.msa", "low-loss"),
    ]:
        sha = hashes[str(record)]
        original = eels / file
        raw = _checked(original if original.is_file() else eels / f"{record}.txt", sha)
        x, y = np.loadtxt(io.BytesIO(raw), delimiter=",").T
        cu = page.startswith("copper")
        key = f"eelsdb-{record}"
        processing = (
            "Original EMSA XY channels. Y units unspecified. Signed values retained."
        )
        if record == 21635:
            processing += " ELP background removed by the depositor."
        elif record == 21614:
            processing += " Sum of 100 spectra containing B K and N K edges."
        if cu:
            citation = "Y. Kihn (depositor). J. P. Ngantcha et al., Eur. Phys. J. Appl. Phys. 29, 83–89 (2005)"
            doi = "10.1051/epjap:2004200"
        else:
            citation = "G. Bertoni (depositor). J. Verbeeck et al., Ultramicroscopy 106, 976–980 (2006)"
            doi = "10.1016/j.ultramic.2006.05.006"
        meta = dict(
            id=key,
            scan_id=key,
            technique="EELS",
            material="Cu" if cu else "hBN",
            element="Cu" if cu else "B,N",
            edge=edge,
            channel="low-loss" if edge == "low-loss" else "core-loss",
            kind="curve",
            axis="energy_loss",
            x_unit="eV",
            signal="intensity",
            y_unit="a.u.",
            source="EELS DB",
            url=f"https://eelsdb.eu/spectra/{page}/",
            paper_url=f"https://doi.org/{doi}",
            citation=f"{citation}. EELS DB, Ewels et al. (2016), doi:10.1017/S1431927616000179.",
            locator=f"{file} ({record}.txt), EMSA XY",
            license="unverified",
            access="local",
            sha256=sha,
            processing=processing,
            conditions=dict(
                associated_record=f"eelsdb-{partner}",
                beam_kV=100 if cu else 300,
                convergence_mrad=3 if cu else 0.2,
                collection_mrad=3 if cu else 2.55,
                dispersion_eV=0.1 if cu else 0.5,
            ),
        )
        yield meta, x, y


def iter_ce(root: Path):
    """Keep the absolute photon energy and measured transmission amplitudes."""
    scans = json.loads((_TIER / "xas/metrics.json").read_text())["scans"]
    for label, doi in [("L3", "1685"), ("L2", "1658"), ("APS", None)]:
        entry = scans[label]
        sha = entry["sha256"]
        relative = Path("nims_raw_data" if doi else "") / entry["file"]
        raw = _checked(root / relative, sha)
        if doi:
            key = f"nims-{doi}"
            x, y = np.loadtxt(io.BytesIO(raw)).T
            processing = "Published transmission export, columns 1 and 2. No shift or normalization."
            if label == "L2":
                # 698 rows with 238 identical copies of the final measurement.
                if len(x) != 698 or not (
                    np.all(x[460:] == x[460]) and np.all(y[460:] == y[460])
                ):
                    raise ValueError("Ce L2 endpoint changed")
                x, y = x[:461], y[:461]
                processing += (
                    " Source edge label L21. Removed 237 exact repeats of the last row."
                )
            source = "NIMS MDR XAFS DB"
            url = f"https://doi.org/10.48505/nims.{doi}"
            citation = "Masashi Ishii (ed.), Industrial Application and Partnership Division, JASRI, XAFS spectrum of Cerium(IV) oxide (2021)."
            conditions = dict(beamline="SPring-8 BL14B2", date="2018-11-07")
        else:
            key = "xaslib-271"
            x, i0, itrans = np.loadtxt(io.BytesIO(raw)).T
            if np.any(i0 <= 0) or np.any(itrans <= 0):
                raise ValueError("nonpositive Ce transmission")
            y = np.log(i0 / itrans)
            processing = "Column 1 vs ln(I0/Itrans) from columns 2 and 3. No reference scan or energy shift."
            source = "XASLIB"
            url = "https://www.xaslib.xrayabsorption.org/spectrum/271/"
            citation = (
                "Matt Newville (uploader), X-ray Absorption Data Library #271, CeO2."
            )
            conditions = dict(
                beamline="APS 13-ID-E", date="2017-02-08", specimen="powder on tape"
            )
        meta = dict(
            id=key,
            scan_id=key,
            technique="XAS",
            material="CeO2",
            element="Ce",
            edge=label if doi else "L3",
            channel="transmission",
            kind="curve",
            axis="photon_energy",
            x_unit="eV",
            signal="absorbance",
            y_unit="a.u.",
            source=source,
            url=url,
            citation=citation,
            locator=relative.as_posix(),
            license="CC-BY-4.0" if doi else "CC0-1.0",
            access="bundled",
            sha256=sha,
            processing=processing,
            conditions=conditions,
        )
        yield meta, x, y


def iter_records(root: Path, eels: Path):
    yield from iter_xps()
    yield from iter_ce(root)
    yield from iter_eels(eels)
