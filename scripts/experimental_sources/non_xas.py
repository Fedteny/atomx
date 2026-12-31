"""Import reviewed experimental columns only, preserving source coordinates."""

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2] / "docs/non_xas"
_SHA = {
    "nist.json": "e409ed54943cb69aa22f017a7ad1cef25d4ffbf2a7d0d21e2e9304d210892bce",
    "si.npz": "a7ec3234503831b08b50ab5867449685e95338c79994d7e206d5e54a8fa8d2d0",
}
_S1 = "510c19ce1ea75876e16251875b0f325da39d382dc70aa2da47de24a965ccec7a"
_GEOMETRY = "6a3c1b39cb30dab0cd4160df2978fa4faa8e5225fc89c8e02c42f8025489add9"
_FACTS = "8db8e369b98456875afc2c462e5178589bab612eee802c26ad65ef35ae17b5fa"
_MOLECULES = {
    "ethane": ("74-84-0", "C2H6"),
    "ethene": ("74-85-1", "C2H4"),
    "ethyne": ("74-86-2", "C2H2"),
    "carbon dioxide": ("124-38-9", "CO2"),
    "dimethyl ether": ("115-10-6", "C2H6O"),
    "formic acid": ("64-18-6", "CH2O2"),
    "ozone": ("10028-15-6", "O3"),
    "nitrogen": ("7727-37-9", "N2"),
    "acetonitrile": ("75-05-8", "C2H3N"),
}


def _checked(name):
    data = (_ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != _SHA[name]:
        raise ValueError(f"changed experimental source {name}")
    return data


def _position(key, energy, **fields):
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError(f"invalid position for {key}")
    meta = dict(
        id=key,
        scan_id=key,
        kind="line",
        x_unit="eV",
        signal="position",
        y_unit="none",
        license="unverified",
        access="bundled",
        **fields,
    )
    return meta, np.array([energy]), None


def iter_xps():
    """Keep the inequivalent sites in HCOOH, O3 and CH3CN distinct."""
    data = json.loads((_ROOT / "xps.json").read_bytes())
    # Calculation code, SCF diagnostics and calculated binding energies can
    # change independently of the published experimental columns.
    facts = sorted(
        (item["cas"], site, row["experiment_eV"], row["reference"])
        for item in data["molecules"].values()
        for site, row in item["lines"].items()
    )
    canonical = json.dumps(
        facts, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if (
        data["table_sha256"] != _S1
        or data["coordinates_sha256"] != _GEOMETRY
        or data["benchmark_doi"] != "10.1021/acs.jpclett.9b03423"
        or hashlib.sha256(canonical.encode()).hexdigest() != _FACTS
        or {name: item["cas"] for name, item in data["molecules"].items()}
        != {name: cas for name, (cas, _) in _MOLECULES.items()}
    ):
        raise ValueError("changed CORE65 experimental facts or source")
    paper = "https://doi.org/" + data["benchmark_doi"]
    for name, item in data["molecules"].items():
        for site, row in item["lines"].items():
            tag = re.sub("[^a-z0-9]+", "-", site[3:].lower()).strip("-")
            key = f"core65-{name.replace(' ', '-')}-{site[0].lower()}-1s"
            yield _position(
                key + ("-" + tag if tag else ""),
                row["experiment_eV"],
                technique="XPS",
                material=name,
                element=site[0],
                edge="1s",
                channel="gas-phase",
                axis="binding_energy",
                source="CORE65 Table S1",
                url=paper + ".s001",
                paper_url=paper,
                citation="D. Golze, L. Keller, P. Rinke, J. Phys. Chem. Lett. 11 (2020), Table S1, Exp.",
                locator=f"CORE65 supplement, Table S1, {name}, {site}, Exp. (eV)",
                sha256=_S1,
                conditions=dict(
                    CAS=item["cas"],
                    formula=_MOLECULES[name][1],
                    site=site,
                    table_S1_refs=row["reference"],
                    table_sha256=data["table_sha256"],
                ),
                processing="Experimental 1s binding energy relative to vacuum. No energy shift or intensity.",
            )


def _transitions(element, lines):
    if set(lines) != {"KL2", "KL3"}:
        raise ValueError("incomplete NIST pair")
    if element == "Ne":
        # Only the Direct measurement is blended. The theory columns differ.
        if not all(line["blend"] == "KL2,3" for line in lines.values()) or any(
            lines["KL2"][k] != lines["KL3"][k]
            for k in ("direct_eV", "direct_unc_eV", "ref")
        ):
            raise ValueError("inconsistent Ne blend")
        yield "KL2,3", "KL2"
    else:
        for label, row in lines.items():
            if row["blend"]:
                raise ValueError("unexpected NIST blend")
            yield label, label


def _heavy_xes():
    # Scores, timings and theoretical energies may change independently.
    # Freeze only the reviewed Direct facts and their table identity.
    docs = _ROOT.parent
    first = json.loads((docs / "nist_next/nist.json").read_bytes())
    second = json.loads((docs / "nist_poles/independent.json").read_bytes())["refs"]
    if set(first) != {"Sr", "Pd", "Cd", "Xe", "Ba"} or set(second) != {"Yb", "Hg"}:
        raise ValueError("wrong NIST extension")
    data = first | second
    facts = sorted(
        (
            n,
            key,
            row["direct_eV"],
            row["direct_unc_eV"],
            row["ref"],
            row["blend"],
            item["sha256"],
            item["url"],
        )
        for n, item in data.items()
        for key, row in item["lines"].items()
    )
    digest = hashlib.sha256(
        json.dumps(facts, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if digest != "917fbb92a89c86212b1bb714b56bde4f6bc180c86d2f4cf2fe98dd872d55f02f":
        raise ValueError("changed NIST Direct fact or source")
    return data


def iter_xes():
    """NIST Direct energies, original uncertainties and reference codes."""
    original = json.loads(_checked("nist.json"))
    for element, item in (original | _heavy_xes()).items():
        for label, key in _transitions(element, item["lines"]):
            row = item["lines"][key]
            yield _position(
                f"nist-{element.lower()}-{label.lower().replace(',', '-')}",
                row["direct_eV"],
                technique="XES",
                material=element,
                element=element,
                edge=label,
                channel="Direct",
                axis="emission_energy",
                source="NIST X-Ray Transition Energies Database",
                url=item["url"],
                citation=f"NIST X-Ray Transition Energies Database, {element} {label}, Direct, Ref. {row['ref']}.",
                locator=f"NIST {element}.tsv, {label}, Direct (eV), Unc. (eV), Blend, Ref.",
                sha256=item["sha256"],
                conditions=dict(
                    direct_unc_eV=row["direct_unc_eV"],
                    ref=row["ref"],
                    blend=row["blend"],
                    table_sha256=item["sha256"],
                ),
                processing=(
                    "One unresolved Direct energy shared by the KL2 and KL3 rows. No splitting inferred."
                    if row["blend"]
                    else "Direct experimental energy. No energy shift or intensity."
                ),
            )


def iter_optics():
    """One measurement, two dimensionless channels sharing the wavelength axis."""
    with np.load(io.BytesIO(_checked("si.npz")), allow_pickle=False) as archive:
        nk = archive["nk"]
        source = json.loads(archive["sources"].item())["Aspnes.yml"]
    if nk.shape != (46, 3) or not np.all(nk > 0):
        raise ValueError("incomplete Si optical constants")
    scan = "si-aspnes-studna-1983"
    for column, (channel, signal) in enumerate(
        [("n", "refractive index"), ("k", "extinction coefficient")], start=1
    ):
        meta = dict(
            id=f"{scan}-{channel}",
            scan_id=scan,
            technique="Optics",
            material="Si",
            element="Si",
            edge="valence",
            channel=channel,
            kind="curve",
            axis="wavelength",
            x_unit="μm",
            signal=signal,
            y_unit="1",
            source="refractiveindex.info",
            url="https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Si/nk/Aspnes.yml",
            paper_url="https://doi.org/10.1103/PhysRevB.27.985",
            citation="D. E. Aspnes and A. A. Studna, Phys. Rev. B 27, 985 (1983). Si optical constants via refractiveindex.info.",
            locator=f"Aspnes.yml, tabulated nk, wavelength and {channel} (columns 1 and {column + 1})",
            sha256=source,
            conditions=dict(
                temperature="room temperature",
                orientation="(111)",
                conductivity="n-type",
                concentration_cm_minus3=2.3e14,
                table_sha256=source,
            ),
            license="CC0-1.0",
            access="bundled",
            processing="Tabulated wavelengths and optical constants. No interpolation or conversion to energy.",
        )
        yield meta, nk[:, 0], nk[:, column]
