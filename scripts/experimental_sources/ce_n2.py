"""Reviewed observations only. No import of predictors or calculated spectra."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "docs/branch_physics"
CE_SHA = "e481c40679d659e95112864f4008bac4c4bc4f1b61088e690fab115e6c09f8df"
YAG_SHA = "5fd201cc979fe0bb73a1586ae8d269f54a6491bebf0a2f9cb752b29253742971"
N2_SHA = "b0351ba8e3f2d883e5874029fd5c42b130e8382f7c3a9de5a0a5288e604e125a"
PAPER_SHA = "425b36934abe8b462dd05e00d3cf4375497c0ab87b70b711b3107437afd73b3f"


def _checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed observation source: {path.name}")
    return raw


def verify_asd(folder):
    """Check both optional NIST TSV exports and the unique E1 assignments."""
    ce = json.loads(_checked(ROOT / "ce_lines.json", CE_SHA))

    def table(key):
        path = folder / ce[key + "_export"]
        raw = _checked(path, ce[key + "_sha256"])
        return list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))

    levels, lines = table("level"), table("line")
    if levels[0]["Reference"] != ce["levels_ref"]:
        raise ValueError("Ce IV reference mismatch")
    for name, wn, row in zip(ce["ordering"], ce["levels_cm1"], levels[:4], strict=True):
        if (
            row["Configuration"] != "5p6." + name[:2]
            or row["J"] != name[2:]
            or float(row["Level (cm-1)"]) != wn
        ):
            raise ValueError("Ce IV level identity mismatch")
    for i, j, nm in ce["pairs_nm"]:
        gap = ce["levels_cm1"][j] - ce["levels_cm1"][i]
        hits = [
            float(r["obs_wl_vac(nm)"])
            for r in lines
            if r["obs_wl_vac(nm)"]
            and abs(1e7 / float(r["obs_wl_vac(nm)"]) - gap) < 1.0
            and r["line_ref"] == ce["line_ref"]
        ]
        if hits != [nm]:
            raise ValueError("ambiguous Ce IV assignment")


def positions():
    """One observation per position. Each pair of broad bands shares a scan."""
    ref = json.loads(_checked(ROOT / "ce_lines.json", CE_SHA))
    common = dict(
        kind="line", element="Ce", signal="position", y_unit="none", access="bundled"
    )
    for i, j, nm in ref["pairs_nm"]:
        key = f"asd-ce-3-{i}-{j}"
        lower, upper = (ref["ordering"][k] for k in (i, j))
        yield (
            dict(
                **common,
                id=key,
                scan_id=key,
                technique="Atomic E1",
                material="Ce 3+",
                edge=f"{lower} -> {upper}",
                channel="observed",
                axis="wavelength",
                x_unit="nm",
                license="unverified",
                source="NIST Atomic Spectra Database",
                url=ref["line_form"],
                citation=f"NIST ASD, Ce IV, {ref['line_ref']} (lines), {ref['levels_ref']} (levels).",
                locator=f"{ref['line_export']}, obs_wl_vac(nm) = {nm}",
                sha256=ref["line_sha256"],
                processing=ref["assignment"],
                conditions=dict(
                    Z=58,
                    charge=3,
                    assignment="inferred",
                    lower=lower,
                    upper=upper,
                    ref=ref["line_ref"],
                    unc_nm=None,
                    level_sha256=ref["level_sha256"],
                    level_table=ref["level_table"],
                    transcription_sha256=CE_SHA,
                ),
            ),
            np.array([nm]),
            None,
        )

    old = ref["yag"]
    new = json.loads(_checked(ROOT / "yag_transfer.json", YAG_SHA))
    for scan, unit, values, provenance in (
        (
            "yag-xu-2007",
            "nm",
            old["first_two_nm"],
            dict(
                license="unverified",
                sha256=CE_SHA,
                url=old["absorption"],
                paper_url="https://doi.org/10.1016/j.optmat.2006.11.043",
                citation="J. Xu et al., Opt. Mater. 30, 234–237 (2007).",
                locator="ce_lines.json yag.first_two_nm, Fig. 1 and accompanying text",
                processing=old["conditions"],
            ),
        ),
        (
            "yag-assylbayev-2025",
            "eV",
            new["first_two_eV"],
            dict(
                license="CC-BY-4.0",
                sha256=YAG_SHA,
                url=new["url"],
                citation=new["citation"],
                locator="yag_transfer.json first_two_eV, " + new["locator"],
                processing=" ".join(
                    [new["sample"], new["instrument"], new["observable"]]
                ),
            ),
        ),
    ):
        for band, value in enumerate(values, 1):
            yield (
                dict(
                    **common,
                    **provenance,
                    id=f"{scan}-{band}",
                    scan_id=scan,
                    technique="Optics",
                    material="Ce:YAG",
                    edge="4f -> 5d",
                    channel="absorption maximum"
                    if unit == "nm"
                    else "absorption band center",
                    source="Article",
                    x_unit=unit,
                    axis="wavelength" if unit == "nm" else "photon_energy",
                    conditions=dict(
                        approximate=True, band=band, hash_scope="transcription"
                    ),
                ),
                np.array([value]),
                None,
            )


def iter_records():
    yield from positions()
    raw = _checked(ROOT / "rixs_n2.csv", N2_SHA)
    columns = raw.decode().splitlines()[0].split(",")
    data = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1).T
    for column, y in zip(columns[1:], data[1:], strict=True):
        energy = float(column.split("_")[1])
        key = f"n2-kjellsson-2021-{round(energy * 1000)}"
        yield (
            dict(
                id=key,
                scan_id=key,
                kind="curve",
                technique="RIXS",
                material="N2",
                element="N",
                edge="K",
                channel="ground-state vibrational progression",
                axis="energy_loss",
                x_unit="eV",
                signal="digitized intensity",
                y_unit="relative",
                source="SOLEIL SEXTANTS, AERHA",
                url="https://doi.org/10.1103/PhysRevA.103.022812",
                citation="L. Kjellsson et al., Phys. Rev. A 103, 022812 (2021), Fig. 3.",
                locator=f"Fig. 3 right, measured markers, rixs_n2.csv loss_eV and {column}",
                license="CC-BY-4.0",
                access="bundled",
                sha256=N2_SHA,
                processing="Digitized black markers. Subtract each trace's median below -0.4 eV. "
                "Signed figure units, no clipping, raw counts or cross-scan intensity scale.",
                conditions=dict(
                    incident_eV=energy,
                    scattering_deg=85,
                    incident_to_membrane_deg=45,
                    elastic_zero="source aligned",
                    phase="gas",
                    digitized=True,
                    pdf_sha256=PAPER_SHA,
                    hash_scope="digitized CSV",
                ),
            ),
            data[0],
            y,
        )


if __name__ == "__main__":
    import sys

    verify_asd(Path(sys.argv[1]))
