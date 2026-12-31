"""Individually reviewed ASD observed vacuum wavelengths, no Ritz replacements."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FACTS = Path(__file__).resolve().parents[2] / "docs/nist_causal/gw_lines.json"
DIGEST = "ebdfa8fcf6b84544ae5709dafba867a09236444318f5bea85fe0a753c4f998d6"
SPECIES = {
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    11: "Na",
    12: "Mg",
    13: "Al",
    16: "S",
    18: "Ar",
    10: "Ne",
}


def extract(folder):
    """Read local exports. Keep recommended f values separate from observations."""
    lines = {}
    for z, symbol in SPECIES.items():
        charge = z - 2 if z != 10 else 0
        path = folder / f"asd.{z:03d}{charge:03d}.tsv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hits = []
        for r in csv.DictReader(path.read_text().splitlines(), delimiter="\t"):
            if (
                not r["obs_wl_vac(nm)"]
                or not r["line_ref"]
                or r["J_i"] != "0"
                or r["J_k"] != "1"
            ):
                continue
            if z == 10:
                if r["conf_i"] != "2s2.2p6" or r["conf_k"] not in (
                    "2s2.2p5.(2P*<1/2>).3s",
                    "2s2.2p5.(2P*<3/2>).3s",
                ):
                    continue
            elif (
                r["conf_i"] != "1s2"
                or r["conf_k"] not in ("1s.2p", "1s.3p")
                or r["term_k"] != "1P*"
            ):
                continue
            hits.append(r)
        if len(hits) != 2:
            raise ValueError(f"ambiguous {symbol}")
        for i, r in enumerate(sorted(hits, key=lambda r: -float(r["obs_wl_vac(nm)"]))):
            key = f"asd-{symbol.lower()}-{charge}-{i + 1}"
            lines[key] = dict(
                element=symbol,
                Z=z,
                charge=charge,
                table=path.name,
                sha256=digest,
                observed_nm=r["obs_wl_vac(nm)"],
                unc_nm=r.get("unc_obs_wl") or None,
                ref=r["line_ref"],
                lower=r["ID_i"],
                upper=r["ID_k"],
                transition=f"{r['conf_i']} {r['term_i']} J=0 -> {r['conf_k']} {r['term_k']} J=1",
                recommended_f=r["fik"] or None,
                tp_ref=r["tp_ref"] or None,
            )
    return lines


def reviewed():
    raw = FACTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("changed ASD measurements")
    return json.loads(raw)


def iter_records():
    for key, line in reviewed().items():
        name = (
            f"{line['element']} {line['charge']}+ "
            if line["charge"]
            else line["element"] + " I "
        )
        meta = dict(
            id=key,
            scan_id=key,
            kind="line",
            technique="Atomic E1",
            material=name.strip(),
            element=line["element"],
            edge=line["transition"],
            channel="observed",
            axis="wavelength",
            x_unit="nm",
            signal="position",
            y_unit="none",
            license="unverified",
            access="bundled",
            source="NIST Atomic Spectra Database",
            url="https://physics.nist.gov/PhysRefData/ASD/lines_form.html",
            citation=f"NIST ASD, {name}{line['transition']}, {line['ref']}.",
            locator=f"{line['table']} {line['lower']} -> {line['upper']}, obs_wl_vac(nm)",
            sha256=line["sha256"],
            conditions={
                k: line[k] for k in ("Z", "charge", "lower", "upper", "ref", "unc_nm")
            },
            processing="Observed vacuum wavelength only. No Ritz value or tabulated intensity.",
        )
        yield meta, np.array([float(line["observed_nm"])]), None


if __name__ == "__main__":
    import sys

    print(json.dumps(extract(Path(sys.argv[1])), indent=2, sort_keys=True))
