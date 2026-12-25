"""Build (or verify) ``src/atomx/data/atomx.db`` from the original sources.

Master generator for the atomx data layer.  Every dataset records its
provenance (source path, sha256, entry count) in the ``meta`` table so
the DB is replayable and auditable:

    python scripts_tmp/build_data_db.py            # (re)build atomx.db
    python scripts_tmp/build_data_db.py --check    # verify DB vs sources

Sources are parsed programmatically (no transcription): the FSE tables
from QEDMOD v7 ``fse_dat.f`` and the FMN WK coefficients from
``wk.f`` — the same parsers as ``gen_fse_tables.py`` / ``gen_wk_coeffs.py``,
which stay as the per-dataset reference scripts.  This builder is the
only writer of the DB.

Staged migration: as further tables move out of hard-coded Python
(mohr_se, nist_bethe_log, nuclear_structure, hyperfine_presets,
flambaum_ginges, ...), their builders are added here and the
corresponding shim modules stop carrying data.
"""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DB_PATH = REPO / "src/atomx/data/atomx.db"
QEDMOD = Path("/data/code/qedmod/qedmod_v7/f/potgen")

sys.path.insert(0, str(REPO / "scripts_tmp"))

from gen_fse_tables import parse_fse_tables  # noqa: E402
from gen_mohr_se import parse_mohr_se  # noqa: E402
from gen_nist_bethe_log import PDF_SHA256, PDF_URL, parse_nist_bethe_log  # noqa: E402
from gen_wk_coeffs import ASSIGN_RE, parse_fortran_real  # noqa: E402

FAC_COULOMB = Path("/data/code/fac/faclib/coulomb.c")

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    provenance TEXT NOT NULL,
    source_path TEXT,
    source_hash TEXT,
    generated_at TEXT,
    n_entries INTEGER
);
CREATE TABLE IF NOT EXISTS fse (
    dataset TEXT NOT NULL,
    z INTEGER NOT NULL,
    kappa INTEGER NOT NULL,
    n1 INTEGER NOT NULL,
    n2 INTEGER NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (dataset, z, kappa, n1, n2)
);
CREATE TABLE IF NOT EXISTS wk_coeff (
    name TEXT NOT NULL,
    i INTEGER NOT NULL,
    j INTEGER NOT NULL,
    k INTEGER NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (name, i, j, k)
);
CREATE TABLE IF NOT EXISTS mohr_se (
    dataset TEXT NOT NULL,
    k1 INTEGER NOT NULL,
    k2 INTEGER NOT NULL,
    k3 INTEGER NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (dataset, k1, k2, k3)
);
CREATE TABLE IF NOT EXISTS nist_bethe_log (
    n INTEGER NOT NULL,
    l INTEGER NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (n, l)
);
CREATE TABLE IF NOT EXISTS scalars (
    name TEXT PRIMARY KEY,
    value REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS isotope_props (
    group_name TEXT NOT NULL,
    isotope TEXT NOT NULL,
    prop TEXT NOT NULL,
    value REAL,
    value_text TEXT,
    PRIMARY KEY (group_name, isotope, prop)
);
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_fse():
    """FSE point-nucleus + FNS tables from QEDMOD v7 fse_dat.f."""
    pnt, fns = parse_fse_tables(QEDMOD / "fse_dat.f")
    rows = [("FSE_PNT",) + key + (v,) for key, v in sorted(pnt.items())]
    rows += [("FSE_FNS",) + key + (v,) for key, v in sorted(fns.items())]
    return {
        "dataset": "fse",
        "provenance": (
            "Shabaev-Tupitsyn-Yerokhin FSE tables (PRA 88, 012513 (2013)) "
            "as distributed with QEDMOD v7; kappa=-1 Bethe-log term "
            "subtracted with ACL=137.0359895 (1995 CODATA); holes preserved"
        ),
        "source_path": str(QEDMOD / "fse_dat.f"),
        "n_entries": len(rows),
        "fse_rows": rows,
    }


def source_wk():
    """FMN WK coefficients from QEDMOD v7 wk.f (literal overwrite
    semantics for the f(13..15,1) source typo)."""
    p = [0.0] * 36
    q = [0.0] * 16
    f = [[0.0] * 5 for _ in range(15)]
    a = [[[0.0] * 4 for _ in range(8)] for _ in range(4)]
    s = [[0] * 4 for _ in range(4)]
    n = 0
    for line in (QEDMOD / "wk.f").read_text().splitlines():
        m = ASSIGN_RE.match(line)
        if not m:
            continue
        name, i1, i2, i3, value = m.groups()
        n += 1
        if name == "p":
            p[int(i1)] = parse_fortran_real(value)
        elif name == "q":
            q[int(i1)] = parse_fortran_real(value)
        elif name == "f":
            f[int(i1) - 1][int(i2) - 1] = parse_fortran_real(value)
        elif name == "a":
            a[int(i1) - 1][int(i2)][int(i3) - 1] = parse_fortran_real(value)
        else:
            s[int(i1) - 1][int(i2) - 1] = int(float(value))
    rows = [("P", i, 0, 0, v) for i, v in enumerate(p)]
    rows += [("Q", i, 0, 0, v) for i, v in enumerate(q)]
    rows += [("F", i, j, 0, v) for i in range(15) for j, v in enumerate(f[i])]
    rows += [("A", i, j, k, v) for i in range(4) for j in range(8)
             for k, v in enumerate(a[i][j])]
    rows += [("S", i, j, 0, float(v)) for i in range(4)
             for j, v in enumerate(s[i])]
    return {
        "dataset": "wk_coeff",
        "provenance": (
            "Fainshtein-Manakov-Nekipelov WK approximation coefficients "
            "(J. Phys. B 23, 559 (1990)) parsed from QEDMOD v7 wk_init; "
            "literal overwrite semantics kept (q loop n=1..15; f(13..15,1) "
            "column typo)"
        ),
        "source_path": str(QEDMOD / "wk.f"),
        "n_entries": len(rows),
        "wk_rows": rows,
        "_assignments": n,
    }


def source_mohr_se():
    """Mohr/Indelicato F(Zα) + SD + Bethe-log tables from FAC coulomb.c.

    Key semantics (``k1, k2, k3``): ``z_grid``: (i, 0, 0) -> Z;
    ``sd_z_grid``: (j, 0, 0) -> Z; ``table``: (n, kappa, Z) -> F;
    ``sd_table``: (row, col, 0) -> F; ``bethe_log``: (i, 0, 0) -> ln k0.
    """
    d = parse_mohr_se(FAC_COULOMB)
    rows = [("z_grid", i, 0, 0, float(z))
            for i, z in enumerate(d["Z_GRID"])]
    rows += [("sd_z_grid", j, 0, 0, float(z))
             for j, z in enumerate(d["SD_Z_GRID"])]
    rows += [("table", nk[0], nk[1], z, v)
             for nk, tab in sorted(d["TABLE"].items())
             for z, v in sorted(tab.items())]
    rows += [("sd_table", i, j, 0, v)
             for i, row in enumerate(d["SD_TABLE"])
             for j, v in enumerate(row)]
    rows += [("bethe_log", i, 0, 0, v)
             for i, v in enumerate(d["BETHE_LOG"])]
    return {
        "dataset": "mohr_se",
        "provenance": (
            "Mohr/Indelicato hydrogenic self-energy F(Zα) (PRA 26, 2338 "
            "(1982); PRA 46, 4421 (1992); Theor. Chim. Acta 80, 207 "
            "(1991)) and Klarsfeld-Maquet Bethe logarithms, transcribed "
            "from FAC 1.1.x faclib/coulomb.c static arrays "
            "(_qed_za/_qed_se0/_qed_se1/_zd/_sd/_bethe); TABLE rows are "
            "round(se0 + se1, 5), the historical five-decimal transcription"
        ),
        "source_path": str(FAC_COULOMB),
        "n_entries": len(rows),
        "mohr_rows": rows,
    }


def source_nist_bethe_log():
    """Hydrogenic Bethe logarithms (n <= 200) from the NIST TN 1467 PDF.

    The PDF is downloaded on demand by the parser into a local cache and
    verified against the recorded sha256; it is not committed (pre-commit
    large-file gate), so ``source_path`` is the publication URL.
    """
    d = parse_nist_bethe_log()
    rows = [(n, l, v) for n, vals in sorted(d.items())
            for l, v in enumerate(vals)]
    return {
        "dataset": "nist_bethe_log",
        "provenance": (
            "Jentschura & Mohr, Bethe Logarithms for Rydberg States: "
            "Numerical Values for n <= 200 (NIST Technical Note 1467, "
            "2005); pdftotext -layout parse of the published PDF; "
            "historical importer semantics: float of the reconstructed "
            "scientific string (mantissa x 10**exp in float differs in "
            "7457 of 20100 entries and is NOT used)"
        ),
        "source_path": PDF_URL,
        "source_hash": PDF_SHA256,
        "n_entries": len(rows),
        "nist_rows": rows,
    }


def source_scalars():
    """Named scalar fit constants (stage 3).

    These have no machine-readable external source: they are literature
    transcriptions (FG PRA 72, 052115 (2005)) that lived as module-level
    constants in ``atomx.data.flambaum_ginges``.  This generator IS the
    transcription record; ``--check`` verifies the DB round-trip.
    """
    rows = [
        ("fg.B_LOW_FREQ_CONST", 0.074),       # FG eq. 9, B0
        ("fg.B_LOW_FREQ_LINEAR", 0.35),       # FG eq. 9, B1
        ("fg.A_HIGH_FREQ_COEFFS.0", 1.071),   # a0
        ("fg.A_HIGH_FREQ_COEFFS.1", -1.976),  # a2
        ("fg.A_HIGH_FREQ_COEFFS.2", -2.128),  # a3
        ("fg.A_HIGH_FREQ_COEFFS.3", 0.169),   # a4
        ("fg.A_HIGH_FREQ_Z_REF", 80.0),
        ("fg.A_CUTOFF_COEFF", 0.07),
        ("fg.WK_LEADING", 0.092),
        ("fg.WK_DENOM_SCALE", 1.62),
    ]
    return {
        "dataset": "scalars",
        "provenance": (
            "Flambaum & Ginges radiative-potential fit constants (Phys. "
            "Rev. A 72, 052115 (2005), arXiv:physics/0507067) transcribed "
            "from the paper; no machine-readable source — the generator "
            "carries the transcription and the DB is authoritative"
        ),
        "n_entries": len(rows),
        "scalar_rows": rows,
    }


def source_isotope_props():
    """Per-isotope small tables and light-element nuclear defaults (stage 3).

    ``nuclear_structure`` (Zemach radii / polarisabilities, CODATA 2022
    and cited literature), ``hyperfine_preset`` (empirically tuned rung
    fractions — see the shim docstring), and the DBSR_HF ``atoms_par``
    light-element ``nuclear_rrms_fm`` / ``nuclear_mass`` defaults
    (Angeli & Marinova 2013 radii for Z <= 10).  Literature transcriptions;
    this generator carries them, the DB is authoritative.
    """
    iso = [
        # (group, isotope, prop, value)
        ("nuclear_structure", "h1s", "zemach_radius_fm", 1.054),
        ("nuclear_structure", "h1s", "polarisability_fraction", 1.3e-6),
        ("nuclear_structure", "d1s", "zemach_radius_fm", 2.593),
        ("nuclear_structure", "d1s", "polarisability_fraction", 1.7e-6),
        ("nuclear_structure", "he3_1s", "zemach_radius_fm", 2.528),
        ("nuclear_structure", "he3_1s", "polarisability_fraction", 3.1e-6),
        ("hyperfine_preset", "h1s", "a_e_on", 1.0),
        ("hyperfine_preset", "h1s", "delta_qed_hf", -95.0e-6),
        ("hyperfine_preset", "h1s", "delta_recoil", -2.0e-6),
        ("hyperfine_preset", "h1s", "delta_nuc", -41.0e-6),
        ("hyperfine_preset", "d1s", "a_e_on", 1.0),
        ("hyperfine_preset", "d1s", "delta_qed_hf", -95.0e-6),
        ("hyperfine_preset", "d1s", "delta_recoil", -0.5e-6),
        ("hyperfine_preset", "d1s", "delta_nuc", -138.0e-6),
        ("hyperfine_preset", "he3_1s", "a_e_on", 1.0),
        ("hyperfine_preset", "he3_1s", "delta_qed_hf", -95.0e-6),
        ("hyperfine_preset", "he3_1s", "delta_recoil", -4.0e-5),
        ("hyperfine_preset", "he3_1s", "delta_nuc", -210.0e-6),
    ]
    rrms = {1: 0.8783, 2: 1.6755, 3: 2.5890, 4: 2.5190, 5: 2.4277,
            6: 2.4702, 7: 2.5582, 8: 2.6991, 9: 2.8976, 10: 3.0055}
    mass = {1: 1, 2: 4, 3: 7, 4: 9, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19,
            10: 20}
    iso += [("nuclear_rrms_fm", str(z), "value", v) for z, v in rrms.items()]
    iso += [("nuclear_mass", str(z), "value", float(a))
            for z, a in mass.items()]

    # Nuclear moments (Stone 2014/2019 + NIST): I, mu_I, Q, mass_u,
    # r_rms_fm numeric; the label goes to the value_text column.
    # (Z, A, I, mu_I, Q, name, mass_u, r_rms_fm)
    moments = [
        (1, 1, 0.5, +2.7928474, 0.0, "H-1", 1.00782503207, 0.8783),
        (1, 2, 1.0, +0.857438, +0.0028, "H-2 (D)", 2.01410177812, 2.1421),
        (2, 3, 0.5, -2.127625, 0.0, "He-3", 3.01602932197, 1.9661),
        (3, 6, 1.0, +0.822047, -0.000806, "Li-6", 0.0, 0.0),
        (3, 7, 1.5, +3.256427, -0.0406, "Li-7", 0.0, 0.0),
        (4, 9, 1.5, -1.17749, +0.0529, "Be-9", 0.0, 0.0),
        (5, 11, 1.5, +2.688649, +0.0407, "B-11", 0.0, 0.0),
        (6, 13, 0.5, +0.702412, 0.0, "C-13", 0.0, 0.0),
        (7, 14, 1.0, +0.4037610, +0.0200, "N-14", 0.0, 0.0),
        (8, 17, 2.5, -1.89380, -0.0255, "O-17", 0.0, 0.0),
        (9, 19, 0.5, +2.628868, 0.0, "F-19", 0.0, 0.0),
        (11, 23, 1.5, +2.217656, +0.1006, "Na-23", 0.0, 0.0),
        (13, 27, 2.5, +3.641507, +0.1466, "Al-27", 0.0, 0.0),
        (15, 31, 0.5, +1.13160, 0.0, "P-31", 0.0, 0.0),
        (19, 39, 1.5, +0.3914662, +0.0585, "K-39", 0.0, 0.0),
        # M9 (review 2026-09-19): ⁶³Cu fixed to Stone 2019 (+2.2233(3) μ_N).
        (29, 63, 1.5, +2.2233, -0.220, "Cu-63", 0.0, 0.0),
        (37, 85, 2.5, +1.3533515, +0.2766, "Rb-85", 0.0, 0.0),
        (37, 87, 1.5, +2.7512932, +0.1335, "Rb-87", 0.0, 0.0),
        (47, 107, 0.5, -0.11368, 0.0, "Ag-107", 0.0, 0.0),
        # M9 (review 2026-09-19): ¹³³Cs fixed to Stone 2019 (+2.58202503(70)).
        (55, 133, 3.5, +2.58202503, -0.00355, "Cs-133", 0.0, 0.0),
        (79, 197, 1.5, +0.148158, +0.547, "Au-197", 0.0, 0.0),
        (80, 199, 0.5, +0.5058855, 0.0, "Hg-199", 0.0, 0.0),
        (81, 205, 0.5, +1.638214, 0.0, "Tl-205", 0.0, 0.0),
        (82, 207, 0.5, +0.592583, 0.0, "Pb-207", 0.0, 0.0),
    ]
    for Z, A, I, mu, Q, name, mass_u, r_rms in moments:
        key = f"{Z}:{A}"
        iso += [
            ("nuclear_moment", key, "I", float(I)),
            ("nuclear_moment", key, "mu_I", float(mu)),
            ("nuclear_moment", key, "Q", float(Q)),
            ("nuclear_moment", key, "mass_u", float(mass_u)),
            ("nuclear_moment", key, "r_rms_fm", float(r_rms)),
            ("nuclear_moment", key, "name", name),
        ]
    # Default isotopes (most abundant with I != 0).
    default_a = {1: 1, 2: 3, 3: 7, 4: 9, 5: 11, 6: 13, 7: 14, 8: 17, 9: 19,
                 11: 23, 13: 27, 15: 31, 19: 39, 29: 63, 37: 87, 47: 107,
                 55: 133, 79: 197, 80: 199, 81: 205, 82: 207}
    iso += [("default_isotope_A", str(z), "value", float(a))
            for z, a in default_a.items()]
    return {
        "dataset": "isotope_props",
        "provenance": (
            "nuclear_structure: CODATA 2022 + Friar & Sick PRC 88, 034003 "
            "(2013) + Carlson et al. PRL 107, 020401 (2011); "
            "hyperfine_preset: Karshenboim Phys. Rep. 422, 1 (2005) rung "
            "decomposition, empirically tuned per shim docstring; "
            "nuclear_rrms_fm/nuclear_mass: DBSR_HF atoms_par (Angeli & "
            "Marinova 2013 radii, Z<=10); nuclear_moment/default_isotope_A: "
            "Stone IAEA INDC(NDS)-0658 (2014) & -0794 (2019) + NIST ASD. "
            "Literature transcriptions; generator carries them, DB "
            "authoritative"
        ),
        "n_entries": len(iso),
        "isotope_rows": iso,
    }


SOURCES = (source_fse, source_wk, source_mohr_se, source_nist_bethe_log,
           source_scalars, source_isotope_props)


def build() -> None:
    import datetime

    tmp = Path(tempfile.mkstemp(suffix=".db", dir=DB_PATH.parent)[1])
    try:
        con = sqlite3.connect(tmp)
        con.executescript(SCHEMA)
        for src in SOURCES:
            data = src()
            if data.get("source_path"):
                h = data.get("source_hash") or sha256(Path(data["source_path"]))
            else:
                h = data.get("source_hash", "self-transcribed")
            if "fse_rows" in data:
                con.executemany(
                    "INSERT INTO fse (dataset, z, kappa, n1, n2, value)"
                    " VALUES (?,?,?,?,?,?)", data["fse_rows"])
            if "wk_rows" in data:
                con.executemany(
                    "INSERT INTO wk_coeff (name, i, j, k, value)"
                    " VALUES (?,?,?,?,?)", data["wk_rows"])
            if "mohr_rows" in data:
                con.executemany(
                    "INSERT INTO mohr_se (dataset, k1, k2, k3, value)"
                    " VALUES (?,?,?,?,?)", data["mohr_rows"])
            if "nist_rows" in data:
                con.executemany(
                    "INSERT INTO nist_bethe_log (n, l, value)"
                    " VALUES (?,?,?)", data["nist_rows"])
            if "scalar_rows" in data:
                con.executemany(
                    "INSERT INTO scalars (name, value) VALUES (?,?)",
                    data["scalar_rows"])
            if "isotope_rows" in data:
                con.executemany(
                    "INSERT INTO isotope_props (group_name, isotope, prop,"
                    " value, value_text) VALUES (?,?,?,?,?)",
                    [(g, iso, prop,
                      v if isinstance(v, float) else None,
                      v if isinstance(v, str) else None)
                     for g, iso, prop, v in data["isotope_rows"]])
            con.execute(
                "INSERT INTO meta (key, provenance, source_path, source_hash,"
                " generated_at, n_entries) VALUES (?,?,?,?,?,?)",
                (data["dataset"], data["provenance"],
                 data.get("source_path"), h,
                 datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 data["n_entries"]))
            print(f"{data['dataset']}: {data['n_entries']} entries "
                  f"(sha256 {h[:12]}...)")
        con.execute(
            "INSERT INTO meta (key, provenance, n_entries)"
            " VALUES ('schema_version', 'data-layer schema version', ?)",
            (SCHEMA_VERSION,))
        con.commit()
        con.close()
        tmp.replace(DB_PATH)
        print(f"wrote {DB_PATH}")
    finally:
        if tmp.exists():
            tmp.unlink()


def check() -> int:
    """Verify DB contents against a fresh parse of every source."""
    import atomx.data.db as db

    failures = 0
    data = source_fse()
    db_pnt = db.load_dict_table("FSE_PNT")
    db_fns = db.load_dict_table("FSE_FNS")
    expected = {}
    for row in data["fse_rows"]:
        expected.setdefault(row[0], {})[row[1:5]] = row[5]
    for ds, got in (("FSE_PNT", db_pnt), ("FSE_FNS", db_fns)):
        exp = expected[ds]
        if got != exp:
            missing = set(exp) - set(got)
            extra = set(got) - set(exp)
            diffs = {k for k in set(exp) & set(got) if exp[k] != got[k]}
            print(f"FAIL {ds}: missing {len(missing)}, extra {len(extra)}, "
                  f"value diffs {len(diffs)}")
            failures += 1
        else:
            print(f"OK   {ds}: {len(exp)} entries identical")

    data = source_wk()
    got = db.load_wk_coeffs()
    exp = {"P": [0.0] * 36, "Q": [0.0] * 16,
           "F": [[0.0] * 5 for _ in range(15)],
           "A": [[[0.0] * 4 for _ in range(8)] for _ in range(4)],
           "S": [[0] * 4 for _ in range(4)]}
    for name, i, j, k, v in data["wk_rows"]:
        if name == "P":
            exp["P"][i] = v
        elif name == "Q":
            exp["Q"][i] = v
        elif name == "F":
            exp["F"][i][j] = v
        elif name == "A":
            exp["A"][i][j][k] = v
        else:
            exp["S"][i][j] = int(v)
    if got != exp:
        print("FAIL wk_coeff mismatch")
        failures += 1
    else:
        print(f"OK   wk_coeff: {len(data['wk_rows'])} entries identical")

    data = source_mohr_se()
    got = db.load_mohr_se()
    exp = {
        "Z_GRID": None, "TABLE": None, "SD_Z_GRID": None,
        "SD_TABLE": None, "BETHE_LOG": None,
    }
    z_grid: dict[int, float] = {}
    sd_z_grid: dict[int, float] = {}
    table: dict[tuple[int, int], dict[int, float]] = {}
    sd: dict[tuple[int, int], float] = {}
    bethe: dict[int, float] = {}
    for ds, k1, k2, k3, v in data["mohr_rows"]:
        if ds == "z_grid":
            z_grid[k1] = v
        elif ds == "sd_z_grid":
            sd_z_grid[k1] = v
        elif ds == "table":
            table.setdefault((k1, k2), {})[k3] = v
        elif ds == "sd_table":
            sd[(k1, k2)] = v
        else:
            bethe[k1] = v
    exp["Z_GRID"] = tuple(int(z_grid[i]) for i in sorted(z_grid))
    exp["TABLE"] = table
    exp["SD_Z_GRID"] = tuple(int(sd_z_grid[j]) for j in sorted(sd_z_grid))
    n_sd = max(i for i, _ in sd) + 1
    m_sd = max(j for _, j in sd) + 1
    exp["SD_TABLE"] = tuple(tuple(sd[(i, j)] for j in range(m_sd))
                            for i in range(n_sd))
    exp["BETHE_LOG"] = tuple(bethe[i] for i in sorted(bethe))
    if got != exp:
        bad = [k for k in exp if got[k] != exp[k]]
        print(f"FAIL mohr_se mismatch in {bad}")
        failures += 1
    else:
        print(f"OK   mohr_se: {data['n_entries']} entries identical")

    data = source_nist_bethe_log()
    got = db.load_nist_bethe_log()
    exp = {n: tuple(v) for n, v in parse_rows_nist(data["nist_rows"])}
    if got != exp:
        print("FAIL nist_bethe_log mismatch")
        failures += 1
    else:
        print(f"OK   nist_bethe_log: {data['n_entries']} entries identical")

    data = source_scalars()
    got = db.load_scalars()
    exp = dict(data["scalar_rows"])
    if got != exp:
        bad = {k for k in exp if got.get(k) != exp[k]}
        print(f"FAIL scalars mismatch: {sorted(bad)}")
        failures += 1
    else:
        print(f"OK   scalars: {data['n_entries']} entries identical")

    data = source_isotope_props()
    got = db.load_isotope_props()
    exp: dict = {}
    for g, iso, prop, v in data["isotope_rows"]:
        exp.setdefault(g, {}).setdefault(iso, {})[prop] = v
    if got != exp:
        bad = sorted(k for k in exp if got.get(k) != exp[k])
        print(f"FAIL isotope_props mismatch in {bad}")
        failures += 1
    else:
        print(f"OK   isotope_props: {data['n_entries']} entries identical")
    print("check:", "FAILED" if failures else "all datasets identical")
    return failures


def parse_rows_nist(rows):
    d: dict[int, dict[int, float]] = {}
    for n, l, v in rows:
        d.setdefault(n, {})[l] = v
    return [(n, tuple(d[n][l] for l in sorted(d[n]))) for n in sorted(d)]


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(1 if check() else 0)
    build()
