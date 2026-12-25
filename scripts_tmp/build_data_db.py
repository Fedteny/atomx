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


SOURCES = (source_fse, source_wk, source_mohr_se, source_nist_bethe_log)


def build() -> None:
    import datetime

    tmp = Path(tempfile.mkstemp(suffix=".db", dir=DB_PATH.parent)[1])
    try:
        con = sqlite3.connect(tmp)
        con.executescript(SCHEMA)
        for src in SOURCES:
            data = src()
            h = data.get("source_hash") or sha256(Path(data["source_path"]))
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
            con.execute(
                "INSERT INTO meta (key, provenance, source_path, source_hash,"
                " generated_at, n_entries) VALUES (?,?,?,?,?,?)",
                (data["dataset"], data["provenance"], data["source_path"],
                 h, datetime.datetime.now(datetime.timezone.utc).isoformat(),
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
