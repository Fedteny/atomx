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
from gen_wk_coeffs import ASSIGN_RE, parse_fortran_real  # noqa: E402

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


SOURCES = (source_fse, source_wk)


def build() -> None:
    import datetime

    tmp = Path(tempfile.mkstemp(suffix=".db", dir=DB_PATH.parent)[1])
    try:
        con = sqlite3.connect(tmp)
        con.executescript(SCHEMA)
        for src in SOURCES:
            data = src()
            h = sha256(Path(data["source_path"]))
            if "fse_rows" in data:
                con.executemany(
                    "INSERT INTO fse (dataset, z, kappa, n1, n2, value)"
                    " VALUES (?,?,?,?,?,?)", data["fse_rows"])
            if "wk_rows" in data:
                con.executemany(
                    "INSERT INTO wk_coeff (name, i, j, k, value)"
                    " VALUES (?,?,?,?,?)", data["wk_rows"])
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
    print("check:", "FAILED" if failures else "all datasets identical")
    return failures


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(1 if check() else 0)
    build()
