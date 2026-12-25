"""Parse the Mohr/Indelicato self-energy tables from FAC coulomb.c.

Reference extractor for the ``mohr_se`` dataset of ``atomx.db`` (see
``scripts_tmp/build_data_db.py``).  FAC 1.1.x ``faclib/coulomb.c`` carries
the tabulation as static C arrays:

* ``_qed_za[112]``   — fine Z grid (1..110, 115, 120)
* ``_qed_se0[4][112]`` — point-nucleus F(Zα) for 1s, 2s, 2p-, 2p+
* ``_qed_se1[4][112]`` — finite-Fermi-radius correction
* ``_zd[14]`` / ``_sd[19][14]`` — coarse grid + n<=5 table
* ``_bethe[36]``     — Klarsfeld-Maquet Bethe logarithms (n<=8)

The static initialisers carry full double precision, and the historical
programmatic transcription into ``data/mohr_se.py`` applied one
transformation to the K/L-shell table: ``TABLE = round(se0 + se1, 5)``
in float64 — the source prints five decimals, and the historical
generator rounded the sum to that precision.  ``_sd`` and ``_bethe``
were copied at full parsed precision.  All three blocks verified
bit-identical entry-by-entry (448 + 266 + 36) at migration.
``build_data_db.py --check`` re-derives the same values from the C source
on demand.

Usage::

    python scripts_tmp/gen_mohr_se.py [path/to/coulomb.c]

Prints per-block counts and a few spot anchors.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT_SRC = Path("/data/code/fac/faclib/coulomb.c")

_NUM = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")

#: (n, kappa) row order of the FAC ``_sd`` table (its comments label the
#: rows 1s+, 2s+, 2p-, 2p+, 3s+, ... 5d+; the identity is structural).
SD_ROWS: tuple[tuple[int, int], ...] = (
    (1, -1), (2, -1), (2, 1), (2, -2), (3, -1),
    (3, 1), (3, -2), (3, 2), (3, -3), (4, -1),
    (4, 1), (4, -2), (4, 2), (4, -3), (5, -1),
    (5, 1), (5, -2), (5, 2), (5, -3),
)

#: K/L-shell (n, kappa) rows of ``TABLE`` in FAC ``_qed_se0/_qed_se1`` order.
TABLE_ROWS: tuple[tuple[int, int], ...] = ((1, -1), (2, -1), (2, 1), (2, -2))


def _block(src: str, decl: str, terminator: str) -> str:
    i = src.index(decl)
    j = src.index(terminator, i)
    return src[i:j]


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM.findall(text)]


def parse_mohr_se(src_path: Path = DEFAULT_SRC) -> dict:
    """Extract the full mohr_se dataset from FAC coulomb.c."""
    src = src_path.read_text()

    z_grid = [int(z) for z in _numbers(_block(src, "static double _qed_za[112]", ";"))[1:]]
    assert len(z_grid) == 112, len(z_grid)

    def grid2(name: str) -> list[list[float]]:
        # The array ends ``...lastval}};`` — the first of the two closing
        # braces terminates the final row, so include it in the block.
        block = _block(src, f"static double {name}[4][112]", "}};") + "}"
        rows = [[float(v) for v in _numbers(m.group(1))]
                for m in re.finditer(r"\{(.*?)\}", block, re.S)]
        assert len(rows) == 4 and all(len(r) == 112 for r in rows), name
        return rows

    se0 = grid2("_qed_se0")
    se1 = grid2("_qed_se1")

    # The historical transcription: %.6g of (se0 + se1), keyed by int Z.
    table: dict[tuple[int, int], dict[int, float]] = {}
    for r, nk in enumerate(TABLE_ROWS):
        table[nk] = {z: round(se0[r][j] + se1[r][j], 5)
                     for j, z in enumerate(z_grid)}

    sd_z_grid = [int(z) for z in _numbers(
        _block(src, "static double _zd[14]", ";"))[1:]]
    assert len(sd_z_grid) == 14, sd_z_grid

    sd_block = _block(src, "static double _sd[19][14]", "}};") + "}}"
    sd_raw = [[float(v) for v in _numbers(m.group(1))]
              for m in re.finditer(r"\{(.*?)\}", sd_block, re.S)]
    assert len(sd_raw) == 19 and all(len(r) == 14 for r in sd_raw), (
        len(sd_raw), [len(r) for r in sd_raw])
    sd_table = tuple(tuple(row) for row in sd_raw)

    bethe_raw = _numbers(_block(src, "static double _bethe[36]", ";"))[1:]
    assert len(bethe_raw) == 36, len(bethe_raw)
    bethe_log = tuple(bethe_raw)

    return {
        "Z_GRID": tuple(z_grid),
        "TABLE": table,
        "SD_Z_GRID": tuple(sd_z_grid),
        "SD_ROWS": SD_ROWS,
        "SD_TABLE": sd_table,
        "BETHE_LOG": bethe_log,
    }


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    d = parse_mohr_se(src)
    n_tab = sum(len(v) for v in d["TABLE"].values())
    print(f"Z_GRID {len(d['Z_GRID'])} TABLE {n_tab} "
          f"SD {len(d['SD_TABLE'])}x{len(d['SD_TABLE'][0])} "
          f"BETHE {len(d['BETHE_LOG'])}")
    print("anchors:",
          d["TABLE"][(1, -1)][1], d["TABLE"][(1, -1)][92],
          d["SD_TABLE"][0][0], d["SD_TABLE"][18][13], d["BETHE_LOG"][0])


if __name__ == "__main__":
    main()
