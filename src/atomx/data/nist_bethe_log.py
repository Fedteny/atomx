"""Hydrogenic Bethe logarithms from NIST Technical Note 1467.

LAZY SHIM over :mod:`atomx.data.db` — the tabulated values live in
``atomx/data/atomx.db`` (generated from the published PDF by
``scripts_tmp/build_data_db.py``, which downloads and sha256-verifies it;
see the ``meta`` table).  ``BETHE_LOG_NIST`` is materialised from the DB
on first access, so importers keep working unchanged.

Original module header follows.

Jentschura and Mohr, Bethe Logarithms for Rydberg States: Numerical
Values for n <= 200 (2005). Source: https://qedtheory.org/wp-content/uploads/2021/01/values.pdf
PDF SHA-256: 88bc1448d1b5fbca1a1948ce99b89f4e471375a948af13a40bea138751e85114

All 20,100 published (n,l) values are retained. Reproduce with
scripts/import_complete_bethe_log.py using pdftotext -layout output
(superseded by scripts_tmp/gen_nist_bethe_log.py, same semantics).
"""

from atomx.data import db


def __getattr__(name):
    if name == "BETHE_LOG_NIST":
        return db.load_nist_bethe_log()
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")
