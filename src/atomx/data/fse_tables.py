"""FSE self-energy matrix-element tables (Shabaev–Tupitsyn–Yerokhin).

LAZY SHIM over :mod:`atomx.data.db` — the tabulated values live in
``atomx/data/atomx.db`` (generated from the QEDMOD v7 source
``f/potgen/fse_dat.f`` by ``scripts_tmp/build_data_db.py``; see the
``meta`` table for the source sha256).  The module-level names
(``ACL``, ``FSE_PNT``, ``FSE_FNS``) are materialised from the DB on
first access, so importers keep working unchanged.

Reference: V. M. Shabaev, I. I. Tupitsyn, V. A. Yerokhin,
Phys. Rev. A 88, 012513 (2013); tables as distributed with
QEDMOD v7 (Comput. Phys. Commun. 189, 175 (2015)).

Storage convention (identical to the Fortran source):
* keys are ``(z, kappa, n1, n2)``; missing keys are the
  interpolation ``holes`` (treated as absent, not zero,
  by the ported Newton interpolation).
* for ``kappa == -1`` the term ``(4/3)*(-2)*ln(z/ACL)``
  is SUBTRACTED in the table (``ACL = 137.0359895``, the
  1995 CODATA c used by QEDMOD v7) and must be added back
  after interpolation - see ``atomx.corrections.qedmod.fse``.
"""

from atomx.data import db

ACL = 137.0359895


def __getattr__(name):
    if name == "FSE_PNT":
        return db.load_dict_table("FSE_PNT")
    if name == "FSE_FNS":
        return db.load_dict_table("FSE_FNS")
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")
