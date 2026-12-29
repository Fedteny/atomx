#!/usr/bin/env python3
"""Validate dynamic screening (shake-up sidebands) against the hold-out scans.

For each CI case, take the static-kappa atomx_FP-Aci npz, attach Poisson
sidebands at charge-fluctuation quantum Omega with S = 1/2 ln(eps_0/eps_inf)
from literature dielectric constants, and rescore with the frozen convention.

Omega grid: the naive O-2p-on-site minus TM-3d-centroid estimate from the
ABACUS H(R) returns ~0 eV (bare on-site levels are aligned by construction;
the Mott gap lives in U and off-site hybridization, not the on-site
difference), so the LMCT pole is scanned over {3, 6, 9, 12} eV -- the
physically plausible range for oxide L-edge shake-up satellites. If the
conclusion is Omega-robust it is not a fit; if it flips with Omega that is
itself the finding. Sensitivity to the dielectric ratio (1.5, 2, 3) is
reported alongside. metallic_iron is excluded (eps_0 diverges for a metal;
the A80 free-ion curve is a different model class).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS, theory_curves  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402

from atomx.embedding.dynamic_screening import screening_strength, shake_convolve  # noqa: E402

OUT = ROOT / "output" / "fp_xas"
RUNS = Path("/data/runs/abacus_l23")

#: (compound, run subdir, TM symbol): cases with a static FP-Aci npz.
CASES = {
    "rutile-TiO2": ("rutile-TiO2", "Ti"),
    "a-Fe2O3": ("a-Fe2O3", "Fe"),
    "NiO": ("NiO", "Ni"),
    "CuO": ("CuO", "Cu"),
    "fayalite": ("fayalite", "Fe"),
    "lepidocrocite": ("lepidocrocite", "Fe"),
    "iron_sulfate": ("iron_sulfate", "Fe"),
    "LiCoO2": ("LiCoO2", "Co"),
}
#: Literature dielectric constants (eps_0 static, eps_inf optical), rounded;
#: sources: typical handbook/literature values for these compounds, +-30 %.
EPS = {
    "rutile-TiO2": (110.0, 7.0),   # anisotropic, eps_0 ~100-170, eps_inf ~6.7-7.4
    "a-Fe2O3": (20.0, 5.6),        # eps_0 12-25 (anisotropic), eps_inf ~5.3-6.1
    "NiO": (9.8, 5.5),
    "CuO": (10.0, 6.0),            # eps_0 7.5-18 anisotropic
    "fayalite": (8.0, 3.4),        # olivine eps_inf ~2.7-3.6 (Fe2SiO4 n~1.83)
    "lepidocrocite": (10.0, 5.3),  # goethite-family eps_inf ~5 (n~2.3)
    "iron_sulfate": (5.0, 2.6),    # sulfate n~1.55-1.6
    "LiCoO2": (9.0, 4.9),          # eps_inf ~4.6-5.1 (n~2.15-2.25)
}
RATIO_GRID = (1.5, 2.0, 3.0)
OMEGA_GRID = (3.0, 6.0, 9.0, 12.0)


def onsite_mean(run_dir: Path, symbol: str, L: int) -> float:
    """Mean on-site diagonal of all (zeta, m) basis functions of species/L."""
    from atomx.embedding.abacus_hr import parse_layout, read_csr

    out = next(run_dir.glob("OUT.*"))
    orb_dir = None
    import re
    m = re.search(r"^\s*orbital_dir\s+(\S+)", (run_dir / "INPUT").read_text(), re.M)
    if m:
        orb_dir = Path(m.group(1))
    layout = parse_layout(run_dir / "STRU", orb_dir if orb_dir else run_dir)
    H0 = read_csr(next(out.glob("data-HR-sparse_SPIN0.csr")))[(0, 0, 0)]
    idx = [i for i, (_a, sp, l, _z, _m) in enumerate(layout.labels) if sp == symbol and l == L]
    if not idx:
        raise ValueError(f"no {symbol} L={L} basis in {run_dir}")
    return float(np.mean([H0[i, i].real for i in idx]))


def lmct_pole(compound: str) -> float:
    """O-2p on-site minus TM-3d centroid, eV (LMCT excitation estimate)."""
    sub, tm = CASES[compound]
    d = RUNS / sub
    return onsite_mean(d, "O", 1) - onsite_mean(d, tm, 2)


def region_r(grid, a, b, lo, hi):
    m = (grid >= lo) & (grid <= hi)
    if m.sum() < 20 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(np.corrcoef(a[m], b[m])[0, 1])


def score_variant(E_x, mu_x, om, mu, w, compound, S, omegab):
    E_th = om + ATOMX_L3_REF[compound]  # same anchored placement as the registry
    mu_th = mu if S == 0.0 else shake_convolve(om, mu, S=S, omega_b_eV=omegab)
    res = score_against(E_x, mu_x, E_th, mu_th, w)
    g2, a2, b2 = res["_curves"]
    out = {"r_all": res["pearson_r"]}
    for key, lo, hi in (("r_l3", *w["l3"]), ("r_l2", *w["l2"])):
        out[key] = region_r(g2, a2, b2, lo, hi)
    return out


def main() -> None:
    exps = {(e["compound"], e["label"]): e for e in EXPERIMENTS}
    # variant -> list of r_all
    agg: dict[str, list] = {}
    sat_agg: dict[str, list] = []
    best_dump: dict[str, dict] = {}
    for compound in CASES:
        zf = OUT / f"atomx_FP-Aci_{compound}.npz"
        if not zf.exists():
            print(f"{compound}: no static npz, skip")
            continue
        z = np.load(zf)
        om, mu = z["omega"], z["mu"]
        eps0, epsinf = EPS[compound]
        s_lit = screening_strength(eps0, epsinf)
        scans = [e for (c, _l), e in exps.items() if c == compound]
        for e in scans:
            w = WINDOWS[compound]
            if e["kind"] == "f2":
                w = {**w, "post": (734.0, 745.0)}
            E_raw, mu_raw = e["loader"]()
            scan = extract(E_raw, mu_raw, w, label=e["label"], source=e["source"])
            E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
            row: dict[str, dict] = {}
            row["static"] = score_variant(E_x, mu_x, om, mu, w, compound, 0.0, 1.0)
            row[f"lit(Om6)"] = score_variant(E_x, mu_x, om, mu, w, compound, s_lit, 6.0)
            for ob in OMEGA_GRID:
                row[f"S={s_lit:.2f},Om={ob:.0f}"] = score_variant(
                    E_x, mu_x, om, mu, w, compound, s_lit, ob)
            for g in RATIO_GRID:
                s_g = screening_strength(epsinf * g, epsinf)
                row[f"S={s_g:.2f},Om=6"] = score_variant(E_x, mu_x, om, mu, w, compound, s_g, 6.0)
            for tag, r in row.items():
                agg.setdefault(tag, []).append(r["r_all"])
                if r["r_l3"] is not None:
                    sat_agg.append((tag, compound, r["r_all"] - row["static"]["r_all"]))
            best_dump[f"{compound}|{e['label']}"] = {t: r["r_all"] for t, r in row.items()}
            deltas = "  ".join(f"{t}:{r['r_all'] - row['static']['r_all']:+.4f}"
                               for t, r in row.items() if t != "static")
            print(f"{compound:<14s}{e['label']:<22s} S_lit={s_lit:.2f}  {deltas}")
        # persist the representative dynamic curve (literature S, Omega = 6 eV)
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        meta.update({"dynamic_screening": "plasmon-pole shake-up", "S": s_lit,
                     "omega_b_eV": 6.0, "eps_0": eps0, "eps_inf": epsinf,
                     "base_model": meta.get("model", "FP-Aci"),
                     "model": "FP-Ady", "omega_LMCT_note":
                         "naive onsite estimate ~0 eV; Omega=6 eV representative grid point"})
        mu_dyn = shake_convolve(om, mu, S=s_lit, omega_b_eV=6.0)
        np.savez(OUT / f"atomx_FP-Ady_{compound}.npz", omega=om, mu=mu_dyn,
                 meta=json.dumps(meta, default=float))
    print("\n=== mean r_all per variant (delta vs static) ===")
    base = np.mean(agg["static"])
    print(f"{'static':<28s} {base:.4f}")
    for tag, vals in agg.items():
        if tag != "static":
            print(f"{tag:<28s} {np.mean(vals):.4f}  d={np.mean(vals) - base:+.4f}")
    Path("/tmp/shakeup_variants.json").write_text(json.dumps(best_dump, indent=1))


if __name__ == "__main__":
    main()
