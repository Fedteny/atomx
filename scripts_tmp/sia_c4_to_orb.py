#!/usr/bin/env python3
"""Convert SIAB-SA ORBITAL_RESULTS.txt (spherical-Bessel C4 coefficients) to the
legacy ABACUS mesh .orb format readable by module_ao (LCAO basis path of 3.7).

R(r) = sum_n C4[n] * j_l(q_n r),  q_n = n-th positive zero of j_l, scaled by 1/rcut.

Usage: sia_c4_to_orb.py ORBITAL_RESULTS.txt OUT.orb [symbol] [ecut_Ry]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import spherical_jn

DR = 0.01  # uniform mesh, matches ABACUS .orb convention


def parse_results(path: Path):
    text = path.read_text()
    ecut_ha = float(re.search(r"^\s*(\S+)\s+Energy cutoff\(Hartree", text, re.M).group(1))
    rcut = float(re.search(r"^\s*(\S+)\s+rcut \(a.u.\)", text, re.M).group(1))
    ne = int(re.search(r"^\s*(\d+)\s+eigenvalue number", text, re.M).group(1))
    spill = re.search(r"Average Spillage Value\s*\n\s*\d+\s+(\S+)", text).group(1)
    label = re.search(r"^\s*(\S+)\s+Atom Label\.", text, re.M).group(1)

    # <Coefficient> block: "Type L Zeta-Orbital" header then type-index line,
    # then NE floats (4 per line, whitespace-irrelevant).
    block = text.split("<Coefficient")[1].split("</Coefficient>")[0]
    tokens = block.split()
    orbitals = []  # (l, zeta_1based, coeffs)
    i = 0
    while i < len(tokens):
        if tokens[i] == "Type":
            l = int(tokens[i + 4])  # header: Type L Zeta-Orbital | idx l zeta
            zeta = int(tokens[i + 5])
            coeffs = [float(x) for x in tokens[i + 6 : i + 6 + ne]]
            assert len(coeffs) == ne, (l, zeta, len(coeffs))
            orbitals.append((l, zeta, np.array(coeffs)))
            i += 6 + ne
        else:
            i += 1
    return ecut_ha, rcut, ne, spill, label, orbitals


def bessel_zeros(l: int, n: int) -> np.ndarray:
    """First n positive zeros of j_l via brentq on sign changes."""
    xs = np.linspace(0.1, n * np.pi + l * np.pi / 2 + 10.0, 200 * n + 1000)
    vals = spherical_jn(l, xs)
    out = []
    for a, b, fa, fb in zip(xs[:-1], xs[1:], vals[:-1], vals[1:], strict=True):
        if fa * fb < 0:
            out.append(brentq(lambda x: float(spherical_jn(l, x)), a, b, xtol=1e-14))
            if len(out) == n:
                break
    return np.array(out)


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ecut_ha, rcut, ne, spill, label, orbitals = parse_results(src)
    ecut_ry = float(sys.argv[3]) if len(sys.argv) > 3 else ecut_ha * 2.0
    symbol = sys.argv[4] if len(sys.argv) > 4 else label

    nr = int(round(rcut / DR)) + 1
    r = np.arange(nr) * DR
    lmax = max(l for l, _, _ in orbitals)
    nzeta = [sum(1 for l, _, _ in orbitals if l == ll) for ll in range(lmax + 1)]

    lines = ["-" * 75,
             f"Element{symbol:>23}",
             f"Energy Cutoff(Ry){int(round(ecut_ry)):>13}",
             f"Radius Cutoff(a.u.){rcut:>10.0f}",
             f"Lmax{lmax:>25}",
             *[f"Number of {c}orbital-->{n:>8}" for c, n in zip("SPDFG", nzeta, strict=True)],
             "-" * 75,
             "SUMMARY  END",
             "",
             f"Mesh{nr:>26}",
             f"dr{DR:>28.2f}"]

    for l in range(lmax + 1):
        q = bessel_zeros(l, ne) / rcut
        n_set = 0
        for ll, _zeta, coeffs in orbitals:
            if ll != l:
                continue
            R = np.zeros(nr)
            for qn, c in zip(q, coeffs, strict=True):
                if c != 0.0:
                    R += c * spherical_jn(l, qn * r)
            norm = float(np.sqrt(np.trapezoid(R * R * r * r, r)))
            R = R / norm
            lines.append(f"{'Type':>21}{'L':>21}{'N':>21}")
            lines.append(f"{0:>20}{l:>20}{n_set:>20}")
            for i0 in range(0, nr, 4):
                # space-separated %.12e, matching the ABACUS reference .orb files;
                # fixed-width %18.12e runs positive values together ("...e-015.45")
                # and C++ >> then misreads the exponent — do not pad.
                lines.append(" ".join(f"{v:.12e}" for v in R[i0 : i0 + 4]))
            print(f"  l={l} zeta={n_set}: pre-norm sqrt(<R|R>)={norm:.6f}")
            n_set += 1

    dst.write_text("\n".join(lines) + "\n")
    print(f"{dst}: element={symbol} rcut={rcut} ecut={ecut_ry}Ry ne={ne} "
          f"mesh={nr} spillage={float(spill) * 100:.4f}%")


if __name__ == "__main__":
    main()
