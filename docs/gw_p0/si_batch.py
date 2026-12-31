"""Rectangular contractions on the orthonormal 160-band Si input."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.embedding.band_bse import coulomb
from atomx.embedding.density_vertices import q_partners
from atomx.methods.finite_q import BlochBlock, FiniteQScreening, SignedPoles
from atomx.methods.gw_moments_batch import density
from docs.gw_p0 import si_matrix


def build(
    *,
    mesh,
    k_fractional,
    reciprocal,
    q_fractional,
    fields,
    nocc,
    spin_multiplicity,
    load,
):
    """Cycle through k -> k+q only once. sf.dataset checks the IBZ Gram."""
    p, u = q_partners(k_fractional, mesh, q_fractional)
    b = reciprocal
    scale = np.sqrt(
        spin_multiplicity
        * coulomb((fields + q_fractional) @ b)
        * abs(np.linalg.det(b))
        / (len(p) * (2 * np.pi) ** 3)
    )

    def split(i):
        z = load(i)

        def take(s):
            return BlochBlock(
                z.k_fractional, z.energy_ha[s], z.miller, z.coefficients[s]
            )

        return take(slice(nocc, None)), take(slice(nocc))

    entries = [None] * len(p)
    for start in range(len(p)):
        if entries[start] is not None:
            continue
        i = start
        first = left = split(i)
        while entries[i] is None:
            j = p[i]
            right = first if j == start else split(j)
            plus = density(right[0], left[1], fields + u[i])
            minus = density(left[0], right[1], -fields - u[i]).conj().transpose(1, 0, 2)
            ep = right[0].energy_ha[:, None] - left[1].energy_ha
            em = right[1].energy_ha[:, None] - left[0].energy_ha
            entries[i] = (
                np.r_[ep.ravel(), em.ravel()],
                np.vstack([t.reshape(-1, len(fields)) for t in (plus, minus)]) * scale,
            )
            i, left = j, right
    d, r = zip(*entries, strict=True)
    return FiniteQScreening(
        q_fractional, b, fields, SignedPoles(np.concatenate(d), np.vstack(r))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("direction", choices=si_matrix.qs.TRANSFER)
    a = p.parse_args()
    print(
        json.dumps(si_matrix.run(a.folder, a.direction, builder=build), allow_nan=False)
    )
