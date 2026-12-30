"""Hold the Cu electronic structure fixed while expanding all scattering orders."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from atomx.scattering import closed_paths, debye, real_space
from scripts import excited_cu_score as foil


def sites(radius):
    if radius not in (6, 7, 8):
        raise ValueError("require a frozen radius in Å")
    pts = [
        r
        for r in product(range(-4, 5), repeat=3)
        if not sum(r) % 2 and np.linalg.norm(r) * 1.8075 <= radius
    ]
    r = np.array(sorted(pts, key=lambda x: sum(i * i for i in x)))
    return r * 1.8075, (r * r).sum(axis=1)


def electronic_inputs(data, radius, lmax):
    """Fixed geometry, p, elastic phases and loss from a single electronic archive."""
    xyz, shell = sites(radius)
    use = slice(None, None, 30 if lmax == 14 else 1)
    table = np.stack(
        [
            data["ip16_32_p_" + name][use, : lmax + 1]
            for name in ("1_0", "16_0", "16_2")
        ],
        axis=1,
    )
    delta = table[:, (shell == 0).astype(int) + 2 * (shell == 2)]
    p = data["ip16_32_p"][use]
    kappa = (data["ip16_32_electronic"] + data["ip16_32_core"])[use]

    return xyz, p, delta, kappa


def propagate(inputs, temperature):
    """The full resolvent includes leg damping and must be rebuilt at each T."""
    xyz, p, delta, kappa = inputs

    def factor(k, r):
        return np.exp(
            -kappa[:, None] * r
            - k * k * debye.correlated_debye_msrd(r, temperature_K=temperature)
        )

    return real_space.k_edge_chi(xyz, p, delta, cubic=True, leg_factor=factor)


def assemble(xyz, result, paths):
    """Replace leg damping once for all enumerated closed paths."""
    if paths["count"][0] != len(xyz) - 1:
        raise ValueError("incomplete single scattering")
    np.testing.assert_allclose(paths["exact"][0], result.single, atol=1e-9, rtol=0)
    chi = result.full + (paths["exact"] - paths["leg"]).sum(0)
    return dict(
        **paths,
        chi=chi,
        full=result.full,
        channels=result.channels,
        residual=result.residual,
        xyz=xyz,
    )


def compute(data, radius, lmax, temperature=293, *, max_legs=4):
    inputs = electronic_inputs(data, radius, lmax)
    result = propagate(inputs, temperature)
    paths = closed_paths.closed_paths(
        *inputs, half_length_A=radius, temperature_K=temperature, max_legs=max_legs
    )
    model = assemble(inputs[0], result, paths)
    if radius == 6 and temperature == 293 and max_legs == 4:
        use = slice(None, None, 30 if lmax == 14 else 1)
        np.testing.assert_allclose(
            model["chi"],
            data["series_atomx_extended"][-1, use],
            rtol=0,
            atol=0.005 if lmax == 14 else 1e-9,
        )
    return model


def run(source, out, radius):
    with np.load(source) as data:
        np.testing.assert_array_equal(data["ip16_32_k"], foil.GRID)
        base = compute(data, radius, 12)
        fine = compute(data, radius, 14)
    err = np.max(abs(base["chi"][::30] - fine["chi"]))
    print(
        radius, base["count"], base["channels"], base["residual"].max(), err, flush=True
    )
    np.savez_compressed(
        out,
        **base,
        **{"refine_" + key: value for key, value in fine.items()},
        source=foil.sha256(source),
        code=foil.sha256(Path(__file__)),
        real_space=foil.sha256(Path(real_space.__file__)),
        debye=foil.sha256(Path(debye.__file__)),
        paths=foil.sha256(Path(closed_paths.__file__)),
        grid=foil.GRID,
    )
    if err >= 0.005:
        raise ArithmeticError("lmax refinement failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("radius", type=int, choices=(6, 7, 8))
    args = parser.parse_args()
    run(args.source, args.out, args.radius)
