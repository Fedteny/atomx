"""Six-shell Cu K diagnostic with the fixed 296 K neutron model M3.

The reference atoms are in half-cell units. Use the complete force model
of Svensson, Brockhouse and Rowe, Phys. Rev. 155, 619 (1967), Table IV.
These data replace both short-range and long-range force constants.
Only the 8 Å half-length window is changed in this diagnostic.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np

from scripts import cu_k_lattice as lat

# Columns XX YY ZZ XY XZ YZ, including the symmetry duplicates and zeros.
# Original Table IV unit is 10^4 dyn/cm = 10 N/m. B(R) = -Phi(R).
M3 = {
    (1, 1, 0): (1.3102, 1.3102, -0.1417, 1.4820, 0, 0),
    (2, 0, 0): (0.0361, -0.0238, -0.0238, 0, 0, 0),
    (2, 1, 1): (0.0642, 0.0315, 0.0315, 0.0385, 0.0385, 0.0190),
    (2, 2, 0): (0.0104, 0.0104, -0.0284, 0.0396, 0, 0),
    (3, 1, 0): (-0.0137, 0.0009, -0.0016, -0.0055, 0, 0),
    (2, 2, 2): (-0.0138, -0.0138, -0.0138, -0.0232, -0.0232, -0.0232),
}


def bonds():
    """Yield each oriented bond once, with its Cartesian stiffness in N/m."""
    transforms = [
        np.array(rows) * signs
        for rows in itertools.permutations(np.eye(3, dtype=int))
        for signs in itertools.product((-1, 1), repeat=3)
    ]
    by_site = {}
    for v, (xx, yy, zz, xy, xz, yz) in M3.items():
        pair = 10 * np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        for op in transforms:
            key = tuple(op @ v)
            block = op @ pair @ op.T
            if not np.array_equal(by_site.setdefault(key, block), block):
                raise ValueError("inconsistent little-group symmetry")
    if len(by_site) != 86:
        raise ValueError("incomplete M3 shells")
    for v, block in by_site.items():
        yield np.array(v), block


def covariance(n, separations, temps=lat.TEMPS):
    """Relative displacement tensors (Å²) and nonzero frequency bounds (THz)."""
    return lat.covariance(n, separations, temps, bonds_fn=bonds)


def interplanar():
    """Table V, second lines (M3), unbracketed values in 10^4 dyn/cm."""
    v, k = map(np.asarray, zip(*bonds(), strict=True))
    checks = {}
    for name, direction, pol, planes, expected in [
        ("100L", [1, 0, 0], [1, 0, 0], [1, 2, 3], [10.99, 0.56, -0.11]),
        ("100T", [1, 0, 0], [0, 1, 0], [1, 2, 3], [5.38, 0.02, 0.00]),
        ("110L", [1, 1, 0], [1, 1, 0], [1, 2, 3, 4], [4.75, 5.74, 0.63, -0.10]),
        ("110T_in", [1, 1, 0], [1, -1, 0], [1, 2, 3, 4], [5.36, -0.39, 0.01, -0.02]),
        ("110T_out", [1, 1, 0], [0, 0, 1], [1, 2, 3, 4], [10.62, -0.05, 0.26, -0.12]),
        ("111L", [1, 1, 1], [1, 1, 1], [2, 4, 6], [11.22, 0.68, -0.12]),
        ("111T", [1, 1, 1], [1, -1, 0], [2, 4, 6], [2.35, -0.07, 0.02]),
    ]:
        u = pol / np.linalg.norm(pol)
        plane = abs(v @ direction)
        spring = (u @ k @ u) / 10
        sums = [float(spring[plane == j].sum()) for j in planes]
        np.testing.assert_allclose(sums, expected, rtol=0, atol=0.006)
        checks[name] = sums
    return checks


def growth():
    """Independent MSRD increments from 190 to 300 K, in 10^-3 Å²."""
    x = np.array(list(M3)[:4])
    r = np.linalg.norm(x, axis=1)
    u = x / r[:, None]
    temps = (190, 300)
    result = dict(
        experiment=[2.42, 3.80, 3.00, 4.40],  # Vila et al., Table II.
        debye=np.diff(
            [
                lat.debye.correlated_debye_msrd(r * lat.HALF, temperature_K=t) * 1000
                for t in temps
            ],
            axis=0,
        )[0].tolist(),
    )
    for name, model in [("two", lat.covariance), ("six", covariance)]:
        (cold, hot), _ = model(80, x, temps)
        result[name] = (1000 * np.einsum("ri,rij,rj->r", u, hot - cold, u)).tolist()
    target = result["experiment"][0]
    result["closer_110"] = abs(result["six"][0] - target) < abs(
        result["two"][0] - target
    )
    return result


def inputs():
    script = Path(__file__)
    return {**lat.inputs(), script.name: lat.cu.foil.sha256(script)}


def run(dest):
    if dest.resolve() in (
        lat.ENDPOINT.parent.resolve(),
        (lat.ENDPOINT.parent / "ten").resolve(),
    ):
        raise ValueError("preserve two-shell archives")
    sha = inputs()
    planes = interplanar()
    coarse, _, _, _, small = lat.evaluate(bonds_fn=bonds, mesh=40)
    curves, data, shells, details, large = lat.evaluate(bonds_fn=bonds, mesh=80)
    electronic, source = lat.cu.inputs(lat.cu.TF_COMPACT)
    xyz = electronic[0]
    x = np.rint(xyz / lat.HALF).astype(int)
    near = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) <= 8
    ix = [np.where((x == [j, j, 0]).all(1))[0][0] for j in (1, 2)]
    angular = [
        abs(lat.bending(z[0, ix], source, 32) - lat.bending(z[0, ix], source, 16)).max()
        for z in large
    ]
    checks = details["checks"]
    checks.update(
        pair_mesh_max_A2=float(abs(large - small)[:, near].max()),
        mesh_chi=float(abs(curves["lattice"] - coarse["lattice"]).max()),
        angular_integral=float(max(angular)),
    )
    if not (
        checks["pair_mesh_max_A2"] < 1e-5
        and checks["mesh_chi"] < 0.0005
        and checks["angular_integral"] < 1e-8
    ):
        raise ArithmeticError(checks)
    details.update(
        force_constants_1e4_dyn_per_cm={
            "".join(map(str, v)): row for v, row in M3.items()
        },
        planes_1e4_dyn_per_cm=planes,
        growth_milli_A2=growth(),
    )
    details.update(lat.scores(curves))
    if sha != inputs():
        raise ValueError("source changed during evaluation")
    lat.write_result(dest, sha, data, shells, details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
