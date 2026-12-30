"""Propagate the same frozen two- or six-shell lattice outside the correlated Cu window."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from atomx.scattering import reciprocal
from scripts import cu_k_lattice as lat
from scripts import cu_k_six_shells as six
from scripts import tier2_cu_predict as cu

MODELS = {
    2: (
        lat,
        lat.D.parent / "lattice/ten/prediction.csv",
        "443fa3df7198068fdb84a0a52125ae84dcdd7a9cbb08505567fa4c3ecf8c45b1",
    ),
    6: (
        six,
        lat.D.parent / "six_shells/prediction.csv",
        "fae4f3150bd5a83a24022d9e79cff5950480b73f09165900438f16dfe80bc945",
    ),
}


def longitudinal(v, tensor):
    """Project signed relative displacement tensors onto the actual legs."""
    u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1)
    return np.einsum("...i,t...ij,...j->t...", u, tensor, u)


def orbit_table(x, tensor):
    v = x[:, None] - x[None]
    projected = longitudinal(v, tensor)
    reps, first, ids = np.unique(
        np.sort(abs(v.reshape(-1, 3)), axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    table = projected.reshape(len(tensor), -1)[:, first]
    np.testing.assert_allclose(
        table[:, ids.ravel()].reshape(projected.shape), projected, atol=1e-12, rtol=0
    )
    if np.any(table[:, 1:] <= 0):
        raise ArithmeticError("nonpositive relative displacement")
    return {
        tuple(key): values for key, values in zip(reps[1:], table.T[1:], strict=True)
    }


def propagate(electronic, table, indices):
    xyz, p, phases, decay = electronic

    def transmission(k, vectors, *, j):
        reps = np.rint(vectors / lat.HALF).astype(int)
        np.testing.assert_allclose(reps * lat.HALF, vectors, atol=1e-12, rtol=0)
        sigma2 = np.array([table[tuple(v)][j] for v in reps])
        return np.exp(
            -decay[:, None] * np.linalg.norm(vectors, axis=1) - k * k * sigma2
        )

    return reciprocal.cubic_k_edge_series(
        xyz, p, phases, orbit_factors=[partial(transmission, j=j) for j in indices]
    )


def sources(model, path):
    return {
        p.name: cu.foil.sha256(p)
        for p in [
            Path(__file__),
            Path(lat.__file__),
            Path(reciprocal.__file__),
            Path(cu.real_space.__file__),
            Path(cu.closed_paths.__file__),
            Path(cu.__file__),
            Path(cu.debye.__file__),
            cu.TF_COMPACT,
            lat.BASE,
            Path(model.__file__),
            path,
        ]
    }


def calculate(n, shells):
    model, path, expected = MODELS[shells]
    sha = sources(model, path)
    if sha[path.name] != expected or sha[lat.BASE.name] != lat.BASE_SHA:
        raise ValueError("Cu input changed")
    ref = np.loadtxt(lat.BASE, delimiter=",", skiprows=1).reshape(10, 61, 8)
    window = np.loadtxt(path, delimiter=",", skiprows=1).reshape(10, 61, 12)
    np.testing.assert_array_equal(window[:, :, :2], ref[:, :, :2])
    np.testing.assert_array_equal(window[:, :, 2], ref[:, :, 6])
    indices = [0, 9] if n == 40 else list(range(10))
    electronic, _ = cu.inputs(cu.TF_COMPACT)
    x = np.rint(electronic[0] / lat.HALF).astype(int)
    tensor, freq = model.covariance(n, x[:, None] - x[None])
    table = orbit_table(x, tensor)
    if n == 40:
        exact, legs, _ = lat.paths(electronic, x, [tensor])
        delta = (legs[1] - legs[0]).sum(1)
        single = exact[1, :, 0]
    else:
        delta = window[:, :, 11]
        single = ref[:, :, 2] + window[:, :, 5]
    print(n, len(table), freq, flush=True)
    rows = propagate(electronic, table, indices)
    full = np.stack([r.full for r in rows])
    residual = np.stack([r.residual for r in rows])
    direct = np.stack([r.single for r in rows])
    error = float(abs(direct - single[indices]).max())
    if error > 1e-9 or residual.max() > 1e-9 or any(r.channels != 1929 for r in rows):
        raise ArithmeticError("all-order check failed")
    outside = full - ref[indices, :, 3] - delta[indices]
    if sha != sources(model, path):
        raise ValueError("source changed")
    return np.stack(
        [
            ref[indices, :, 0],
            ref[indices, :, 1],
            full,
            direct,
            residual,
            delta[indices],
            outside,
        ],
        axis=-1,
    ), dict(
        mesh=n,
        shells=shells,
        orbits=len(table),
        sources=sha,
        single_error=error,
        residual=float(residual.max()),
        freq_THz=freq,
    )


def run(dest, n, shells):
    data, info = calculate(n, shells)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"mesh{n}.csv"
    np.savetxt(
        out,
        data.reshape(-1, 7),
        delimiter=",",
        header="T_K,k_Ainv,full,single,residual,leg_delta,outside",
        comments="",
    )
    info["csv"] = cu.foil.sha256(out)
    (dest / f"mesh{n}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("mesh", type=int, choices=[40, 80])
    parser.add_argument("--shells", type=int, choices=[2, 6], required=True)
    args = parser.parse_args()
    run(args.out, args.mesh, args.shells)
