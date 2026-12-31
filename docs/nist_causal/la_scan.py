"""All unshifted doped La windows and model-dependent source bounds."""

import json
import resource
import time
from pathlib import Path

import numpy as np

from atomx.properties.transitions import ligand_window as window
from docs.nist_causal import la_local as model
from docs.nist_poles import film, la

old, prev, digest = model.old, model.prev, model.digest


def sources():
    return model.sources() | {
        p.name: digest(p.read_bytes())
        for p in (Path(__file__), Path(window.__file__), Path(film.__file__))
    }


def emit(e, columns, source, x, nodes=16):
    """Window response for all signed ³D₁ and ³D₂ sources."""
    selected = [i for i, (k, _) in enumerate(old.BASIS) if k in (old.D1, old.D2)]
    narrow = columns[:, selected[:3]]
    active = columns[:, selected]
    q = source[selected].reshape(8, 9)
    pref = np.maximum(old.rixs.INCIDENT - e, 0) ** 1.5
    channels = active * pref[:, None]
    incoming = channels @ q
    strength = np.linalg.norm(incoming) ** 2
    gram = channels.conj().T @ channels
    t, w = np.polynomial.hermite.hermgauss(nodes)
    grid = x[:, None] + t * old.rixs.FWHM / np.sqrt(4 * np.log(2))
    response = window.spectral_matrix(grid.ravel(), e, narrow, channels, old.rixs.GAMMA)
    k = np.einsum(
        "t,itjk->ijk", w / np.sqrt(np.pi), response.reshape(len(x), nodes, 8, 8)
    )
    lows = window.fraction_limits(x, k, gram)
    profile = np.einsum("ij,tji->t", q @ q.conj().T, k).real / strength
    area = old.rixs.trapezoid(profile, x)
    fractions = np.sum(abs(incoming) ** 2, axis=1) / strength
    bins = np.bincount(
        (e >= x[0]).astype(int) + (e > x[-1]), weights=fractions, minlength=3
    )
    if not 0 < lows[0] <= area <= lows[1] < 1 or min(profile) < 0:
        raise ValueError("invalid spectral fraction")
    return profile, dict(
        window_fraction=area,
        source_strength=strength,
        limits=lows.tolist(),
        unbroadened=bins.tolist(),
    )


def solve_case(directory, tag, site, zeta, count, legacy):
    start = time.monotonic()
    saved = film.load()
    group = saved["films"][tag]
    meta, x, y = la.scan_rows()[tag]
    before = sources()
    path = (
        directory / f"{tag}_{zeta}_{count}.npz"
        if zeta
        else legacy / (tag + "_local.npz")
    )
    with np.load(path) as f:
        info = json.loads(str(f["info"]))
        values = {k: f[k] for k in info["fragment_sha256"]}
        if not zeta:
            if info != group["local"]:
                raise ValueError("old local identity")
            values["reaction"] = f["reaction"]
            if digest(f["reaction"].tobytes()) != info["reaction_sha256"]:
                raise ValueError("stale reaction")
        elif info["sources"] != model.sources() or (info["zeta"], info["count"]) != (
            zeta,
            count,
        ):
            raise ValueError("wrong source")
    if info["tag"] != tag or any(
        digest(values[k].tobytes()) != d for k, d in info["fragment_sha256"].items()
    ):
        raise ValueError("wrong fragment")
    with np.load(directory / "atom.npz") as a:
        if any(
            digest(a[k].tobytes()) != d
            for k, d in saved["gas"]["matrix_sha256"].items()
        ):
            raise ValueError("wrong atom")
        levels, rotation, source = a["levels"], a["rotation"], a["source"]
    block = np.asarray(
        group["host_eV"] if site == "host" else group["positions"][site]["bath_eV"]
    )
    mat = la.la.bath.replace_holes(
        values["mat"], values["fo"], values["fv"], values["basis"], block, "dynamic"
    )
    size = 21 * count
    h, idx, c, basis = prev.rad.embed(
        mat,
        values["gas"],
        np.zeros((size, size)),
        rotation,
        levels,
        values["metric"],
        active=True,
    )
    del mat
    local = h[np.ix_(idx, idx)]
    if digest(local.tobytes()) != info["local_sha256" if zeta else "local_h_sha256"]:
        raise ValueError("active block changed")
    h[np.ix_(idx, idx)] += values["reaction"]
    if np.max(abs(h - h.T)) > 1e-9:
        raise ValueError("non-Hermitian")
    e, v = np.linalg.eigh(h)
    err = 0.0
    for i in range(0, len(e), 256):
        err = max(
            err, np.max(abs(h @ v[:, i : i + 256] - v[:, i : i + 256] * e[i : i + 256]))
        )
    if err > 1e-8 or e[0] <= 0:
        raise ArithmeticError("invalid eigenpairs")
    p = v[idx].T @ c
    del v
    np.testing.assert_allclose(p.conj().T @ p, np.eye(84), rtol=0, atol=1e-9)

    def moment(d, operator):
        narrow = [k == d for k, _ in old.BASIS]
        weights = np.mean(abs(p[:, narrow]) ** 2, axis=1)
        mean = e @ weights
        rise = c[:, narrow]
        centroid = np.trace(rise.conj().T @ local @ rise).real / rise.shape[1]
        reaction = (
            np.trace(rise.conj().T @ values["reaction"] @ rise).real / rise.shape[1]
        )
        if abs(mean - centroid - reaction) > 1e-9:
            raise ArithmeticError("first moment")
        action = operator[:, idx] @ rise
        var = np.mean(np.sum(abs(action) ** 2, axis=0)) - mean**2
        local_var = np.mean(np.sum(abs(action[idx]) ** 2, axis=0)) - mean**2
        np.testing.assert_allclose(var, (e - mean) ** 2 @ weights, rtol=0, atol=1e-8)
        return mean, dict(
            sigma_eV=np.sqrt(var),
            local_sigma_eV=np.sqrt(local_var),
            transfer_sigma_eV=np.sqrt(var - local_var),
            reaction_eV=reaction,
            local_before_eV=centroid,
        )

    d1, a = moment(old.D1, h)
    d2, b = moment(old.D2, h)
    del h
    rho, r = emit(e, p, source, x)
    if tag == "lco":
        more, _ = emit(e, p, source, x, 32)
        r["quadrature"] = np.max(abs(more - rho)) / rho.max()
        if not r["quadrature"] < 1e-7:
            raise ArithmeticError("unconverged detector convolution")
    result = r | dict(
        d1_eV=d1,
        d1_error_eV=d1 - old.rixs.FILMS[tag][1],
        d2_minus_d1_eV=d2 - d1,
        d1=a,
        d2=b,
        absolute=old.compare(x, y, rho),
        maximum_eV=x[rho.argmax()],
        normalized_profile=(rho / r["window_fraction"]).tolist(),
        residual_eV=err,
        n=len(e),
        spectrum_range_eV=e[[0, -1]].tolist(),
        basis=basis,
        id=meta["id"],
        data_sha256=meta["data_sha256"],
        bath_sha256=digest(block.tobytes()),
        local_sha256=digest(path.read_bytes()),
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if before != sources():
        raise ValueError("source drift")
    blob = dict(
        tag=tag, site=site, zeta=zeta, count=count, sources=before, result=result
    )
    print(
        tag,
        site,
        zeta,
        count,
        d1,
        r,
        result["absolute"],
        result["wall_s"],
        result["peak_KiB"],
        flush=True,
    )
    (directory / f"{tag}_{site}_{zeta}_{count}.json").write_text(
        json.dumps(blob, allow_nan=False)
    )


if __name__ == "__main__":
    import sys

    d, t, s, z, n, l = sys.argv[1:]
    solve_case(Path(d), t, s, int(z), int(n), Path(l))
