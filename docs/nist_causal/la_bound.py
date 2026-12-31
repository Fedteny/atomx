"""LCO model exclusion by the support function of positive source mixtures."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from docs.nist_causal import la_transfer as transfer
from docs.nist_poles import film, la

old, prev, digest = transfer.old, transfer.prev, transfer.digest


def contraction(x, y, t, kernel):
    """Dual certificate. t is a fixed prediction, not an optimized profile."""
    y = y / old.rixs.trapezoid(y, x)
    d = y - t
    w = old.rixs.trapezoid(kernel, x, axis=0)
    a = np.einsum("x,xij->ij", d, kernel)
    return bound(y, d, w, a), w, a


def bound(y, d, w, a):
    if (
        not all(np.isfinite(z).all() for z in (y, d, w, a))
        or not all(np.allclose(z, z.conj().T, rtol=1e-10, atol=1e-10) for z in (w, a))
        or np.linalg.eigvalsh(w)[0] <= 0
    ):
        raise ValueError("invalid window support")
    if y.shape != d.shape or y.ndim != 1 or y @ y <= 0:
        raise ValueError("expected a nonzero measured vector")
    support = eigvalsh(a, w)[-1]
    if not d @ d > 0:
        return 0.0
    return max(float(d @ y - support), 0.0) ** 2 / ((d @ d) * (y @ y))


def make(directory, mode):
    """Independently diagonalize LCO on each radial and screening model."""
    start = time.monotonic()
    before = transfer.sources()
    saved = film.load()
    row = saved["films"]["lco"]
    _, x, y = la.scan_rows()["lco"]
    block = np.asarray(row["host_eV"])
    path = directory / ("lco_static.npz" if mode == "full" else "lco_3_3.npz")
    with np.load(path) as f:
        info = json.loads(str(f["info"]))
        values = {k: f[k] for k in info["fragment_sha256"]}
    if info["tag"] != "lco" or any(
        digest(v.tobytes()) != info["fragment_sha256"][k] for k, v in values.items()
    ):
        raise ValueError("LCO fragment identity")
    with np.load(directory / "atom.npz") as a:
        if any(
            digest(a[k].tobytes()) != d
            for k, d in saved["gas"]["matrix_sha256"].items()
        ):
            raise ValueError("atomic identity")
        levels, rot, source = a["levels"], a["rotation"], a["source"]
    mat = la.la.bath.replace_holes(
        values["mat"], values["fo"], values["fv"], values["basis"], block, "dynamic"
    )
    if mode == "full":
        mat += transfer.apply(values["full"], values["particle"], 27)
    h, idx, c, _ = prev.rad.embed(
        mat,
        values["gas"],
        np.zeros((63, 63)),
        rot,
        levels,
        values["metric"],
        active=True,
    )
    if mode == "dynamic":
        h[np.ix_(idx, idx)] += values["reaction"]
    e, v = np.linalg.eigh(h)
    # Validate all eigenpairs by blocks and verify the input spectral measure.
    error = max(
        np.max(abs(h @ a - a * b))
        for a, b in zip(
            np.array_split(v, 32, axis=1), np.array_split(e, 32), strict=True
        )
    )
    if error > 1e-8:
        raise ArithmeticError("LCO spectral residual")
    p = v[idx].T @ c
    del h, v
    select = [i for i, (k, _) in enumerate(old.BASIS) if k in (old.D1, old.D2)]
    q = source[select].reshape(8, -1)
    b = p[:, select] * np.maximum(old.rixs.INCIDENT - e, 0)[:, None] ** 1.5
    t, w = np.polynomial.hermite.hermgauss(16)
    grid = x[:, None] + t * old.rixs.FWHM / np.sqrt(4 * np.log(2))
    wgt = transfer.la_scan.window.spectral_matrix(
        grid.ravel(), e, p[:, :3], b, old.rixs.GAMMA
    )
    kernel = np.einsum("t,itjk->ijk", w / np.sqrt(np.pi), wgt.reshape(len(x), 16, 8, 8))
    rho = np.einsum("ij,tji->t", q @ q.conj().T, kernel).real
    t = rho / old.rixs.trapezoid(rho, x)
    key = "full" if mode == "full" else "3_3"
    comparison = json.loads((directory / f"lco_host_{key}.json").read_bytes())["result"]
    if digest(path.read_bytes()) != comparison["local_sha256"]:
        raise ValueError("changed local block")
    np.testing.assert_allclose(t, comparison["normalized_profile"], rtol=0, atol=1e-10)
    verdict, w, a = contraction(x, y, t, kernel)
    if (
        not 0 <= verdict <= comparison["absolute"]["R"] + 1e-10
        or before != transfer.sources()
    ):
        raise ValueError("support certificate")

    def encode(z):
        return np.stack((z.real, z.imag)).tolist()

    result = dict(
        mode=mode,
        sources=before,
        script=digest(Path(__file__).read_bytes()),
        full=encode(b.conj().T @ b),
        area=encode(w),
        direction=encode(a),
        lower_R=verdict,
        residual_eV=error,
        local_sha256=comparison["local_sha256"],
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (directory / f"bound_{mode}.json").write_text(json.dumps(result, allow_nan=False))
    print(mode, verdict, comparison["absolute"]["R"], result["wall_s"], flush=True)


if __name__ == "__main__":
    import sys

    for m in ("dynamic", "full"):
        make(Path(sys.argv[1]), m)
