"""Independent nonrelativistic real-orbital He control, requiring PySCF."""

import json
import resource
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pyscf
from pyscf import ao2mo, gto, scf
from pyscf.gw import gw_exact
from scipy.linalg import eig

from docs.non_xas import xes


def lines(a, b, d):
    """Solve the doubled problem directly; sum the three Cartesian lines."""
    n = len(a)
    e, t = eig(np.block([[a, b], [-b, -a]]))
    if max(abs(e.imag)) > 1e-8 or sum(e.real > 0) != n:
        raise ArithmeticError("unstable RPA")
    ids = np.argsort(e.real)[n:]
    x, y = np.split(t[:, ids].real, 2)
    metric = (x * x - y * y).sum(0)
    if min(metric) <= 0:
        raise ArithmeticError("metric")
    w = e[ids].real
    f = 4 / 3 * w * np.sum((d @ (x + y)) ** 2, axis=0) / metric
    bright = np.flatnonzero(f > 1e-10)[:6].reshape(2, 3)
    if np.ptp(w[bright], axis=1).max() > 1e-7:
        raise ArithmeticError("broken multiplet")
    return dict(
        omega=w[bright].mean(1).tolist(),
        strength=f[bright].sum(1).tolist(),
        fsum=f.sum(),
    )


def solve(basis):
    t = perf_counter()
    mol = gto.M(atom="He 0 0 0", basis=basis, verbose=0, max_memory=1500)
    hf = scf.RHF(mol)
    hf.direct_scf = True
    hf.max_memory = 500
    hf.conv_tol = 1e-12
    hf.kernel()
    if not hf.converged:
        raise ArithmeticError("SCF")
    c = hf.mo_coeff
    e = hf.mo_energy
    n = len(e)
    eri = ao2mo.general(mol, (c[:, :1], c, c, c), compact=False).reshape(n, n, n)
    d = np.einsum(
        "xij,i,ja->xa", mol.intor_symmetric("int1e_r", comp=3), c[:, 0], c[:, 1:]
    )
    gaps = e[1:] - e[0]
    v = eri[1:, 0, 1:]
    a = np.diag(gaps) + 2 * v - eri[0, 1:, 1:]
    b = v
    bare = lines(a, b, d)
    # One spatial hole, both spin channels. No atomx kernels.
    root = np.sqrt(gaps)
    sq, u = np.linalg.eigh((np.diag(gaps) + 4 * v) * np.outer(root, root))
    freq = np.sqrt(sq)
    rho = (np.sqrt(2) * u * root[:, None] / np.sqrt(freq)).T
    h = (rho @ eri[1:].reshape(n - 1, -1)).reshape(n - 1, n, n)
    gw = SimpleNamespace(nocc=1, _scf=hf, eta=0.0)
    shifts = []
    for i, tile in enumerate(h.transpose(1, 0, 2)):
        args = gw, e[i], tile, tile, freq
        shifts.append(
            (
                gw_exact.get_sigma_element(*args)
                / (1 - gw_exact.get_sigma_deriv_element(*args))
            ).real
        )
    a += np.diag(shifts[1:] - shifts[0]) + 2 * np.einsum(
        "s,sij->ij", h[:, 0, 0] / freq, h[:, 1:, 1:]
    )
    b = b + 2 * (h[:, 0, 1:].T / freq) @ h[:, 0, 1:]
    return dict(
        n=n,
        eps=e[0],
        shift=shifts[0],
        tdhf=bare,
        bse=lines(a, b, d),
        seconds=perf_counter() - t,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    runs = {}
    for key in ("aug-cc-pvdz", "aug-cc-pvtz", "diffuse", "expanded"):
        basis = key
        if key in ("diffuse", "expanded"):
            basis = [
                [l, [a * 2.8**i, 1.0]]
                for l, (a, n) in enumerate(
                    ((0.001, 17), (0.001, 12), (0.007, 8), (0.03, 5), (0.09, 3))
                )
                if l < (4 if key == "diffuse" else 5)
                for i in range(n)
            ]
        runs[key] = solve(basis)
        print(key, runs[key], flush=True)
    p = Path(__file__)
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha=xes.digest(p),
                version=pyscf.__version__,
                exact=xes.digest(Path(gw_exact.__file__)),
                cases=runs,
            ),
            allow_nan=False,
        )
        + "\n"
    )
