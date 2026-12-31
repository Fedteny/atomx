"""PW-LDA Si snapshot adapter. Energies in Ha, no nonlinear core correction."""

import re
from time import perf_counter

import numpy as np
from scipy import fft

from atomx.methods.finite_q import BlochBlock
from docs.gw_dyson import q_si


def pw_lda(rho):
    """Unpolarized exchange and PW92 correlation, ABACUS PWLDA constants."""
    if np.min(rho) <= 0:
        raise ValueError("need positive density")
    a = 0.031091
    rs = (3 / (4 * np.pi * rho)) ** (1 / 3)
    powers = 0.5 * np.arange(1, 5)
    terms = (
        2 * a * np.array([7.5957, 3.5876, 1.6382, 0.49294]) * rs[..., None] ** powers
    )
    q = terms.sum(axis=-1)
    v = 0.2137 * rs
    ex = -0.75 * (3 * rho / np.pi) ** (1 / 3)
    ec = -2 * a * (1 + v) * np.log1p(1 / q)
    dec = -2 * a * (v * np.log1p(1 / q) - (1 + v) * (terms @ powers) / (q * (q + 1)))
    return ex + ec, 4 / 3 * ex + ec - dec / 3


def load(folder, n, nb, *, nonlocal_velocity=True):
    t = perf_counter()
    b, k, read, source = q_si.dataset(folder, n)
    v = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    dims = tuple(
        map(
            int,
            re.search(
                r"UNIFORM GRID DIM\s*:\s*(\d+)\s*\*\s*(\d+)\s*\*\s*(\d+)",
                (folder / "run.log").read_text(),
            ).groups(),
        )
    )
    blocks = []
    rho = np.zeros(dims)

    def transform(data):
        c = data.coefficients[:, 0]
        a = np.zeros((len(c), *dims), complex)
        a[(slice(None), *data.miller.T)] = c
        return fft.ifftn(a, axes=(1, 2, 3), norm="forward", overwrite_x=True)

    for j in range(len(k)):
        d = read(j)
        if len(d.energy_ha) <= nb or d.energy_ha[nb] - d.energy_ha[nb - 1] < 1e-6:
            raise ValueError("incomplete band multiplet")
        s = BlochBlock(k[j], d.energy_ha[:nb], d.miller, d.coefficients[:nb].copy())
        blocks.append(s)
        y = transform(s)
        rho += np.sum(abs(y[:4]) ** 2, axis=0) * (2 / (len(k) * v))
    np.testing.assert_allclose(v * rho.mean(), 8.0, atol=1e-9, rtol=0)
    eps, pot = pw_lda(rho)
    h = (
        np.stack(
            np.meshgrid(*(np.fft.fftfreq(i) * i for i in dims), indexing="ij"), axis=-1
        )
        @ b
    )
    g2 = np.sum(h**2, axis=-1)
    g2[0, 0, 0] = np.inf
    eh = v * 2 * np.pi * np.sum(abs(fft.fftn(rho, norm="forward")) ** 2 / g2)
    exc = v * np.mean(eps * rho)
    log = (folder / "OUT.ABACUS/running_scf.log").read_text()
    for label, value in (("xc", exc), ("Hartree", eh)):
        actual = float(re.findall(r"E_" + label + r"\s+(\S+)", log)[-1]) / 2
        source[label + "_error_Ha"] = value - actual
        if abs(value - actual) > 1e-5:
            raise ValueError(f"{label}: {value} vs {actual}")
    from docs.gw_p0 import si_projector

    kb = si_projector.read(folder / "Si.UPF") if nonlocal_velocity else None
    vxc = []
    dip = []
    for d in blocks:
        y = transform(d).reshape(nb, -1)
        vxc.append((y.conj() * pot.ravel()) @ y.T / y.shape[-1])
        c = d.coefficients[:, 0]
        g = (d.miller + d.k_fractional) @ b
        p = np.einsum("mg,ng,gx->mnx", c[4:].conj(), c[:4], g, optimize=True)
        if kb is not None:
            p += kb.velocity(d, b, nocc=4)
        dr = np.zeros((nb, nb, 3), complex)
        dr[4:, :4] = (
            -1j * p / (d.energy_ha[4:, None, None] - d.energy_ha[None, :4, None])
        )
        dr[:4, 4:] = dr[4:, :4].conj().swapaxes(0, 1)
        dip.append(dr)
    source["load_seconds"] = perf_counter() - t
    return b, blocks, np.array(vxc), np.array(dip), source
