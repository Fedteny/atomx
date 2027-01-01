"""Nonlocal electronic response outside the explicit CeO8 region in YAG."""

from time import perf_counter

import numpy as np

from docs.branch_physics import ce, ce_yag


def _centers(cell, sites, charges, cage, radius):
    """Complete O shells within a sphere. Never polarize the explicit cage twice."""
    from itertools import product

    from scipy.spatial.distance import cdist

    if not 0.5 <= radius <= 1.0:
        raise ValueError("bath radius in [0.5,1] conventional cells")
    offsets = cell * np.array(list(product((-1, 0, 1), repeat=3)))
    images = (sites[charges == -2] + offsets[:, None, :]).reshape(-1, 3)
    near = images[np.linalg.norm(images, axis=1) <= cell * radius]
    inside = cdist(near, cage) < 1e-8
    if not np.all(inside.sum(axis=0) == 1) or np.any(inside.sum(axis=1) > 1):
        raise ValueError("missing or duplicated explicit O")
    return near[~inside.any(axis=1)]


def _dipoles(points, alpha):
    """Hessian of the induced dipoles with vacuum boundary at finite radius."""
    delta = points[:, None, :] - points
    r = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(r, np.inf)
    d = delta / r[..., None]
    a = (np.eye(3) - 3 * d[..., None, :] * d[..., :, None]) / r[..., None, None] ** 3
    a = a.transpose(0, 2, 1, 3).reshape(3 * len(points), -1)
    a.flat[:: len(a) + 1] += 1 / alpha
    return a


def _fields(mol, points):
    """Field of a negative AO pair at each bath site, packed as site,xyz,AO pair."""
    from pyscf import lib

    packed = np.empty((len(points), 3, mol.nao * (mol.nao + 1) // 2))
    for i in range(0, len(points), 16):
        deriv = mol.intor("int1e_grids_ip", grids=points[i : i + 16])
        bra = deriv.transpose(1, 0, 2, 3).reshape(-1, mol.nao, mol.nao)
        packed[i : i + 16] = lib.pack_tril(bra + bra.transpose(0, 2, 1)).reshape(
            -1, 3, packed.shape[-1]
        )
    return packed.reshape(-1, packed.shape[-1])


def _sources(points, coords, q):
    d = points[:, None, :] - coords
    return (
        ((d / np.linalg.norm(d, axis=2)[..., None] ** 3) * q[None, :, None])
        .sum(axis=1)
        .ravel()
    )


def _pair(dm):
    """Density dual to a packed real symmetric AO operator."""
    from pyscf import lib

    return lib.pack_tril(dm + dm.T - np.diag(np.diag(dm)))


def polarize(reference, geometry, radius):
    """Solve the variational RHF plus induced dipoles problem jointly.

    Reference field is the corresponding formal-charge crystal. Bath responds
    to the defect relative to it, with inner oxygen response entirely quantum.
    """
    from pyscf import lib
    from scipy.linalg import cholesky, solve_triangular

    t0 = perf_counter()
    cell, sites, charges, old, new, _ = geometry
    if not reference.converged or hasattr(reference, "ce_fixed_bath"):
        raise ValueError("start from a converged reference without a dipole bath")
    mol = reference.mol
    if not np.allclose(
        mol.atom_coords(), np.vstack([ce.SITE, new[:8]]), rtol=0, atol=1e-10
    ):
        raise ValueError("bath and quantum region disagree")
    points = _centers(cell, sites, charges, old[:8], radius)
    eps = ce_yag.EPS_ELECTRONIC
    alpha = 3 * cell**3 / (4 * np.pi * 96) * (eps - 1) / (eps + 2)
    a = _dipoles(points, alpha)
    # The original cage has charges -2 and the displaced QM cage has
    # explicit electrons. The ten Al and four Y still have +3 cores.
    const = _sources(points, mol.atom_coords(), mol.atom_charges())
    const += _sources(points, new[8:], np.full(14, 3.0))
    const -= _sources(
        points, np.vstack([ce.SITE, old]), np.repeat([3.0, -2.0, 3.0], [1, 8, 14])
    )
    l = cholesky(a, lower=True)
    u = solve_triangular(l, const, lower=True)
    bath = solve_triangular(l, _fields(mol, points), lower=True)
    t1 = perf_counter()
    # Epol(P) = -1/2 ||u + bath @ pair(P)||². Its constant, linear and
    # quadratic pieces enter the nuclear, core and mean-field terms.
    mf = reference.copy()
    mf.scf_summary = {}
    h = reference.get_hcore()
    enuc = reference.energy_nuc()
    h0 = h - lib.unpack_tril(bath.T @ u)
    mf.get_hcore = lambda *args: h0
    mf.energy_nuc = lambda: enuc - 0.5 * (u @ u)

    def effective(mol, dm, *args, **kwargs):
        return reference.get_veff(mol, dm) - lib.unpack_tril(
            bath.T @ (bath @ _pair(dm))
        )

    mf.get_veff = effective
    mf.kernel(dm0=reference.make_rdm1())
    if not mf.converged:
        raise RuntimeError("coupled dipole-RHF iteration failed")
    dm = mf.make_rdm1()
    source = u + bath @ _pair(dm)
    mu = solve_triangular(l.T, source)
    residual = np.linalg.norm(a @ mu - l @ source)
    # At stationarity keep the optimized field in the one-electron
    # operator. The constant restores the variational total energy.
    stationary = h - lib.unpack_tril(bath.T @ source)
    mf.get_hcore = lambda *args: stationary
    del mf.get_veff
    mf.ce_fixed_bath = True
    mf.energy_nuc = lambda: enuc + 0.5 * (source @ source) - source @ u
    gradient = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock()))
    err = abs(mf.energy_tot(dm=dm) - mf.e_tot)
    if not (residual < 1e-10 and gradient < 1e-6 and err < 1e-8):
        raise ArithmeticError(
            f"inconsistent stationary RHF and induced dipoles {residual} {gradient} {err}"
        )
    return (
        mf,
        bath,
        dict(
            radius_cell=radius,
            oxygen_count=len(points),
            alpha_bohr3=alpha,
            max_dipole_au=float(np.linalg.norm(mu.reshape(-1, 3), axis=1).max()),
            cycles=mf.cycles,
            energy_Ha=mf.e_tot,
            polarization_Ha=-0.5 * float(source @ source),
            gradient_Ha=gradient,
            dipole_residual=residual,
            energy_check_Ha=err,
            mulliken_charges=mf.mulliken_pop(verbose=0)[1].tolist(),
            wall_s=dict(field=t1 - t0, feedback=perf_counter() - t1),
        ),
    )
