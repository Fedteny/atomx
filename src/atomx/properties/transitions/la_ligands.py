"""Finite La-O molecular response in the 5p-hole, 4f-particle space.

Spin-free blocks use real spatial orbitals, occupied index first. Two-electron
inputs are Coulomb-metric whitened three-index integrals. Energies are Hartree
unless an interface explicitly names eV. No lattice or propagation model.
"""

import numpy as np
from scipy.linalg import solve


def isometry(matrix, min_weight=0.5):
    """Return the closest column isometry and the squared singular values."""
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    if len(s) != matrix.shape[1] or not min(s) ** 2 > min_weight:
        raise ValueError("ambiguous orbital projection")
    return u @ vh, s**2


def tda_blocks(f_occ, f_vir, boo, bvv, bov):
    """Singlet, triplet TDA in a restricted closed-shell determinant."""
    no, nv = len(f_occ), len(f_vir)
    if (
        boo.shape != (len(bov), no, no)
        or bvv.shape != (len(bov), nv, nv)
        or bov.shape != (len(boo), no, nv)
    ):
        raise ValueError("inconsistent occupied/virtual blocks")
    independent = np.kron(np.eye(no), f_vir) - np.kron(f_occ.T, np.eye(nv))
    attraction = np.einsum("pij,pab->iajb", boo, bvv, optimize=True).reshape(
        independent.shape
    )
    repulsion = bov.reshape(len(bov), -1)
    triplet = independent - attraction
    singlet = triplet + 2 * repulsion.T @ repulsion
    for h in (triplet, singlet):
        if not np.allclose(h, h.T, rtol=0, atol=1e-9):
            raise ValueError("non-Hermitian excitation matrix")
    return singlet, triplet


def reaction(boo, bvv, ligand, gaps):
    """Static reaction to neutral local charge operators.

    For restricted spatial excitations the density susceptibility is
    -4 B (Delta + 4 B.T B)^-1 B.T. Integrate the induced field with 1/2.
    The ligand donor/acceptor space must exclude explicit transfer channels.
    Returns the uncoupled and direct-RPA reaction operators in Hartree.
    """
    if (
        not np.all(gaps > 0)
        or ligand.shape[1:] != gaps.shape
        or len(ligand) != len(boo)
        or len(boo) != len(bvv)
    ):
        raise ValueError("invalid independent-particle response")
    n, m = boo.shape[1], bvv.shape[1]
    b = ligand.reshape(len(boo), -1) / np.sqrt(gaps.ravel())
    gram = b @ b.T
    charge = (
        np.einsum("ij,pab->piajb", np.eye(n), bvv)
        - np.einsum("pji,ab->piajb", boo, np.eye(m))
    ).reshape(len(b), -1)
    # Form screened fields for occupied/virtual orbital pairs first, then
    # expand the two Kronecker factors. The columns are highly redundant.
    combined = np.concatenate(
        [boo.reshape(len(b), -1), bvv.reshape(len(b), -1)], axis=1
    )
    kernel = np.eye(len(b)) + 4 * gram
    independent = gram @ combined
    screened = solve(kernel, independent, assume_a="pos")
    residual = np.linalg.norm(kernel @ screened - independent) / max(
        np.linalg.norm(independent), 1e-15
    )
    if not residual < 1e-9:
        raise ArithmeticError("screened field residual")

    def assemble(fields):
        u = fields[:, : n * n].reshape(-1, n, n)
        v = fields[:, n * n :].reshape(-1, m, m)
        response = (
            np.einsum("ij,pab->piajb", np.eye(n), v)
            - np.einsum("pji,ab->piajb", u, np.eye(m))
        ).reshape(-1, n * m, n * m)
        op = -2 * np.einsum(
            "pij,pjk->ik", charge.reshape(response.shape), response, optimize=True
        )
        return (op + op.T) / 2

    a, d = assemble(independent), assemble(screened)
    if np.linalg.eigvalsh(d)[-1] > 1e-9 or np.linalg.eigvalsh(d - a)[0] < -1e-9:
        raise ArithmeticError("non-passive ligand response")
    return a, d, residual


def transfer_blocks(molecular, atomic, rotation, reaction_term, *, transfer=True):
    """Build differential local, local–transfer and transfer blocks (Hartree).

    The columns of rotation map the atomic multiplet basis to the spin-free
    basis in singlet, three triplet order. Add the atomic levels separately.
    """
    from scipy.linalg import block_diag

    n = len(atomic[0])
    if rotation.shape != (4 * n, 4 * n) or reaction_term.shape != (n, n):
        raise ValueError("local space dimensions")
    if not np.allclose(rotation.conj().T @ rotation, np.eye(4 * n), rtol=0, atol=1e-9):
        raise ValueError("non-unitary multiplet frame")
    if len(molecular) != 2 or len(atomic) != 2:
        raise ValueError("need singlet and triplet matrices")
    channels = [0, 1, 1, 1]
    local = block_diag(
        *[molecular[i][:n, :n] - atomic[i] + reaction_term for i in channels]
    )
    local = rotation.conj().T @ local @ rotation
    if not transfer:
        return local
    mixing = rotation.conj().T @ block_diag(*[molecular[i][:n, n:] for i in channels])
    q = block_diag(*[molecular[i][n:, n:] for i in channels])
    return np.block([[local, mixing], [mixing.conj().T, q]])


def response(x, levels, narrow, amplitude, gamma):
    """Retarded intensity, with exact low-rank update to the lifetime operator.

    Use common energy units. The columns of narrow are orthonormal in the
    eigenbasis of H. Include all open-channel photon factors in amplitude.
    Returns the sum over incoherent sources before Gaussian convolution.
    """
    n, k = narrow.shape
    if (
        levels.shape != (n,)
        or amplitude.ndim != 2
        or len(amplitude) != n
        or not np.allclose(narrow.conj().T @ narrow, np.eye(k), rtol=0, atol=1e-9)
        or not 0 < gamma[0] < gamma[1]
        or not np.isfinite(levels).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid spectral input")
    width = gamma[1]
    difference = 1j * (gamma[0] - width)
    size = amplitude.shape[1]

    # Each row is a spectral residue. Keep both signs of complex phases.
    def pairs(a, b):
        return (a.conj()[:, :, None] * b[:, None, :]).reshape(n, -1)

    packed = np.column_stack(
        [
            np.sum(np.abs(amplitude) ** 2, axis=1),
            pairs(narrow, narrow),
            pairs(amplitude, narrow),
            pairs(narrow, amplitude),
        ]
    )
    chunks = []
    for start in range(0, len(x), 256):
        g = 1 / (x[start : start + 256, None] - levels + 1j * width)
        traces = g @ packed
        d = traces[:, 1 : 1 + k * k].reshape(-1, k, k)
        u = traces[:, 1 + k * k : 1 + k * k + size * k].reshape(-1, size, k)
        v = traces[:, 1 + k * k + size * k :].reshape(-1, k, size)
        correction = np.linalg.solve(d + np.eye(k) / difference, v)
        val = traces[:, 0] - np.einsum("nij,nji->n", u, correction)
        chunks.append(-val.imag / np.pi)
    intensity = np.concatenate(chunks)
    if not np.all(intensity >= 0):
        raise ArithmeticError("non-passive spectrum")
    return intensity
