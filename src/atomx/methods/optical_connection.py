"""Gauge-covariant interband position for a moving periodic GW projection.

Each occupied frame is parallel-transported through its dual at a neighbor.
The reference KS derivative is analytic. Only the *change* in the occupied
projector derivative is discretized. See docs/gw_feedback/connection.md.
"""

from dataclasses import dataclass

import numpy as np

from atomx.methods.periodic_gw import Projection


def _adj(a):
    return a.conj().swapaxes(-1, -2)


def _stencil(mesh, reciprocal):
    """Primitive central differences, completed to the [111] star for fcc."""
    steps = np.eye(3, dtype=int)
    v = reciprocal / mesh[:, None]
    gram = v @ v.T
    if np.allclose(gram, gram[0, 0] * (4 * np.eye(3) - 1) / 3, rtol=1e-9, atol=1e-12):
        steps = np.vstack((steps, [1, 1, 1]))
    # Contract the directional derivatives with Cartesian duals.
    v = steps @ v
    weights = 0.5 * np.linalg.pinv(v).T
    if not np.allclose(2 * weights.T @ v, np.eye(3), atol=1e-11, rtol=0):
        raise ValueError("rank-deficient reciprocal stencil")
    return np.vstack((steps, -steps)), np.vstack((weights, -weights))


def _overlap(model, mesh, reciprocal, step):
    """Resolve a signed physical step into q and G, including zone wraps."""
    field, q = np.divmod(step, mesh)
    block = model.transfers[np.ravel_multi_index(q, mesh)]
    column = np.flatnonzero((block.fields == field).all(axis=1))
    if len(column) != 1:
        raise ValueError("missing or ambiguous density vertex for optical neighbor")
    dk = (step / mesh) @ reciprocal
    scale = np.linalg.norm(dk) * np.sqrt(
        len(model.energies) * model.volume / (4 * np.pi)
    )
    # The density vertex has the neighbor on the bra, the dual uses it on the ket.
    return block.partner, _adj(block.vertex[..., column[0]]) * scale


def _dual(links, partner, weights, u, occ):
    """Return i<c|d v> from neighboring dual occupied frames in the central gauge."""
    v, c = u[:, :, :occ], u[:, :, occ:]
    near = links @ v[partner]
    a = _adj(v) @ near
    minimum = float(np.linalg.svd(a, compute_uv=False).min())
    if minimum <= np.sqrt(np.finfo(float).eps):
        raise ValueError("singular occupied overlap, refine the mesh")
    # <v(k)|dual(k+b)> = I. Right multiplication by the inverse uses no
    # adjoint here: dropping the transpose changes off-diagonal phases.
    dual = np.linalg.solve(a.swapaxes(-2, -1), near.swapaxes(-2, -1)).swapaxes(-2, -1)
    cv = 1j * np.einsum("ekcv,ex->kcvx", _adj(c) @ dual, weights, optimize=True)
    return cv, minimum


@dataclass(frozen=True)
class Connection:
    """Snapshot-specific parallel transport, in bohr for input reciprocal bohr⁻¹."""

    model: Projection
    overlap: np.ndarray
    partner: np.ndarray
    weights: np.ndarray
    correction: np.ndarray
    min_ks_overlap: float

    def finite_difference(self, model, u):
        """Return raw interband finite differences and minimum principal overlap."""
        if model is not self.model:
            raise ValueError("connection belongs to a different projection")
        u = np.asarray(u)
        if u.shape != model.vxc.shape or not np.allclose(
            _adj(u) @ u, np.eye(u.shape[-1]), rtol=0, atol=1e-9
        ):
            raise ValueError("need unitary eigenvectors in reference coordinates")
        return _dual(self.overlap, self.partner, self.weights, u, model.nocc)

    def dipole(self, model, u):
        """Hermitian Cartesian position with only the cv and vc blocks retained."""
        cv, _ = self.finite_difference(model, u)
        o = model.nocc
        cv += np.einsum(
            "kac,kabx,kbv->kcvx",
            u[:, :, o:].conj(),
            self.correction,
            u[:, :, :o],
            optimize=True,
        )
        out = np.zeros_like(model.dipole, dtype=complex)
        out[:, o:, :o] = cv
        out[:, :o, o:] = cv.swapaxes(1, 2).conj()
        return out


def build(model, mesh, reciprocal):
    """Recover adjacent overlaps from the frozen periodic GW density columns.

    Pass the same mesh and reciprocal row vectors used for gw.project. The
    supplied KS dipole must include the desired nonlocal velocity. No dipole
    or overlap information for omitted bands is inferred. Build anew after
    changes of projection. The input projection must remain immutable.
    """
    m, b = np.asarray(mesh), np.asarray(reciprocal)
    nk, nb = model.energies.shape
    if (
        m.shape != (3,)
        or m.dtype.kind not in "iu"
        or np.any(m < 2)
        or np.prod(m.astype(object)) != nk
        or len(model.transfers) != nk
        or b.shape != (3, 3)
        or b.dtype.kind not in "iuf"
        or not np.isfinite(b).all()
        or not np.isclose(
            abs(np.linalg.det(b)) * model.volume, (2 * np.pi) ** 3, rtol=1e-10, atol=0
        )
    ):
        raise ValueError("incompatible three-dimensional mesh or reciprocal basis")
    m = m.astype(np.int64)
    steps, weights = _stencil(m, b)
    edges = [_overlap(model, m, b, step) for step in steps]
    p = np.stack([t[0] for t in edges])
    links = np.stack([t[1] for t in edges])
    # Check the direction including distinct G columns at half a reciprocal vector.
    for j in range(len(steps) // 2):
        r = j + len(steps) // 2
        if not np.array_equal(p[r, p[j]], np.arange(nk)) or not np.allclose(
            links[r, p[j]], _adj(links[j]), atol=1e-10, rtol=0
        ):
            raise ValueError("inconsistent reverse optical edge")
    if np.linalg.svd(links, compute_uv=False).max() > 1 + 1e-8:
        raise ValueError("unphysical neighbor overlap")
    o = model.nocc
    u = np.broadcast_to(np.eye(nb), (nk, nb, nb))
    fd, minimum = _dual(links, p, weights, u, o)
    delta = model.dipole[:, o:, :o] - fd
    # i dP is anti-Hermitian even though the reconstructed position is Hermitian.
    correction = np.zeros_like(model.dipole, dtype=complex)
    correction[:, o:, :o] = delta
    correction[:, :o, o:] = -delta.swapaxes(1, 2).conj()
    for t in (links, p, weights, correction):
        t.setflags(write=False)
    return Connection(model, links, p, weights, correction, minimum)
