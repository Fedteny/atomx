"""Factor the real B-spline DC matrix through antisymmetrized spinor pairs."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix

from atomx.angular.csf_hamiltonian import (
    _bits,
    _block_basis,
    _block_projection,
    _connected_pairs,
    _radial_terms,
)
from atomx.numerics.slater_values import slater_values
from atomx.physics.csf.matrix import _check_orbital_metric
from atomx.physics.csf.radial_snapshot import CIRadialSnapshot
from atomx.physics.csf.spinor_integrals import _pair_symmetry


def spinor_payload_bytes(keys):
    """Bound the per-solve real h and g arrays before any radial work."""
    n = sum(2 * abs(k) for _, k in keys)
    if n > 32:
        raise MemoryError("batched DC CI supports at most 32 spinors including filled shells")
    return 8 * (n**2 + n**4)


@lru_cache(maxsize=2)
def _angular_table(labels):
    """CSR of direct minus exchange in each (total M, parity) pair sector.

    Only spherical labels enter here. Each row is a full antisymmetrized
    matrix element, with both directions present. Do not swap bra and ket
    to infer a numerical value or assume exact symmetry of a quadrature.
    """
    sectors = defaultdict(list)
    for p, q in combinations(range(len(labels)), 2):
        sectors[_pair_symmetry(labels, p, q)].append((p, q))

    keys = {}
    rows, indptr, indices, weights = [], [0], [], []
    for pairs in sectors.values():
        for p, q in pairs:
            for r, s in pairs:
                rows.append((p, q, r, s))
                for i, j, sign in ((r, s, 1.), (s, r, -1.)):
                    for key, weight in _radial_terms(p, q, i, j, sign, labels):
                        # Exactly the ordering used by the B-spline radial
                        # evaluator. Each pair density commutes internally.
                        kind, rank, a, c, b, d = key
                        key = kind, rank, *sorted((a, c)), *sorted((b, d))
                        indices.append(keys.setdefault(key, len(keys)))
                        weights.append(weight)
                indptr.append(len(indices))
    table = csr_matrix((weights, indices, indptr), shape=(len(rows), len(keys)))
    return tuple(keys), table, np.asarray(rows, dtype=np.intp).T


def _spinor_matrices(labels, evaluate):
    """Contract all signed radial values once per immutable orbital snapshot."""
    h = np.zeros((len(labels),) * 2)
    for i, (n, k, m) in enumerate(labels):
        for j, (other, k_other, mu) in enumerate(labels):
            if k == k_other and m == mu:
                h[i, j] = evaluate(("h", n, k, other))
    keys, table, (p, q, r, s) = _angular_table(labels)
    values = np.fromiter(map(evaluate, keys), dtype=float, count=len(keys))
    elements = table @ values
    if not np.isfinite(h).all() or not np.isfinite(elements).all():
        raise ValueError("nonfinite batched CI spinor integrals")
    g = np.zeros((len(labels),) * 4)
    g[p, q, r, s] = g[q, p, s, r] = elements
    g[q, p, r, s] = g[p, q, s, r] = -elements
    return h, g


def _graph(masks):
    """Both directed triangles. A one-/two-body term flips at most four bits."""
    n = len(masks)
    if n <= 1024 and hasattr(np, "bitwise_count"):
        # Bounded XOR scratch for small spaces. Larger sparse spaces use
        # spectator enumeration to avoid quadratic storage and work.
        connected = np.bitwise_count(masks[:, None] ^ masks) <= 4
        ptr = np.empty(n + 1, np.int64)
        ptr[0] = 0
        np.cumsum(connected.sum(axis=1), out=ptr[1:])
        return ptr, np.flatnonzero(connected) % n
    from array import array

    ptr = np.zeros(n + 1, np.int64)
    cols = array("q")
    for i, j in _connected_pairs(tuple(map(int, masks))):
        ptr[i + 1] += 1
        cols.append(j)
    return np.cumsum(ptr), np.frombuffer(cols, dtype=np.int64)


class BatchedCIHamiltonian:
    """Real DC for compact complete CSF spaces. All core spinors stay explicit."""

    def __init__(self, csfs, keys, orbitals, workspace, Z, ns, nuclear_potential):
        spinor_payload_bytes(keys)
        if any(not np.isrealobj(x) for key in keys for x in orbitals[key]):
            raise ValueError("batched DC CI requires real radial spinors")
        snapshot = CIRadialSnapshot(orbitals, workspace, Z, ns, nuclear_potential=nuclear_potential)
        _check_orbital_metric(csfs, orbitals, workspace, Z, ns)
        evaluate = snapshot.evaluator_for(orbitals, workspace, Z, ns,
                                          nuclear_potential=nuclear_potential)
        self.labels = tuple((n, k, m) for n, k in sorted(keys)
                            for m in range(-2 * abs(k) + 1, 2 * abs(k), 2))
        self.h, self.g = _spinor_matrices(self.labels, evaluate)
        self.diagnostics = dict(snapshot.diagnostics(), engine='batched', spinors=len(self.labels))

    def block_matrix(self, signatures, max_determinants):
        groups = defaultdict(list)
        for sig in signatures:
            groups[sig.pattern].append(sig)
        j2 = signatures[0].total_J2
        patterns, dets, _, labels = _block_basis(groups, j2, max_determinants)
        projection, perm = _block_projection(signatures, groups, patterns, j2, True)
        if labels != self.labels:
            # Both layouts are sorted. Inserting empty spinors preserves
            # the exterior-product phase even when the sector misses shells.
            bits = tuple(1 << self.labels.index(label) for label in labels)
            dets = tuple(sum(bits[i] for i in _bits(mask)) for mask in dets)
        masks = np.asarray(dets, dtype=np.uint64)
        ptr, columns = _graph(masks)
        data = slater_values(masks, self.h, self.g, ptr, columns)
        h = csr_matrix((data, columns, ptr), shape=(len(dets),) * 2)
        projected = (projection.T @ (h @ projection)).toarray()[np.ix_(perm, perm)]
        return .5 * (projected + projected.T)
