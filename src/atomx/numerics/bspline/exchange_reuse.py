"""Bounded, single-grid exchange reuse for repeated Fock builds."""

from collections import OrderedDict

import numpy as np

from atomx.numerics.bspline.convol import ConvolCache


class SnapshotExchangeCache(ConvolCache):
    """Single-solver LRU. Identity is exact, including the sign of each weight.

    Grid geometry has the same immutability contract as ConvolCache. Never
    share snapshots between solvers. Only omit sources skipped by the kernel
    itself. Return independent arrays so caller writes cannot poison the cache.
    """

    def __init__(self, bsp_data, capacity=128):
        super().__init__(bsp_data)
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._recent = OrderedDict()
        self.hits = self.misses = 0

    def release_shared_banks(self):
        self._recent.clear()
        super().release_shared_banks()

    def exchange_from_orbitals(
        self, k, itype, left, right, weights, *, distinct_sources=False
    ):
        x, y, raw = map(np.asarray, (left, right, weights))
        # Use the parent validation for exceptional inputs. Even a NaN in
        # a zero-weight source must be rejected before looking up a hit.
        shape = (raw.size, self.bsp_data["ns"])
        sym = itype in ("pppp", "qqqq") and not distinct_sources
        if (
            raw.ndim != 1
            or raw.dtype != np.float64
            or x.shape != shape
            or y.shape != shape
            or x.dtype != np.float64
            or y.dtype != np.float64
            or not np.isfinite(raw).all()
            or not np.isfinite(x).all()
            or (y is not x and not np.isfinite(y).all())
            or (sym and x is not y and not np.array_equal(x, y))
        ):
            return super().exchange_from_orbitals(
                k, itype, x, y, raw, distinct_sources=distinct_sources
            )
        active = raw != 0.0
        key = (
            k,
            itype,
            distinct_sources,
            raw[active].tobytes(),
            x[active].tobytes(),
            y[active].tobytes(),
        )
        value = self._recent.get(key)
        if value is not None:
            self.hits += 1
            self._recent.move_to_end(key)
            return value.copy()
        value = super().exchange_from_orbitals(
            k, itype, x, y, raw, distinct_sources=distinct_sources
        )
        self.misses += 1
        if len(self._recent) == self.capacity:
            self._recent.popitem(last=False)
        self._recent[key] = value.copy()
        return value
