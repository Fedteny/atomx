import numpy as np
import pytest

from docs.branch_physics import ce_bright, ce_tdhf
from docs.branch_physics import ce_response_block as block


def test_exchange_crossing_and_dipole_bath():
    lib = pytest.importorskip("pyscf.lib")
    rng = np.random.default_rng(5910)
    z = rng.normal(size=(13, 12, 12))
    z += z.transpose(0, 2, 1).copy()
    occ, vir = np.split(np.linalg.qr(rng.normal(size=(12, 12)))[0], [5], axis=1)

    class Factors:
        def loop(self, blksize):
            yield lib.pack_tril(z[:4])
            yield lib.pack_tril(z[4:])

        def get_naoaux(self):
            return len(z)

    gaps = rng.uniform(1, 2, (5, 7))
    ph = np.vstack(((occ.T @ z @ vir).reshape(len(z), -1), rng.normal(size=(4, 35))))
    args = Factors(), occ, vir, gaps, ph
    exact = ce_tdhf._blocks(*args, exchange=True, include_minus=True)
    for width in (1, 3, 5):
        np.testing.assert_allclose(block.blocks(*args, slab=width), exact, atol=1e-12)
    with pytest.raises(ValueError):
        block.blocks(*args, slab=0)


def test_noncommuting_native_modes_and_pivots():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(size=(2, 63, 63))
    plus, minus = [x.T @ x / 400 + np.diag(np.linspace(1, 3, len(x))) for x in (a, b)]
    ref, p, _ = ce_bright._modes(plus, minus, 8)
    w, q, stats = block.modes(plus, minus, 8)
    assert stats["count"] == 8
    np.testing.assert_allclose(w, ref, rtol=1e-11)
    np.testing.assert_allclose(q @ q.T, p @ p.T, atol=5e-10)
    assert block.inertia(np.array([[4.0, 3.0], [3.0, 4.0]]), np.eye(2), 2.0) == 1
    with pytest.raises(ArithmeticError, match="unstable"):
        block.inertia(np.eye(3), -np.eye(3), 2)
    x = np.diag([1.0, 1.0, 2.0, 4.0])
    w, _, check = block.modes(x, x, 1)
    assert check["count"] == len(w) == 2


def test_hidden_multiplet_in_gap_must_not_pass():
    plus = np.diag(np.arange(1.0, 51.0))
    plus[1, 1] = (1 + 1.4e-8) ** 2
    plus[-2:, -2:] = 60
    plus[-1, -2] = plus[-2, -1] = 60 - (1 + 9e-9) ** 2
    assert len(ce_bright._modes(plus, np.eye(50), 1)[0]) == 3
    with pytest.raises(ArithmeticError, match="missing lower states"):
        block.modes(plus, np.eye(50), 1)


def test_reject_different_triangle():
    p = np.eye(6)
    p[2, 3] = 1e-4
    with pytest.raises(ValueError, match="asymmetric"):
        block.modes(p, np.eye(6), 2)
