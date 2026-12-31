"""Ne DF checks beyond total-energy stability and orbital orthonormality."""
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atomx.methods.dirac_fock import DFSolver, neon_subshells
from atomx.methods.mbpt import mbpt2_energy

_PROTOCOL = runpy.run_path(str(Path(__file__).resolve().parents[1] / "docs/p0_next/df.py"))


@pytest.mark.parametrize("balanced", [False, True])
def test_ne_canonical_stationarity_rejects_a_rotated_closed_shell(balanced):
    """A pure occupied rotation keeps the determinant, but loses the labelled DF roots."""
    core = DFSolver(
        Z=10, subshells=neon_subshells(), ns=40, ks=7, kinetic_balance=balanced,
    ).solve(tol=1e-8, max_iter=100)
    assert core.converged
    native, gram = _PROTOCOL["_native_residuals"](core)
    assert np.max(native) < 1e-8
    assert np.max(abs(gram)) < 1e-12
    raw = dict(core.orbitals_raw)
    first, second = raw[-1]
    x = np.array([first[:2], second[:2]])
    y = np.einsum("ij,jmn->imn", [[.8, -.6], [.6, .8]], x)
    raw[-1] = [(*y[0], first[2]), (*y[1], second[2])]
    rotated = replace(core, orbitals_raw=raw)
    rotated._nuclear_potential = core._nuclear_potential
    residual, gram_rotated = _PROTOCOL["_native_residuals"](rotated)
    assert np.max(abs(gram_rotated)) < 1e-12
    assert np.max(residual) > 1.
    # The same stored orbital energies and SCF scalar residual cannot certify
    # canonical roots for the paired MBPT denominators.
    _, extract = _PROTOCOL["prepare"]("A")
    with pytest.raises(ValueError, match="stationarity"):
        extract((rotated, mbpt2_energy(core, kappa_max=1)))


def test_exact_density_diagnostic_tracks_in_place_updates_and_geometry():
    from atomx.numerics.bspline.convol import _convol_case4_t

    memo = _PROTOCOL["_ExchangeMemo"](_convol_case4_t)
    rng = np.random.default_rng(64)
    bank = rng.standard_normal((3, 2, 10, 10))
    d = rng.standard_normal((10, 10))

    def run(block, density):
        value = memo(block, density, 10, 3, 2)
        expected = _convol_case4_t(block, density, 10, 3, 2)
        np.testing.assert_array_equal(value, expected)

    run(bank, d)
    run(bank, d.copy())
    d[2, 1] = np.nextafter(d[2, 1], np.inf)
    run(bank, d)
    run(-bank, d)
    assert (memo.hits, memo.calls) == (1, 4)
