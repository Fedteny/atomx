"""Ce IV experimental gate and independent small-core G0W0 contractions."""

from copy import copy
from dataclasses import replace

import numpy as np
import pytest

from atomx.methods.closed_core_gw import build_closed_core_gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.methods.mbpt import build_virtual_basis
from atomx.methods.rpa import _ph_angular, ph_pairs_for, solve_symmetric_rpa
from atomx.numerics.bspline.convol import ConvolCache, compute_slater_rk_cell


@pytest.fixture(scope="module")
def core():
    return DFSolver(Z=4, subshells=[Subshell(1, -1, 2.0)], ns=32, ks=7).solve()


def _direct_reference(core, targets, cutoff):
    """Explicit magnetic sums, scalar cells and the doubled RPA eigensystem.

    Resolve direct response independently of the reduced C products, packed
    radial tables and Hermitian squared-frequency solver under test.
    """
    bsp = core._bsp_data
    cache = ConvolCache(bsp)
    occ = [(1, -1)]
    energies, orbs, virt = {}, {}, []
    for k in (-1, 1, -2):
        filled, states = build_virtual_basis(
            core, k, e_max=cutoff, potential_mode="VN", orthogonal_to_occupied=True
        )
        for n, (p, q, e) in enumerate(filled + states, 1 if k == -1 else 2):
            energies[n, k] = e
            orbs[n, k] = (p, q)
            if (n, k) not in occ:
                virt.append((n, k))
    results = {a: [] for a in targets}
    for rank in (0, 1):
        pairs = ph_pairs_for(occ, virt, 2 * rank, (-1) ** rank)

        def coupling(left, right, rank=rank):
            i, j = left
            p, h = right
            direct, _, _, _ = _ph_angular(i[1], j[1], p[1], h[1], 2 * rank)
            return sum(
                c
                * compute_slater_rk_cell(
                    *orbs[i], *orbs[j], *orbs[p], *orbs[h], bsp, t, cache
                )
                for t, c in direct
            )

        kernel = np.array(
            [[coupling(left, right) for right in pairs] for left in pairs]
        )
        gap = np.diag([energies[p] - energies[h] for p, h in pairs])
        omega, x, y = solve_symmetric_rpa(gap + kernel, kernel)
        for a in targets:
            for b in occ + virt:
                direct = np.array([coupling((a, b), right) for right in pairs])
                strength = (direct @ (x + y)) ** 2 * (2 * rank + 1) / (2 * abs(a[1]))
                results[a].append(
                    (energies[b] + (-omega if b in occ else omega), strength)
                )
    return results


def test_magnetic_jj_both_time_orders(core):
    targets = ((2, -1), (2, 1), (2, -2))
    cutoff = 0.02
    _, models, report = build_closed_core_gw(
        core, targets, lmax=1, cutoff=cutoff, reference_identity="Be2+ 1s2 ns32 ks7"
    )
    ref = _direct_reference(core, targets, cutoff)
    assert len(report["ph_dimensions"]) == 2
    assert report["max_moment_relative_error"] < 1e-10
    for a, model in models.items():
        e = model.reference_energy_Ha
        assert min(model.poles_Ha) < e < max(model.poles_Ha)
        for energy in (e - 0.01, e, e + 0.02):
            expected = sum(np.sum(w / (energy - p)) for p, w in ref[a])
            assert model.evaluate(energy) == pytest.approx(
                expected, abs=2e-11, rel=1e-9
            )


def test_core_gw_guards(core):
    kwargs = dict(lmax=1, cutoff=0.02, reference_identity="Be2+ 1s2 ns32 ks7")
    with pytest.raises(ValueError, match="integer"):
        build_closed_core_gw(core, [(2, 1.0)], **kwargs)
    with pytest.raises(MemoryError, match="Fock fields"):
        build_closed_core_gw(core, [(2, 1)], max_field_bytes=1, **kwargs)
    corrected = copy(core)
    corrected.calculation_spec = replace(
        core.calculation_spec, corrections={"breit": True}
    )
    with pytest.raises(ValueError, match="uncorrected"):
        build_closed_core_gw(corrected, [(2, 1)], **kwargs)
    with pytest.raises(ValueError, match="first empty"):
        build_closed_core_gw(core, [(3, 1)], **kwargs)
    with pytest.raises(MemoryError, match="pair budget"):
        build_closed_core_gw(core, [(2, 1)], max_pairs=1, **kwargs)
    with pytest.raises(MemoryError, match="pole budget"):
        build_closed_core_gw(core, [(2, 1)], max_terms=1, **kwargs)
    open_shell = DFSolver(Z=4, subshells=[Subshell(1, -1, 1.0)], ns=32, ks=7).solve()
    with pytest.raises(ValueError, match="fully occupied"):
        build_closed_core_gw(open_shell, [(2, 1)], **kwargs)


def test_same_kappa_core_order_and_first_unoccupied():
    shells = [
        Subshell(1, -1, 2.0),
        Subshell(2, -1, 2.0),
        Subshell(2, 1, 2.0),
        Subshell(2, -2, 4.0),
    ]
    core = DFSolver(Z=12, subshells=shells, ns=36, ks=7).solve()
    changed = copy(core)
    changed.subshells = list(reversed(core.subshells))
    changed.orbitals_raw = {
        k: list(reversed(values)) for k, values in core.orbitals_raw.items()
    }
    keys = ((3, -1), (3, 1), (3, -2), (3, 2), (3, -3))
    options = dict(lmax=2, cutoff=0.03, reference_identity="Mg2+ Ne ns36 ks7")
    _, first, _ = build_closed_core_gw(core, keys, **options)
    _, reverse, _ = build_closed_core_gw(changed, keys, **options)
    for key in keys:
        _, states = build_virtual_basis(
            core, key[1], potential_mode="VN", orthogonal_to_occupied=True
        )
        e = states[0][2]
        assert first[key].reference_energy_Ha == pytest.approx(e, abs=1e-11, rel=0)
        # Reordering the occupied projector changes the eigensolver rounding.
        # Compare each assembly with the native solver in its own order,
        # and compare the two self energies at exactly the same argument.
        _, other = build_virtual_basis(
            changed, key[1], potential_mode="VN", orthogonal_to_occupied=True
        )
        assert reverse[key].reference_energy_Ha == pytest.approx(
            other[0][2], abs=1e-11, rel=0
        )
        assert reverse[key].evaluate(e) == pytest.approx(
            first[key].evaluate(e), abs=1e-11, rel=0
        )
