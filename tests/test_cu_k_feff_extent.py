"""Geometry-only checks for the FEFF10 Cu cutoff comparison."""

import numpy as np
import pytest

from scripts import cu_k_feff as feff
from scripts import cu_k_feff_extent as extent


def test_extent_changes_only_path_limit_or_temperature():
    previous = feff.feff_input("feff6_scf_debye")
    main = extent.feff_input(293)
    assert main == previous.replace("RPATH 5.5", "RPATH 6.0")
    assert extent.feff_input(11) == main.replace("DEBYE 293 343", "DEBYE 11 343")
    with pytest.raises(ValueError, match="temperature"):
        extent.feff_input(300)


def test_cutoff_adds_fifth_shell_and_retains_all_shorter_paths():
    small = extent.half_lengths(feff.feff_input("feff6_scf_debye"))
    big = extent.half_lengths(extent.feff_input(293))
    assert [len(small[n]) for n in (2, 3, 4)] == [54, 444, 540]
    assert [len(big[n]) for n in (2, 3, 4)] == [78, 732, 1116]
    for nleg in big:
        np.testing.assert_array_equal(small[nleg], big[nleg][big[nleg] <= 5.5])
        assert big[nleg].max() <= 6
    shells = np.repeat(1.8075 * np.sqrt([2, 4, 6, 8, 10]), [12, 6, 24, 12, 24])
    np.testing.assert_allclose(big[2], shells)


def test_four_legs_insufficient_at_longer_cutoff():
    longer = extent.feff_input(293).replace("RPATH 6.0", "RPATH 6.5")
    with pytest.raises(ValueError, match="four legs"):
        extent.half_lengths(longer)


def test_missing_or_duplicate_paths():
    with pytest.raises(ValueError, match="out-of-order"):
        extent.check_counts(["1 2 12 index, nleg, degeneracy, r= 2.5562"] * 41)
    wrong_deg = [f"{i} 2 0.5 index, nleg, degeneracy, r= 2.5562" for i in range(1, 42)]
    with pytest.raises(ValueError, match="multiplicities"):
        extent.check_counts(wrong_deg)
