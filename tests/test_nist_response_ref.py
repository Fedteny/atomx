"""K beta panel with new measured channels and fixed K-hole cancellations."""

import copy

import pytest

from atomx.constants import HARTREE_EV
from atomx.methods.hole_self_energy import Pole
from docs.nist_p0 import compare
from docs.nist_response import ref


@pytest.fixture(scope="module")
def data():
    return compare.read(ref.HERE / "ref.json")


def test_new_channel_and_unseen_partition(data):
    score = ref.replay(data)
    main = score["panels"]["all"]
    unseen = score["panels"]["unseen"]
    assert main["elements"] == ["Sr", "Pd", "Cd", "Xe", "Ba"]
    assert unseen["elements"] == ["Sr", "Cd", "Xe", "Ba"]
    assert main["numerical_pass"] and unseen["numerical_pass"]
    assert main["compatible_branches"] == 5 and unseen["compatible_branches"] == 3
    assert main["km"]["atomx"]["mae_eV"] == pytest.approx(0.99656, abs=1e-5)
    assert main["km"]["NIST"]["mae_eV"] == pytest.approx(0.4725)
    assert main["km_minus_kl"]["atomx"]["mae_eV"] < main["km"]["atomx"]["mae_eV"]


def test_cancel_k_hole_without_reading_its_energy(data):
    prev = compare.read(ref.FROZEN)["cases"]
    kl = compare.read(ref.KL)
    for n, case in data["cases"].items():
        for i in ("2", "3"):
            l, m = "L" + i, "M" + i
            d = prev[n]["h120"][l]
            g = case["h120"]["result"][m]
            removal = ref.energy(d) - ref.energy(g)

            def shift(row, h):
                return Pole(**row["partial"]["11"]["terms_Ha"][h]).beyond_spherical

            theory = (
                removal + shift(case["v200"]["result"], m) - shift(prev[n]["v200"], l)
            ) * HARTREE_EV
            measured = (
                data["refs"][n]["lines"]["K" + m]["direct_eV"]
                - kl[n]["lines"]["K" + l]["direct_eV"]
            )
            actual = data["report"]["km_minus_kl_errors_eV"]["atomx"][n]["K" + m]
            assert actual == pytest.approx(theory - measured, abs=2e-9)


@pytest.mark.parametrize(
    "variant",
    [
        "spinor",
        "missing",
        "blend",
        "stale",
        "state",
        "rank",
        "operator",
        "ref",
        "theory_unc_eV",
    ],
)
def test_reject_contaminated_comparisons(data, variant):
    d = copy.deepcopy(data)
    row = d["cases"]["Cd"]
    if variant in {"ref", "theory_unc_eV"}:
        d["refs"]["Ba"]["lines"]["KM3"][variant] = "changed" if variant == "ref" else 42
    if variant == "spinor":
        row["v200"]["result"]["spinor_sha256"] = "0" * 64
    if variant == "missing":
        d["cases"].pop("Xe")
    if variant == "blend":
        d["refs"]["Cd"]["lines"]["KM2"]["blend"] = "KM2,3"
    if variant == "stale":
        d["sources"].clear()
    if variant == "state":
        row["h120"]["result"]["M2"]["occupation"]["2p1/2"] = 1
    if variant == "rank":
        row["v160"]["result"]["partial"]["11"]["counts"].pop("-12")
    if variant == "operator":
        row["h160"]["result"]["M3"]["delta_Ha"]["freq"] *= 2
    with pytest.raises(ValueError):
        ref.replay(d)


@pytest.mark.xfail(
    strict=True,
    reason="Only three of eight new branch differences agree within summed errors",
)
def test_common_hole_only(data):
    assert data["report"]["panels"]["unseen"]["compatible_branches"] == 8


@pytest.mark.xfail(
    strict=True, reason="Held-out KM absolute errors remain larger than NIST Theory"
)
def test_k_beta_rank(data):
    assert data["report"]["panels"]["unseen"]["beats_NIST"]
