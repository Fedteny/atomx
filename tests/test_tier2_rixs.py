"""Native blocked KH, phase-sensitive channels and fixed cross-engine gates."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts import tier2_rixs as t


@pytest.fixture(scope="module")
def native():
    return t.atomx()


def test_blocked_vs_resolvent(native):
    # No eigenvectors or stick sum in the core-excited sector here.
    st, h, d, nc = t.atomx_model()
    i, n = nc == 6, nc == 5
    ei, vi = np.linalg.eigh(h[np.ix_(i, i)])
    hn = h[np.ix_(n, n)]

    def matrix(ch):
        return (
            t.cs._one_body_sparse(
                np.array(st)[i],
                np.array(st)[n],
                [(a, b, v) for (a, b, q), v in d.items() if q == ch],
            )
            @ vi
        )

    z, y = matrix("z"), matrix("y")
    ops = {
        "z": z,
        "y": y,
        "L": (z + 1j * y) / np.sqrt(2),
        "R": (z - 1j * y) / np.sqrt(2),
    }
    for j in (72, 142):
        wi = t.INC[j]
        for c, (a, b) in enumerate(t.CHANNELS):
            spectrum = np.zeros(len(t.LOSS))
            xas = 0
            for g in range(3):
                source = ops[a][:, g]
                psi = np.linalg.solve((wi + ei[g] + 0.3j) * np.eye(60) - hn, source)
                xas -= np.vdot(source, psi).imag / (3 * np.pi)
                amp = ops[b].conj().T @ psi
                dx = t.LOSS[:, None] - (ei - ei[g])
                spectrum += (0.15 / np.pi / (dx**2 + 0.15**2)) @ (abs(amp) ** 2 / 3)
            np.testing.assert_allclose(xas, native["xas"][j], atol=1e-10)
            np.testing.assert_allclose(
                spectrum, native["rixs"][j, :, c], rtol=1e-9, atol=1e-11
            )


def test_no_rescaling_and_all_channels_required(native):
    assert t.compare(native, native)["passed"]
    other = dict(native, xas=2 * native["xas"])
    assert not t.compare(native, other)["passed"]
    other = dict(native, rixs=native["rixs"].copy())
    other["rixs"][:, :, 3] = other["rixs"][:, :, 2]
    with pytest.raises(ValueError, match="polarization"):
        t.compare(native, other)
    other = dict(native, initial=native["initial"] + 0.001)
    assert not t.compare(native, other)["passed"]


def test_archive_and_quanty_input(native):
    folder = t.CASE.parent
    info = json.loads((folder / "report.json").read_text())
    assert t.lua_input() == (folder / "ni2.Quanty").read_text()
    assert t.digest(t.CASE) == info["sha256"]["case.json"]
    archive = folder / "spectra.npz"
    if archive.is_file():
        assert t.digest(archive) == info["sha256"]["spectra.npz"]
        with np.load(archive) as data:
            for key, v in (
                ("incident", t.INC),
                ("loss", t.LOSS),
                ("channels", t.CHANNELS),
            ):
                np.testing.assert_array_equal(data[key], v)
            for name in ("atomx", "edrixs"):
                assert t.compare(
                    native, {key: data[name + "_" + key] for key in native}
                )["passed"]


@pytest.mark.skipif(
    not os.getenv("EDRIXS_WHEEL"), reason="optional verified EDRIXS wheel"
)
def test_live_edrixs(native):
    ed = t.load_edrixs(Path(os.environ["EDRIXS_WHEEL"]))
    assert t.compare(native, t.edrixs_spectra(ed, t.edrixs_model(ed)))["passed"]
