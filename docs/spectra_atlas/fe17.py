"""Recheck the archived Fe XVII experiment comparison on the pinned CI space."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def is_3d(csf):
    def occupancy(n, l):
        return sum(s.occupation for s in csf.subshells if s.n == n and s.l == l)

    return occupancy(2, 1) == 5 and occupancy(3, 2) == 1


def verify():
    test = HERE.parents[1] / "tests/test_fe17_3c_3d_vs_bernitt2012.py"
    if (
        hashlib.sha256(test.read_bytes()).hexdigest()
        != "39cabc974c22447de77de2e371ad3da40b2b154a5aacab0183cea6331c1d834e"
    ):
        raise ValueError("check model changes before comparing")
    ref = json.loads((HERE / "fe17.json").read_text())
    controls = runpy.run_path(str(test))
    np.testing.assert_allclose(controls["_F_RATIO"], ref["ratio"], rtol=1e-9, atol=0)
    atom, trs = controls["_solve_fe17"]()
    m = atom._result
    if not m.converged or len(m.csfs) != 37 or controls["_ground_index"](atom) != 0:
        raise ArithmeticError("different ground state or CI space")
    ground = controls["_from_ground"](trs, "State_0")
    lines = sorted(
        (t for t in ground if 14.2 <= t.wavelength_angstrom <= 15.5),
        key=lambda t: -t.f_value,
    )
    if len(lines) < 2 or lines[0].energy_eV <= lines[1].energy_eV:
        raise ArithmeticError("ambiguous 3C/3D ordering")
    for t, row in zip(lines, ref["window"], strict=True):
        weights = abs(m.mixing_coefficients[:, t.final_state_index]) ** 2
        top = m.csfs[int(np.argmax(weights))]
        ratio = sum(w for c, w in zip(m.csfs, weights, strict=True) if is_3d(c))
        if (
            t.gauge,
            t.multipole,
            t.photon_approximation,
            t.initial_two_J,
            t.final_two_J,
            top.parity,
        ) != ("length", "E1", "finite_wavelength", 0, 2, -1) or ratio <= 0.5:
            raise ArithmeticError("wrong operator or sector")
        np.testing.assert_allclose(
            [t.f_value, t.energy_eV, ratio],
            [row["f"], row["energy_eV"], row["frac_2p5_3d"]],
            rtol=1e-9,
            atol=0,
        )
    print("3C/3D", lines[0].f_value / lines[1].f_value)


if __name__ == "__main__":
    verify()
