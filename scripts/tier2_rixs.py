"""Frozen Ni2+ L-edge multiplet comparison, with optional native Quanty input."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

from atomx.embedding import abacus_cf, charge_transfer_multiplet, ed_dmft, impurity
from atomx.embedding import core_spectra as cs

SOURCE = Path(__file__).resolve()
CASE = SOURCE.parents[1] / "docs/spectra_tier2/rixs/case.json"
LUA = SOURCE.with_name("tier2_rixs_quanty.lua")
P = json.loads(CASE.read_text())
INC = np.linspace(*P["incident"])
LOSS = np.linspace(*P["loss"])
CHANNELS = ("zz", "zy", "LL", "LR")
WHEEL_HASH = "f2248155efb10a827e2360e5716e2665e2dfe36e903d4ff08d28f063758ed04a"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lorentz(grid, energies, weights, width):
    """The blocked interfaces return intensities. Keep even weak lines."""
    return (width / np.pi / ((grid[:, None] - energies) ** 2 + width**2)) @ weights


def atomx_model():
    cf = charge_transfer_multiplet.cubic_crystal_field(P["ten_dq"])
    table = ed_dmft.interaction_table(ed_dmft.coulomb_cubic(P["dd"]))
    states, h = cs.build_core_sector_mb(
        14,
        np.zeros(5),
        [],
        [],
        [],
        table,
        cs.pd_coulomb(P["pd"]),
        zeta_p=P["zeta_p"],
        zeta_d=P["zeta_d"],
        eps_p=P["eps_p"],
        core_window=(5, 6),
        subtract_core_mf=False,
        h_d=cf,
    )
    nc = cs._popcount(np.array(states) >> 10)
    if np.any(h[np.ix_(nc == 5, nc == 6)]):
        raise ValueError("core sectors mixed")
    np.testing.assert_allclose(h, h.conj().T, atol=1e-12, rtol=0)
    dipole = {}
    for (d, p, q), value in cs.dipole_tensor_mb(10).items():
        z = float(q == 0)
        y = 1j * float(q != 0) / np.sqrt(2)
        for label, op in (
            ("z", z),
            ("y", y),
            ("L", (z + 1j * y) / np.sqrt(2)),
            ("R", (z - 1j * y) / np.sqrt(2)),
        ):
            key = d, p, label
            dipole[key] = dipole.get(key, 0j) + op * value
    return states, h, dipole, nc


def atomx():
    st, h, dipole, _ = atomx_model()
    kh = cs.prepare_core_kh(h, st, dipole, ns=10)
    e, weights = kh.xas_sticks("z")
    if np.count_nonzero(kh.weights) != 3 or abs(weights.sum() - 4 / 15) > 1e-9:
        raise ArithmeticError("triplet or p-d dipole sum rule")
    xas = lorentz(INC, e, weights, P["core_hwhm"])
    maps = np.empty((len(INC), len(LOSS), len(CHANNELS)))
    for j, (a, b) in enumerate(CHANNELS):
        maps[:, :, j] = kh.rixs_map(
            INC, LOSS, a, b, gamma=P["core_hwhm"], loss_hwhm=P["loss_hwhm"]
        )
    return dict(
        initial=kh.initial_eV, intermediate=kh.intermediate_eV, xas=xas, rixs=maps
    )


def load_edrixs(wheel):
    if wheel is not None:
        if digest(wheel) != WHEEL_HASH:
            raise ValueError("EDRIXS wheel hash differs from PyPI")
        # Pure Python legacy ED routines only. No compiled extension is loaded.
        sys.path.insert(0, str(wheel.resolve()))
    import edrixs

    if wheel is not None and not Path(edrixs.__file__).is_relative_to(wheel.resolve()):
        raise RuntimeError("shadowed EDRIXS wheel")
    if metadata.version("edrixs") != "0.2.0":
        raise RuntimeError("expected EDRIXS 0.2.0")
    return edrixs


def edrixs_model(ed):
    dd, pd = P["dd"], P["pd"]
    f = [
        dd["F0"],
        dd["F2"],
        dd["F4"],
        pd["F0pd"],
        pd["F2pd"],
        pd["G1pd"],
        pd["G3pd"],
        0,
        0,
    ]
    ei, en, d = ed.ed_1v1c_py(
        ("d", "p"),
        shell_level=(0.0, P["eps_p"]),
        v_soc=(P["zeta_d"],) * 2,
        c_soc=P["zeta_p"],
        v_noccu=8,
        slater=(f, f),
        v_cfmat=ed.cf_cubic_d(P["ten_dq"]),
    )
    return ei, en, d * np.sqrt(2 / 5)


def edrixs_spectra(ed, data):
    ei, en, d = data
    # Only the exactly degenerate triplet participates. A finite T avoids
    # division by zero in boltz_dist and suppresses last-bit splitting.
    common = dict(
        gamma_c=P["core_hwhm"], thin=0.0, phi=0.0, gs_list=[0, 1, 2], temperature=300.0
    )
    xas = ed.xas_1v1c_py(ei, en, d, INC, pol_type=[("linear", 0)], **common)[:, 0]
    pol = [
        ("linear", 0, "linear", 0),
        ("linear", 0, "linear", np.pi / 2),
        ("left", 0, "left", 0),
        ("left", 0, "right", 0),
    ]
    maps = ed.rixs_1v1c_py(
        ei,
        en,
        d,
        INC,
        LOSS,
        thout=0.0,
        gamma_f=P["loss_hwhm"],
        pol_type=pol,
        skip_gs=False,
        **common,
    )
    return dict(initial=ei, intermediate=en, xas=xas, rixs=maps)


def validate(a):
    for key, shape in (
        ("initial", (45,)),
        ("intermediate", (60,)),
        ("xas", (len(INC),)),
        ("rixs", (len(INC), len(LOSS), 4)),
    ):
        v = a[key]
        if v.shape != shape or not np.isrealobj(v) or not np.isfinite(v).all():
            raise ValueError(f"invalid {key} array")
        if key in ("initial", "intermediate"):
            if np.any(np.diff(v) < 0):
                raise ValueError("unsorted energies")
        elif np.min(v) < 0:
            raise ValueError("negative spectrum")
    if np.count_nonzero(a["initial"] - a["initial"][0] < 1e-8) != 3:
        raise ValueError("not the ground triplet")
    ll, lr = a["rixs"][:, :, 2], a["rixs"][:, :, 3]
    if np.linalg.norm(ll - lr) <= 0.01 * np.linalg.norm(ll):
        raise ValueError("unresolved polarization contrast")


def compare(ref, a):
    validate(ref)
    validate(a)
    energy = {k: np.max(abs(a[k] - ref[k])) for k in ("initial", "intermediate")}

    def diff(x, y):
        if not x.max():
            raise ValueError("zero reference spectrum")
        return dict(
            relative_L2=np.linalg.norm(y - x) / np.linalg.norm(x),
            peak_relative_max=abs(y - x).max() / x.max(),
        )

    metrics = {"xas": diff(ref["xas"], a["xas"])}
    for j, ch in enumerate(CHANNELS):
        metrics[ch] = diff(ref["rixs"][:, :, j], a["rixs"][:, :, j])
    passed = (
        max(energy.values()) <= 1e-8
        and max(max(m.values()) for m in metrics.values()) <= 1e-7
    )
    return dict(max_energy_error_eV=energy, spectra=metrics, passed=bool(passed))


KH = SOURCE.with_name("tier2_rixs_kh.lua")


def lua_array(x):
    if np.ndim(x) == 0:
        return format(x, ".17g")
    return "{" + ",".join(lua_array(t) for t in x) + "}"


def lua_input(replay=None):
    """Generate a standalone Quanty program or test its KH kernel with ED data."""
    scalars = {key: v for key, v in P.items() if isinstance(v, float)}
    scalars.update(P["dd"], **P["pd"])
    header = "".join(f"local {k} = {v!r}\n" for k, v in scalars.items())
    header += f"local incident = {lua_array(INC)}\nlocal loss = {lua_array(LOSS)}\n"
    if replay is None:
        setup = LUA.read_text()
    else:
        ei, en, d = replay
        z, y = d[2], d[1]
        dip = np.stack([z.real, z.imag, y.real, y.imag], axis=2)
        setup = f"local ei={lua_array(ei)}\nlocal en={lua_array(en)}\nlocal dip={lua_array(dip)}\n"
    return header + setup + KH.read_text()


def read_lua(path):
    xas = np.loadtxt(path / "xas.dat")
    data = np.loadtxt(path / "map.dat").reshape(len(INC), len(LOSS), 6)
    np.testing.assert_array_equal(xas[:, 0], INC)
    np.testing.assert_array_equal(
        data[:, :, 0], np.broadcast_to(INC[:, None], data.shape[:2])
    )
    np.testing.assert_array_equal(data[:, :, 1], np.broadcast_to(LOSS, data.shape[:2]))
    # Eigensystem can return a degenerate group in an arbitrary order. Check
    # the three input states before sorting the levels for comparison.
    ei = np.loadtxt(path / "initial.dat")
    if np.any(ei[:3] - ei.min() >= 1e-8):
        raise ValueError("wrong initial states")
    return dict(
        initial=np.sort(ei),
        intermediate=np.sort(np.loadtxt(path / "intermediate.dat")),
        xas=xas[:, 1],
        rixs=data[:, :, 2:],
    )


def execute_lua(exe, path):
    with (path.parent / (path.stem + ".log")).open("w") as f:
        subprocess.run(
            [exe.resolve(), path.name],
            cwd=path.parent,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return read_lua(path.parent)


def run(output, wheel=None, quanty=None, lua=None):
    if (
        digest(CASE)
        != "fb79ec0a74c9d34f1dc7c96c40c26e5d2647db91c9cbe9e6163323c4ad403342"
        or tuple(P["channels"]) != CHANNELS
    ):
        raise ValueError("changed frozen benchmark")
    output.mkdir(parents=True)
    native = output / "ni2.Quanty"
    native.write_text(lua_input())
    ed = load_edrixs(wheel)
    ref = atomx()
    ed_data = edrixs_model(ed)
    alt = edrixs_spectra(ed, ed_data)
    results = {"atomx": ref, "edrixs": alt}
    files = [SOURCE, CASE, LUA, KH, native]
    files.extend(
        Path(m.__file__)
        for m in (cs, charge_transfer_multiplet, ed_dmft, abacus_cf, impurity)
    )
    if wheel is not None:
        files.append(wheel)
    report = dict(
        case=P["id"],
        python=platform.python_version(),
        versions={
            n: metadata.version(n)
            for n in ("edrixs", "numpy", "scipy", "sympy", "numba")
        },
        edrixs=compare(ref, alt),
        quanty={"status": "not_run"},
        xas_peak_eV=INC[ref["xas"].argmax()],
        first_excited_gap_eV=ref["initial"][3] - ref["initial"][0],
        channels=list(CHANNELS),
    )
    if lua is not None:
        work = output / "lua_check"
        work.mkdir()
        test = work / "replay.lua"
        test.write_text(lua_input(ed_data))
        files.extend([test, lua])
        report["lua_KH_from_edrixs"] = compare(alt, execute_lua(lua, test))
    if quanty is not None:
        results["quanty"] = execute_lua(quanty, native)
        files.append(quanty)
        report["quanty"] = dict(status="ran", **compare(ref, results["quanty"]))
    report["three_engine_pass"] = bool(
        report["edrixs"]["passed"] and report["quanty"].get("passed", False)
    )
    data = {
        tag + "_" + key: value
        for tag, items in results.items()
        for key, value in items.items()
    }
    archive = output / "spectra.npz"
    np.savez_compressed(archive, incident=INC, loss=LOSS, channels=CHANNELS, **data)
    files.append(archive)
    report["sha256"] = {p.name: digest(p) for p in files}
    from importlib.resources import files as package_files

    package = package_files("edrixs")
    report["edrixs_source_sha256"] = {
        f.name: digest(f)
        for f in sorted(package.iterdir(), key=lambda x: x.name)
        if f.name.endswith(".py")
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {key: report[key] for key in ("edrixs", "quanty", "three_engine_pass")},
            indent=2,
        )
    )
    if any(
        not report[key].get("passed", True)
        for key in ("edrixs", "quanty", "lua_KH_from_edrixs")
        if key in report
    ):
        raise ArithmeticError("spectral comparison failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="new directory for inputs, arrays and report"
    )
    parser.add_argument(
        "--edrixs-wheel",
        type=Path,
        help="verified PyPI wheel, or use installed edrixs 0.2.0",
    )
    parser.add_argument("--quanty", type=Path, help="authorized Quanty executable")
    parser.add_argument(
        "--lua",
        type=Path,
        help="ordinary Lua executable to test the KH kernel on EDRIXS ED data",
    )
    args = parser.parse_args()
    run(args.output, args.edrixs_wheel, args.quanty, args.lua)
