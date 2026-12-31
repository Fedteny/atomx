"""Independent all-electron radial moments of the projected La IV gas multiplet."""

import json
import resource
from pathlib import Path
from time import monotonic

import numpy as np

from docs.nist_causal import la_local as model
from docs.nist_poles import film

old, prev, digest = model.old, model.prev, model.digest


def spin_density(basis, key):
    """Magnetic average of the f component, tracing the 5p hole and both spins."""
    r, w, u, (ps, p), (hs, h) = basis
    pick = [a == key for a, _ in old.BASIS]
    spin = np.array([(k, m) for _, k, m in ps])
    common = np.all(spin[:, None, :] == spin[None, :, :], axis=-1)
    particles = p[[i for i, *_ in ps]]
    hole = h[[i for i, *_ in hs]]
    gram = np.einsum("iar,jar,r->ij", hole, hole, w, optimize=True)
    hspin = np.array([(k, m) for _, k, m in hs])
    gram *= np.all(hspin[:, None, :] == hspin[None, :, :], axis=-1)
    rho = np.einsum(
        "ijk,lnk,jn->il", u[:, :, pick], u[:, :, pick], gram, optimize=True
    ) / sum(pick)
    rho *= common
    coeff = np.einsum("ij,iar,jar->r", rho, particles, particles, optimize=True)
    return particles, rho, coeff


def orbital(atom, frame, r):
    from pyscf import gto

    result = np.zeros_like(r)
    loc = atom.mol.ao_loc_nr()
    for i in range(atom.mol.nbas):
        if atom.mol.bas_angular(i) != 3:
            continue
        exponents = atom.mol.bas_exp(i)
        norm = gto.gto_norm(3, exponents)
        c = atom.mol.bas_ctr_coeff(i) @ frame[loc[i] : loc[i + 1] : 7, 4]
        result += (c * norm) @ np.exp(-exponents[:, None] * r[None, :] ** 2) * r**4
    return result


def prepare(directory, asd, write_atom=False):
    start = monotonic()
    saved = film.load()["gas"]
    if digest(asd.read_bytes()) != saved["NIST_sha256"]:
        raise ValueError("La IV external table changed")
    data = json.loads(old.HISTORY.read_bytes())
    record, levels, source, basis = old.atomic(100, data, "davidson")
    rot, _ = prev.prior.recouple(basis)
    score = old.base.score(
        {k: record["levels"][old.base.label(k)] for k in old.KEYS},
        old.base.read_asd(asd),
    )
    for k, x in score["errors_eV"].items():
        if abs(x - saved["score"]["errors_eV"][k]) > 1e-8:
            raise ArithmeticError("changed gas excitation")
    values = dict(rotation=rot, source=source, levels=levels)
    if {k: digest(a.tobytes()) for k, a in values.items()} != saved["matrix_sha256"]:
        raise ValueError("atomic basis changed")
    if write_atom:
        info = dict(saved)
        info.pop("matrix_sha256")
        with (directory / "atom.npz").open("xb") as stream:
            np.savez(stream, info=json.dumps(info), **values)
    r, w, *_ = basis
    states = {}
    for key, name in ((old.D1, "D1"), (old.D2, "D2")):
        radial, rho, density = spin_density(basis, key)
        norm = w @ density
        if not (0.5 < norm <= 1 + 1e-8 and np.min(density) > -1e-12):
            raise ArithmeticError("unidentified shell")
        tests = {}
        for zeta in (0, 2, 3, 4):
            b, probe = model.contract(zeta)
            atom, gas = model.solve(b, "")
            frame = prev.target(atom, 3)
            f = orbital(atom, frame, r)
            size = model.radial(atom, frame)[0]
            np.testing.assert_allclose(
                [w @ f**2, w @ ((f * r) ** 2)], [1.0, size**2], rtol=0, atol=1e-6
            )
            overlap = radial[:, 0] @ (w * f)
            tests[str(zeta)] = dict(
                rms_bohr=size,
                overlap_fraction=overlap @ rho @ overlap / norm,
                probe=probe,
                input_sha256=gas["input_sha256"],
            )
        states[name] = dict(
            weight=norm, rms_bohr=np.sqrt((w * r**2) @ density / norm), shells=tests
        )
        print(
            name,
            norm,
            states[name]["rms_bohr"],
            [(k, x["rms_bohr"], x["overlap_fraction"]) for k, x in tests.items()],
            flush=True,
        )
    row = dict(
        states=states,
        source=digest(Path(__file__).read_bytes()),
        model_sources=model.sources(),
        score=score,
        atoms=saved["matrix_sha256"],
        wall_s=monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (directory / "radius.json").write_text(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("asd", type=Path)
    ap.add_argument("--write-atom", action="store_true")
    a = ap.parse_args()
    prepare(a.directory, a.asd, a.write_atom)
