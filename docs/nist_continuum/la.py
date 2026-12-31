"""Periodic formal-charge boundary and multi-radial La final states."""

import argparse
import hashlib
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from scipy.linalg import eigh

from atomx.properties.transitions import la_radial as rad
from docs.nist_mixed import la as prior

old = prior.old
EV = prior.HARTREE_EV
MAIN = (0.38, 30, 5.3)
CHECK = (0.29, 26, 4.7)


def field(tag, settings):
    a, c = old.LATTICE[tag]
    cell = np.array([a, a, c]) / prior.AO
    p, q = old.Z_LA, old.Z_O
    motif = np.array(
        [
            [0, 0, p],
            [0, 0, -p],
            [0, 0, 0],
            [0.5, 0, 0],
            [0, 0.5, 0],
            [0, 0, q],
            [0, 0, -q],
        ]
    )
    coords = (np.vstack([motif, motif + 0.5]) - [0, 0, p]) * cell
    charges = np.tile([3, 3, 2, -2, -2, -2, -2], 2)
    explicit = np.vstack([np.zeros(3), old.cage(a, c)])
    result = rad.ewald(cell, coords, charges, explicit, *settings)
    if result.charges[result.omit].sum() != -15:
        raise ValueError("fragment mismatch")
    return result


def molecule(tag, variant):
    la, o = prior.BASIS[variant]
    cage = old.cage(*old.LATTICE[tag])
    return gto.M(
        atom=[("La", np.zeros(3)), *[("O", v) for v in cage]],
        basis={"La": la, "O": o},
        ecp={"La": la},
        unit="Bohr",
        charge=-15,
        verbose=0,
        max_memory=1900,
    )


def embedded(mol, tag):
    p, r = field(tag, MAIN), field(tag, CHECK)
    v, w = [x.potential_matrix(mol) for x in (p, r)]
    u, y = [x.at(mol.atom_coords()) for x in (p, r)]
    dv = (
        np.max(
            np.abs(eigh(v - w, mol.intor_symmetric("int1e_ovlp"), eigvals_only=True))
        )
        * EV
    )
    du = np.max(abs(u - y)) * EV
    info = dict(
        ao_diff_eV=dv,
        nuclear_diff_eV=du,
        site_potential_Ha=u.tolist(),
        real=len(p.charges),
        reciprocal_pairs=len(p.reciprocal),
    )
    print(tag, info, flush=True)
    if max(dv, du) >= 0.001:
        raise ValueError("electrostatic truncation")
    return v, u, info


def solve(tag, variant):
    mol = molecule(tag, variant)
    if mol.nelectron != 98 or mol.atom_nelec_core(0) != 46:
        raise ValueError("wrong ECP or electron count")
    v, u, info = embedded(mol, tag)
    mf = scf.RHF(mol).density_fit(auxbasis=prior.AUX)
    h = mf.get_hcore() - v
    enuc = mol.energy_nuc() + mol.atom_charges() @ u
    mf.get_hcore = lambda *args: h
    mf.energy_nuc = lambda: enuc
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 2e-6
    mf.max_cycle = 220
    mf.chkfile = None
    mf.kernel()
    if not mf.converged:
        mf.diis_space = 16
        mf.kernel(dm0=mf.make_rdm1())
    c = mf.mo_coeff
    grad = np.linalg.norm(2 * c[:, 49:].T @ mf.get_fock() @ c[:, :49])
    gap = mf.mo_energy[49] - mf.mo_energy[48]
    info.update(energy_Ha=mf.e_tot, gradient_Ha=grad, gap_Ha=gap, cycles=mf.cycles)
    print("SCF", tag, variant, grad, gap, mf.cycles, mf.e_tot, flush=True)
    if (
        not mf.converged
        or not grad < 1e-5
        or not gap > 0
        or not np.all(mf.mo_occ[:49] == 2)
    ):
        raise ValueError("nonstationary periodic-boundary fragment")
    return mf, info


def target(atom, count):
    """Hole-located radial order. No hole potential enters TDA."""
    frame = prior.atomic_frame(atom, True)
    f = atom.get_fock() - atom.get_veff(dm=frame[:, 1:4] @ frame[:, 1:4].T / 3)
    s = atom.get_ovlp()
    ao = prior.angular_ids(atom.mol, 3).reshape(-1, 7)
    if not 1 <= count <= len(ao):
        raise ValueError("incomplete 4f basis")
    ix = np.ix_(ao[:, 0], ao[:, 0])
    roots, coeff = eigh(f[ix], s[ix])
    extra = np.zeros((len(s), 7 * count))
    extra[ao.ravel()] = np.kron(coeff[:, :count], np.eye(7))
    np.testing.assert_allclose(
        f @ extra, (s @ extra) * np.repeat(roots[:count], 7), rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(frame[:, 4:], extra[:, :7], rtol=0, atol=1e-10)
    return np.column_stack([frame[:, :4], extra])


def partition(mf, frame):
    from scipy.linalg import null_space

    s, f = mf.get_ovlp(), mf.get_fock()
    no = mf.mol.nelectron // 2
    c = mf.mo_coeff
    local = np.pad(frame, ((0, len(s) - len(frame)), (0, 0)))

    def split(mos, seed):
        rot, w = prior.lig.isometry(mos.T @ s @ seed, min_weight=1e-10)
        rest = mos @ null_space(rot.T)
        e, u = np.linalg.eigh(rest.T @ f @ rest)
        return mos @ rot, rest @ u, e, w

    p, donor, do, wp = split(c[:, :no], local[:, :4])
    a, other, dv, wa = split(c[:, no:], local[:, 4:])
    holes = np.column_stack([p[:, 1:], donor])
    orbitals = np.column_stack([holes, a, other])
    np.testing.assert_allclose(
        orbitals.T @ s @ orbitals, np.eye(len(s) - 1), atol=1e-8, rtol=0
    )
    info = dict(occupied_weight=wp.min(), f_weights=wa.tolist())
    if no > 4:
        idx = np.concatenate([prior.angular_ids(mf.mol, 1, i) for i in range(1, 10)])
        overlap = (s @ donor)[idx]
        op = overlap.T @ np.linalg.solve(s[np.ix_(idx, idx)], overlap)
        weights, t = np.linalg.eigh(op)
        info.update(
            oxygen_p_edges=weights[[17, 18]].tolist(), oxygen_p_trace=np.trace(op)
        )
        if weights[17] < 0.5 < weights[18]:
            valence = p[:, 1:].T @ f @ donor @ t[:, 18:]
            info["p_hopping_eV"] = (
                EV * np.linalg.svd(valence, compute_uv=False)
            ).tolist()
    metric = np.kron(p[:, 1:].T @ s @ local[:, 1:4], a.T @ s @ local[:, 4:])
    return (
        orbitals,
        holes.T @ f @ holes,
        a.T @ f @ a,
        dv[None, :] - do[:, None],
        metric,
        info,
    )


def project(mf, frame):
    orbitals, fo, fv, gap, metric, info = partition(mf, frame)
    nh, nv = len(fo), len(fv)
    top = nh + nv
    b = np.empty((mf.with_df.get_naoaux(), top, len(orbitals) - 1))
    row = 0
    for pack in mf.with_df.loop(blksize=24):
        b[row : row + len(pack)] = (
            orbitals[:, :top].T @ lib.unpack_tril(pack) @ orbitals
        )
        row += len(pack)
    if row != len(b):
        raise ValueError("missing integrals")
    boo = b[:, :nh, :nh]
    bvv = b[:, nh:top, nh:top]
    bov = b[:, :nh, nh:top]
    blocks = prior.lig.tda_blocks(fo, fv, boo, bvv, bov)
    react = None
    if nh > 3:
        _, react, residual = prior.lig.reaction(
            boo[:, :3, :3], bvv, b[:, 3:nh, top:], gap
        )
        info.update(
            screening_range_eV=(EV * np.linalg.eigvalsh(react)[[0, -1]]).tolist(),
            screening_residual=residual,
            gap_eV=gap.min() * EV,
        )
    return np.asarray(blocks) * EV, None if react is None else react * EV, metric, info


def observe(tag, raw, h, indices, c, source, *, fine=False):
    meta, x, y = raw
    if meta["id"] != old.rixs.PREFIX + tag or h.shape[0] != h.shape[1]:
        raise ValueError("invalid film or final basis")
    if not np.max(abs(h - h.T)) < 1e-9:
        raise ArithmeticError("non-Hermitian multiplets")
    e, v = np.linalg.eigh(h)
    residue = np.max(abs(h @ v - v * e))
    if not e[0] > 0 or not residue < 1e-8:
        raise ArithmeticError(f"invalid excitation spectrum {e[0]} {residue}")
    p = v[indices].T @ c
    np.testing.assert_allclose(p.conj().T @ p, np.eye(84), rtol=0, atol=1e-9)
    keys = [k for k, _ in old.BASIS]
    d1 = [k == old.D1 for k in keys]
    d2 = [k == old.D2 for k in keys]
    narrow = p[:, d1]
    weights = np.mean(abs(narrow) ** 2, axis=1)
    peak = e @ weights
    delta = e @ np.mean(abs(p[:, d2]) ** 2, axis=1) - peak
    mean_local = np.vdot(c[:, d1], h[np.ix_(indices, indices)] @ c[:, d1]) / 3
    np.testing.assert_allclose(mean_local, peak, rtol=0, atol=1e-9)
    width = np.sqrt((e - peak) ** 2 @ weights)
    amplitudes = source.copy()
    amplitudes[[k not in (old.D1, old.D2) for k in keys]] = 0
    b = (p @ amplitudes.reshape(84, 9)) * np.maximum(old.rixs.INCIDENT - e, 0)[
        :, None
    ] ** 1.5
    strength = np.linalg.norm(b) ** 2
    b /= np.sqrt(strength)

    def spectrum(nodes):
        t, q = np.polynomial.hermite.hermgauss(nodes)
        grid = x[:, None] + t * old.rixs.FWHM / np.sqrt(4 * np.log(2))
        r = prior.lig.response(grid.ravel(), e, narrow, b, old.rixs.GAMMA)
        return r.reshape(grid.shape) @ q / np.sqrt(np.pi)

    intensity = spectrum(16)
    area = old.rixs.trapezoid(intensity, x)
    _, obs, uncertainty = old.rixs.FILMS[tag]
    item = dict(
        n=len(e),
        spectrum_range_eV=e[[0, -1]].tolist(),
        residual_eV=residue,
        d1_eV=peak,
        d1_error_eV=peak - obs,
        d1_sigma_eV=width,
        d2_minus_d1_eV=delta,
        within=bool(abs(peak - obs) <= uncertainty),
        in_window_d1_weight=weights[(x[0] <= e) & (e <= x[-1])].sum(),
        maximum_eV=x[intensity.argmax()],
        window_fraction=area,
        source_strength=strength,
        absolute=old.compare(x, y, intensity),
        normalized_profile=(intensity / area).tolist(),
    )
    if fine:
        diff = np.max(abs(spectrum(32) - intensity)) / intensity.max()
        if not diff < 1e-7:
            raise ArithmeticError("unconverged profile")
        item["quad_relative"] = diff
    return item


def evaluate(
    tag,
    raw,
    rotation,
    levels,
    source,
    mat,
    gas,
    response,
    metric,
    *,
    active=False,
    fine=False,
):
    h, indices, c, info = rad.embed(
        mat, gas, response, rotation, levels, metric, active=active
    )
    data = observe(tag, raw, h, indices, c, source, fine=fine)
    return data | info


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(mf):
    """Canonicalize mapping keys only. Keep shell, atom and AO orders intact."""
    return digest(
        repr(
            (
                dict(sorted(mf.mol._basis.items())),
                dict(sorted(mf.mol._ecp.items())),
                dict(sorted(mf.with_df.auxmol._basis.items())),
                mf.mol.atom_coords().tolist(),
            )
        ).encode()
    )


def batch(job):
    tag, method, raw, previous, rot, levels, source, atomic = job
    start = time.perf_counter()
    variant = "small_O" if method == "small" else "main"
    if method == "border":
        mf, ground = prior.solve(tag, variant)
        before = previous["fragments"]["main"]["ground"]
        if abs(ground["energy_Ha"] - before["energy_Ha"]) > 1e-8:
            raise ArithmeticError("different finite boundary")
    else:
        mf, ground = solve(tag, variant)
    scf_wall = time.perf_counter() - start
    if (
        fingerprint(mf)
        != previous["fragments"][variant]["ground"]["atomic_input_sha256"]
    ):
        raise ValueError("input basis/geometry drift")
    ground["atomic_input_sha256"] = fingerprint(mf)
    ground["ao"] = mf.mol.nao
    ground["aux"] = mf.with_df.get_naoaux()
    ground["occupied"] = mf.mol.nelectron // 2
    result, fields = {}, {}
    for count in {"border": (1, 3), "periodic": (1, 2, 3), "small": (3,)}[method]:
        frame, gas = atomic[count]
        mat, response, metric, info = project(mf, frame)
        info.update(
            matrix_sha256={
                k: digest(x.tobytes())
                for k, x in (
                    ("scalar", mat),
                    ("screening", response),
                    ("metric", metric),
                )
            }
        )
        fields[str(count)] = info
        key = method + str(count)
        arguments = (tag, raw, rot, levels, source, mat, gas)
        result[key] = evaluate(
            *arguments, response, metric, fine=count == 3 and method == "periodic"
        )
        if key == "border1":
            check = previous["models"]["hole"]
            e = abs(result[key]["d1_eV"] - check["d1_eV"])
            err = np.max(
                abs(
                    np.subtract(
                        result[key]["normalized_profile"], check["normalized_profile"]
                    )
                )
            ) / max(check["normalized_profile"])
            result[key].update(d1_replay_eV=e, profile_replay_relative=err)
            # Distinguish the fresh SCF from a representation change. Replay
            # the previous complex Hamiltonian on exactly the same matrices.
            original = prior.lig.transfer_blocks(mat, gas, rot, response)
            original[:84, :84] += np.diag(levels)
            control = prior.observe(tag, raw, original, source, extended=True)
            dr = abs(result[key]["d1_eV"] - control["d1_eV"])
            dp = np.max(
                abs(
                    np.subtract(
                        result[key]["normalized_profile"], control["normalized_profile"]
                    )
                )
            ) / max(control["normalized_profile"])
            print(
                "Replay",
                tag,
                e,
                err,
                dr,
                dp,
                ground["cycles"],
                ground["gradient_Ha"],
                flush=True,
            )
            result[key].update(
                same_matrix_eV=dr,
                same_matrix_profile_relative=dp,
                archive_ok=bool(max(e, err) <= 1e-6),
            )
            if max(dr, dp) > 1e-6:
                raise ArithmeticError("failed single radial same-matrix recovery")
        if key in ("periodic3", "periodic2", "small3"):
            result[key + "_active"] = evaluate(
                *arguments, response, metric, active=True, fine=key == "periodic3"
            )
        if key == "periodic3":
            result[key + "_unscreened"] = evaluate(
                *arguments, np.zeros_like(response), metric
            )
    timing = dict(
        scf_wall_s=scf_wall,
        wall_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(
        tag,
        method,
        timing,
        {
            k: (
                round(v["d1_eV"], 5),
                round(v["window_fraction"], 4),
                round(v["absolute"]["r"], 4),
            )
            for k, v in result.items()
        },
        flush=True,
    )
    return tag, method, dict(ground=ground, subspaces=fields), result


HERE = Path(__file__).resolve().parent
PREVIOUS = Path(prior.__file__).resolve().with_suffix(".json")


def sources():
    extra = (Path(rad.__file__).resolve(), HERE / "la.py", PREVIOUS)
    return prior.sources() | {
        str(p.relative_to(HERE.parents[1])): digest(p.read_bytes()) for p in extra
    }


def summary(scans):
    if scans.keys() != old.LATTICE.keys():
        raise ValueError("four films required")
    models = {k: v["models"] for k, v in scans.items()}
    summary = {}
    for name in models["lco"]:
        items = [x[name] for x in models.values()]
        steps = np.diff([models[k][name]["d1_eV"] for k in ("lcco", "lsco", "lbco")])
        mae = np.mean([abs(x["d1_error_eV"]) for x in items])
        against = {}
        for ref in ("hole", "screened", "TDA"):
            pairs = [(d[name], d[ref]) for d in models.values()]
            comp = dict(
                lower_mae=bool(
                    mae < np.mean([abs(b["d1_error_eV"]) for a, b in pairs])
                ),
                higher_r=all(a["absolute"]["r"] > b["absolute"]["r"] for a, b in pairs),
                lower_R=all(a["absolute"]["R"] < b["absolute"]["R"] for a, b in pairs),
                higher_area=all(
                    a["window_fraction"] > b["window_fraction"] for a, b in pairs
                ),
            )
            against[ref] = comp
        summary[name] = dict(
            mae_d1_eV=mae,
            mean_r=np.mean([x["absolute"]["r"] for x in items]),
            mean_R=np.mean([x["absolute"]["R"] for x in items]),
            mean_window=np.mean([x["window_fraction"] for x in items]),
            all_within=all(x["within"] for x in items),
            doped_steps_eV=steps.tolist(),
            doped_order=bool(np.all(steps < 0)),
            against=against,
        )
    for suffix in ("", "_active"):
        main = "periodic3" + suffix
        data = summary[main]
        checks = {}
        for k, test in [
            ("radial", "periodic2" + suffix),
            ("oxygen", "small3" + suffix),
        ]:
            checks[k] = {
                m: max(abs(d[test][m] - d[main][m]) for d in models.values())
                for m in ("d1_eV", "maximum_eV", "window_fraction")
            }
        data.update(
            changes=checks,
            numerical_pass=bool(
                all(v < 0.01 for d in checks.values() for v in d.values())
            ),
        )
    return summary


def report(asd, workers):
    if not 1 <= workers <= 4 or lib.num_threads() != 1:
        raise ValueError("one library thread, up to four workers")
    start = time.perf_counter()
    initial = sources()
    previous = json.loads(PREVIOUS.read_bytes())
    if previous["source_sha256"] != prior.sources():
        raise ValueError("base identity mismatch")
    table = old.base.read_asd(asd)
    record, w, source, basis = old.atomic(
        100, json.loads(old.HISTORY.read_bytes()), "davidson"
    )
    record["score"] = old.base.score(
        {k: record["levels"][old.base.label(k)] for k in old.KEYS}, table
    )
    rot, _ = prior.recouple(basis)
    atom, atom_info = prior.solve("", "main")
    if (
        fingerprint(atom)
        != previous["films"]["lco"]["fragments"]["main"]["gas_ground"][
            "atomic_input_sha256"
        ]
    ):
        raise ValueError("gas scalar input changed")
    atomic = {}
    for count in (1, 2, 3):
        f = target(atom, count)
        gas, _, _, _ = project(atom, f)
        atomic[count] = f, gas
    raw = old.rixs.films(old.rixs.records())
    scans = {}
    for tag in old.LATTICE:
        ref = previous["films"][tag]
        identity = {k: ref[k] for k in ("id", "data_sha256", "sha256")}
        if any(raw[tag][0][k] != v for k, v in identity.items()):
            raise ValueError("changed experimental data")
        models = {
            k: ref["models"][k].copy() for k in ("atom", "hole", "screened", "TDA")
        }
        models["TDA"]["window_fraction"] = models["TDA"]["absolute"]["window_fraction"]
        scans[tag] = dict(**identity, models=models, fragments={})
    _, free = atomic[3]
    n = len(free[0])
    replay = evaluate(
        "lco", raw["lco"], rot, w, source, free, free, np.zeros((n, n)), np.eye(n)
    )
    bare = scans["lco"]["models"]["atom"]
    record["free_replay_error"] = max(
        abs(replay["absolute"][k] - bare["absolute"][k]) for k in ("r", "R")
    )
    if record["free_replay_error"] > 1e-8:
        raise ArithmeticError("gas replay failed")
    print("Gas wall", time.perf_counter() - start, flush=True)
    jobs = [
        (tag, method, raw[tag], previous["films"][tag], rot, w, source, atomic)
        for method in ("border", "periodic", "small")
        for tag in old.LATTICE
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tag, method, data, models in pool.map(batch, jobs):
            scans[tag]["fragments"][method] = data
            scans[tag]["models"].update(models)
    if initial != sources():
        raise ValueError("changed sources during solve")
    return dict(
        baseline="b9bad44f",
        source_sha256=initial,
        pySCF=pyscf.__version__,
        NIST_sha256=old.base.TSV_SHA,
        NIST_url=old.base.SOURCE,
        structure=dict(
            lattice=old.LATTICE,
            doi=previous["lattice_doi"],
            prototype=previous["prototype"],
            z_La=old.Z_LA,
            z_O=old.Z_O,
        ),
        Ewald=dict(main=MAIN, check=CHECK),
        atomic_TDA_sha256={str(k): digest(a.tobytes()) for k, (_, a) in atomic.items()},
        atomic_RHF=atom_info,
        atom=record,
        films=scans,
        summary=summary(scans),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asd", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    data = report(args.asd, args.workers)
    args.output.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(data["summary"]["periodic3"])
