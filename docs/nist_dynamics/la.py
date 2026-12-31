"""Periodic PBE removal states and a LaO9 final-state bath at fixed geometry."""

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib
from pyscf.dft import libxc
from pyscf.pbc import dft, gto, tools
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import expit

from atomx.properties.transitions import la_bath as bath
from docs.nist_continuum import la as prev

HERE = Path(__file__).resolve().parent
EV = prev.EV
old = prev.old
SIGMA = 0.01
MODES = {"main": (50, 2), "fine": (65, 2), "gamma": (50, 1)}


def cell(tag, cutoff):
    a, c = old.LATTICE[tag]
    p, q = old.Z_LA, old.Z_O
    xyz = np.array(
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
    path = Path(gto.__file__).parent / "basis/BASIS_MOLOPT_UCL"
    basis = path.read_text()
    header = "La DZVP-MOLOPT-SR-GTH DZVP-MOLOPT-SR-GTH-q11"
    section = basis[basis.index(header) :].splitlines()
    la = gto.basis.parse("\n".join(section[:10]))
    model = gto.Cell()
    model.a = np.diag([a, a, c])
    model.atom = list(
        zip(
            ["La", "La", "Cu", "O", "O", "O", "O"] * 2,
            np.vstack([xyz, xyz + 0.5]) % 1 @ model.a,
            strict=True,
        )
    )
    model.basis = dict(La=la, Cu="gth-szv-molopt-sr", O="gth-szv-molopt-sr")
    model.pseudo = "gth-pbe"
    model.ke_cutoff = cutoff
    model.precision = 1e-7
    model.max_memory = 1900
    model.verbose = 0
    model.build()
    if (
        model.nelectron != 114
        or model.nao != 154
        or list(model._pseudo["La"][0]) != [4, 6, 1]
    ):
        raise ValueError("unexpected GTH space")
    return model


def real(a):
    a = np.asarray(a)
    if not np.max(abs(a.imag)) < 1e-9:
        raise ValueError("not a real Bloch frame")
    return a.real


def occupations(e):
    def filling(mu):
        return 2 * expit((mu - e) / SIGMA)

    mu = brentq(
        lambda x: filling(x).sum() / len(e) - 114, e.min() - 1, e.max() + 1, xtol=1e-14
    )
    return filling(mu), mu


def periodic_grid(c, k):
    m = c.mesh
    grid = c.get_uniform_grids()
    ao = np.empty((len(k), 4, len(grid), c.nao))
    for i, point in enumerate(k):
        ao[i] = real(dft.numint.eval_ao(c, grid, kpt=point, deriv=1))
    cg = tools.get_coulG(c)
    weight = c.vol / len(grid)

    def evaluate(d):
        rho = sum(
            np.einsum("pgi,gi->pg", a, a[0] @ di) for a, di in zip(ao, d, strict=True)
        ) / len(k)
        rho[1:] *= 2
        v = libxc.eval_xc_eff("PBE", rho, deriv=1)
        v[0] += tools.ifft(tools.fft(rho[0], m) * cg, m).real
        v[0] *= 0.5
        vks = weight * np.array([a[0].T @ np.einsum("pgi,pg->gi", a, v) for a in ao])
        return vks + vks.transpose(0, 2, 1), rho[0].sum() * weight

    return evaluate


def solve(job):
    tag, mode, directory = job
    start = time.monotonic()
    cutoff, nk = MODES[mode]
    c = cell(tag, cutoff)
    k = c.make_kpts([nk, nk, 1])
    s = real(c.pbc_intor("int1e_ovlp", hermi=1, kpts=k))
    mf = dft.KRKS(c, k)
    mf.xc = "PBE"
    h_pair = mf.get_hcore(kpts=np.concatenate([k, -k]))
    h = real((h_pair[: len(k)] + h_pair[len(k) :]) * 0.5)
    pair_error = np.max(abs(h_pair[: len(k)] - h_pair[len(k) :]))
    print(tag, mode, "k pair", pair_error, flush=True)
    evaluate = periodic_grid(c, k)
    d = real(mf.get_init_guess(key="minao"))
    diis = lib.diis.DIIS()
    diis.space = 12
    for cycle in range(1, 131):  # noqa: B007 - final iteration is recorded below
        v, n = evaluate(d)
        f = h + v
        err = f @ d @ s
        err -= err.transpose(0, 2, 1).copy()
        f_diis = diis.update(f, err)
        e, u = map(
            np.asarray,
            zip(*(eigh(a, b) for a, b in zip(f_diis, s, strict=True)), strict=True),
        )
        o, mu = occupations(e)
        dm = (u * o[:, None, :]) @ u.transpose(0, 2, 1)
        change = np.linalg.norm(dm - d)
        if np.linalg.norm(err) < 1e-7 and change < 1e-6:
            break
        d = 0.6 * dm + 0.4 * d
    else:
        raise ArithmeticError(f"unconverged {job}, {change}")
    v, n = evaluate(dm)
    f = h + v
    residual = np.linalg.norm(
        u.transpose(0, 2, 1) @ f @ u - np.eye(c.nao) * e[:, None, :]
    )
    electron = np.einsum("kij,kji->", s, dm) / len(k)
    info = dict(
        tag=tag,
        k_pair_difference_Ha=pair_error,
        mode=mode,
        cutoff_Ha=cutoff,
        mesh=c.mesh.tolist(),
        k=c.get_scaled_kpts(k).tolist(),
        smearing_Ha=SIGMA,
        cycles=cycle,
        change=change,
        residual_Ha=residual,
        integrated_number=n,
        electrons=electron,
        mu_Ha=mu,
        overlap_min=np.min(np.linalg.eigvalsh(s)),
        bands=e.tolist(),
        occupations=o.tolist(),
        input_sha256=prev.digest(
            repr(
                (
                    dict(sorted(c._basis.items())),
                    dict(sorted(c._pseudo.items())),
                    c.atom_coords().tolist(),
                    c.a.tolist(),
                )
            ).encode()
        ),
        operator_sha256=prev.digest(f.tobytes() + s.tobytes()),
    )
    if not (residual < 1e-5 and abs(electron - 114) < 1e-8 and abs(n - 114) < 0.01):
        raise ArithmeticError(f"stationarity {job} {residual} {n}")
    if tag == "lco" and mode == "gamma":
        contrast = np.max(abs(real(mf.get_veff(c, dm)) - v))
        info["pySCF_operator_max_Ha"] = contrast
        if not contrast < 1e-7:
            raise ArithmeticError(f"PySCF operator {contrast}")
    info.update(
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    dest = Path(directory) / f"{tag}_{mode}.npz"
    np.savez(
        dest,
        S=s,
        C=u,
        info=json.dumps(info, allow_nan=False),
        producer=prev.digest(Path(__file__).read_bytes()),
    )
    print(tag, mode, info["wall_s"], cycle, residual, n, info["peak_KiB"], flush=True)


def electronic(directory, workers):
    jobs = [(tag, mode, directory) for mode in MODES for tag in old.LATTICE]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(solve, jobs))


def remove(tag, mode, e, o, u, s):
    cutoff, nk = MODES[mode]
    m = cell(tag, cutoff)
    k = m.get_scaled_kpts(m.make_kpts([nk, nk, 1]))
    las = [i for i in range(m.natm) if m.atom_symbol(i) == "La"]
    ox = [i for i in range(m.natm) if m.atom_symbol(i) == "O"]
    la_indices = np.array([prev.prior.angular_ids(m, 1, i) for i in las])
    o_indices = np.concatenate([prev.prior.angular_ids(m, 1, i) for i in ox])
    frames, en, info = bath.periodic_shells(e * EV, o, u, s, la_indices, o_indices)
    if mode == "gamma":
        return None, info
    cage = old.cage(*old.LATTICE[tag])
    coords = (
        cage[:, None, :] + m.atom_coords()[0] - m.atom_coords()[ox]
    ) @ np.linalg.inv(m.lattice_vectors())
    distance = np.linalg.norm(coords - np.rint(coords), axis=-1)
    if not np.all((distance < 1e-7).sum(axis=1) == 1):
        raise ValueError("unmatched oxygen sites")
    sites = distance.argmin(axis=1)
    shifts = np.rint(coords[np.arange(9), sites]).astype(int)
    frame = bath.cage_frame(frames, k, sites, shifts)
    h, report = bath.bath_block(en, frame)
    info.update(
        report,
        sites=sites.tolist(),
        images=shifts.tolist(),
        cage_eV=np.trace(h[:27, :27]) / 27,
    )
    return h, info


def donor(mf, frame):
    orbitals, fo, fv, *_ = prev.partition(mf, frame)
    s = mf.get_ovlp()
    donor = orbitals[:, 3:48]
    shells = [prev.prior.angular_ids(mf.mol, 1, i) for i in range(1, 10)]
    idx = np.concatenate(shells)
    v = (s @ donor)[idx]
    w, u = np.linalg.eigh(v.T @ np.linalg.solve(s[np.ix_(idx, idx)], v))
    if not w[17] < 0.5 < w[18]:
        raise ValueError("oxygen p directions unresolved")
    principal = u[:, 18:]
    # Align with the periodic valence functions by cross-basis overlap.
    from pyscf import gto as molecular

    probe = molecular.M(
        atom=[("O", r) for r in mf.mol.atom_coords()[1:]],
        basis="gth-szv-molopt-sr",
        unit="Bohr",
        verbose=0,
    )
    idx = np.concatenate([prev.prior.angular_ids(probe, 1, i) for i in range(9)])
    t = probe.intor_symmetric("int1e_ovlp")[np.ix_(idx, idx)]
    cross = molecular.intor_cross("int1e_ovlp", mf.mol, probe)[:, idx]
    seed = (donor @ principal).T @ cross @ bath.inverse_root(t)
    orth, wt = prev.prior.lig.isometry(seed, min_weight=1e-10)
    return principal @ orth, fo * EV, fv * EV, wt.min()


def fragment(job):
    tag, variant, directory = job
    start = time.monotonic()
    ref = json.loads(prev.HERE.joinpath("la.json").read_bytes())["films"][tag]
    mf, ground = prev.solve(tag, variant)
    method = "periodic" if variant == "main" else "small"
    ground["atomic_input_sha256"] = prev.fingerprint(mf)
    if (
        ground["atomic_input_sha256"]
        != ref["fragments"][method]["ground"]["atomic_input_sha256"]
    ):
        raise ValueError("fragment identity")
    atom, _ = prev.prior.solve("", "main")
    fields = {}
    arrays = {}
    for count in [3, 2] if variant == "main" else [3]:
        frame = prev.target(atom, count)
        gas = prev.project(atom, frame)[0]
        mat, resp, metric, info = prev.project(mf, frame)
        basis, fo, fv, weight = donor(mf, frame)
        info.update(
            donor_orientation_min=weight,
            local_O2p_minus_La5p_eV=np.trace(basis.T @ fo[3:, 3:] @ basis) / 27
            - np.trace(fo[:3, :3]) / 3,
        )
        values = dict(
            gas=gas, mat=mat, resp=resp, metric=metric, basis=basis, fo=fo, fv=fv
        )
        info["matrix_sha256"] = {k: prev.digest(x.tobytes()) for k, x in values.items()}
        fields[str(count)] = info
        arrays.update({k + str(count): x for k, x in values.items()})
    data = dict(
        ground=ground,
        fields=fields,
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    np.savez(
        Path(directory) / f"{tag}_{variant}_cluster.npz",
        info=json.dumps(data, allow_nan=False),
        **arrays,
    )
    print(
        tag,
        variant,
        data["wall_s"],
        weight,
        info["local_O2p_minus_La5p_eV"],
        flush=True,
    )


# The dynamical response is evaluated separately from the two SCFs.
VARIANTS = {
    "bath": ("main", "3", "main", "dynamic"),
    "small": ("small_O", "3", "main", "dynamic"),
    "fine": ("main", "3", "fine", "dynamic"),
    "double": ("main", "2", "main", "dynamic"),
    "static": ("main", "3", "main", "static"),
    "center": ("main", "3", "main", "center"),
    "local": ("main", "3", "main", None),
}
BASE = prev.HERE / "la.json"


def inputs():
    extra = (Path(bath.__file__).resolve(), HERE / "la.py", BASE)
    return prev.sources() | {
        str(p.relative_to(HERE.parents[1])): prev.digest(p.read_bytes()) for p in extra
    }


def electronic_report(directory, tag, mode):
    with np.load(directory / f"{tag}_{mode}.npz") as r:
        y = json.loads(str(r["info"]))
        if y["tag"] != tag or y["mode"] != mode:
            raise ValueError("periodic identity")
        h, details = remove(
            tag, mode, np.array(y["bands"]), np.array(y["occupations"]), r["C"], r["S"]
        )
        y.update(details)
        y["electronic_frame_sha256"] = prev.digest(r["S"].tobytes() + r["C"].tobytes())
        if h is not None:
            y["bath_eV"] = h.tolist()
        return y


def spectral(job):
    tag, name, directory, raw, rot, levels, source, bloch = job
    variant, count, grid, mode = VARIANTS[name]
    start = time.monotonic()
    with np.load(directory / f"{tag}_{variant}_cluster.npz") as z:
        field = json.loads(str(z["info"]))["fields"][count]
        values = {}
        for k, v in field["matrix_sha256"].items():
            a = z[k + count]
            if prev.digest(a.tobytes()) != v:
                raise ValueError("fragment matrix mismatch")
            values[k] = a
    mat = values["mat"]
    if mode is not None:
        mat = bath.replace_holes(
            mat,
            values["fo"],
            values["fv"],
            values["basis"],
            np.asarray(bloch[grid]["bath_eV"]),
            mode,
        )
    result = prev.evaluate(
        tag,
        raw,
        rot,
        levels,
        source,
        mat,
        values["gas"],
        values["resp"],
        values["metric"],
        active=True,
        fine=name == "bath",
    )
    result.update(
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(
        tag,
        name,
        result["wall_s"],
        result["peak_KiB"],
        result["d1_eV"],
        result["window_fraction"],
        result["absolute"],
        flush=True,
    )
    return tag, name, result


def summary(scans):
    if list(scans) != list(old.LATTICE):
        raise ValueError("all four films in experiment order required")
    models = [row["models"] for row in scans.values()]
    labels = (*VARIANTS, "periodic3_active", "TDA")
    average = {}
    for label in labels:
        rows = [d[label] for d in models]
        average[label] = dict(
            mae_eV=np.mean([abs(r["d1_error_eV"]) for r in rows]),
            mean_r=np.mean([r["absolute"]["r"] for r in rows]),
            mean_R=np.mean([r["absolute"]["R"] for r in rows]),
            mean_window=np.mean([r["window_fraction"] for r in rows]),
            within=all(r["within"] for r in rows),
        )
    against = {}
    for label in ("local", "periodic3_active", "TDA", "static"):
        pairs = [(m["bath"], m[label]) for m in models]
        against[label] = dict(
            lower_mae=bool(average[label]["mae_eV"] - average["bath"]["mae_eV"] > 1e-8),
            higher_r=all(a["absolute"]["r"] > b["absolute"]["r"] for a, b in pairs),
            lower_R=all(a["absolute"]["R"] < b["absolute"]["R"] for a, b in pairs),
            higher_window=all(
                a["window_fraction"] > b["window_fraction"] for a, b in pairs
            ),
        )
    diff = {
        x: {
            m: max(abs(v["bath"][m] - v[x][m]) for v in models)
            for m in ("d1_eV", "maximum_eV", "window_fraction")
        }
        for x in ("double", "small", "fine")
    }
    grid = {}
    for test, quantity in (("gamma", "cell_O2p_minus_La5p_eV"), ("fine", "cage_eV")):
        grid[test] = max(
            abs(row["bloch"]["main"][quantity] - row["bloch"][test][quantity])
            for row in scans.values()
        )
    moment = max(
        abs(row[x]["d1_eV"] - row["local"]["d1_eV"])
        for row in models
        for x in ("center", "static", "bath", "fine")
    )
    if not moment < 1e-8:
        raise ValueError("the local first moment changed")
    return dict(
        means=average,
        against=against,
        changes=diff,
        transfer_difference_eV=grid,
        moment_max_eV=moment,
    )


def report(directory, asd, workers):
    begin = time.monotonic()
    raw = old.rixs.films(old.rixs.records())
    saved = json.loads(BASE.read_bytes())
    if saved["source_sha256"] != prev.sources():
        raise ValueError("previous source identity")
    sources = inputs()
    table = old.base.read_asd(asd)
    record, w, source, basis = old.atomic(
        100, json.loads(old.HISTORY.read_bytes()), "davidson"
    )
    record["score"] = old.base.score(
        {k: record["levels"][old.base.label(k)] for k in old.KEYS}, table
    )
    rot, _ = prev.prior.recouple(basis)
    films = {}
    for tag in old.LATTICE:
        ref = saved["films"][tag]
        identity = {k: ref[k] for k in ("id", "data_sha256", "sha256")}
        if any(raw[tag][0][k] != v for k, v in identity.items()):
            raise ValueError("changed experiment")
        bloch = {mode: electronic_report(directory, tag, mode) for mode in MODES}
        fragments = {}
        for variant in ("main", "small_O"):
            with np.load(directory / f"{tag}_{variant}_cluster.npz") as r:
                fragments[variant] = json.loads(str(r["info"]))
        films[tag] = dict(
            **identity,
            bloch=bloch,
            fragments=fragments,
            models={k: ref["models"][k] for k in ("periodic3_active", "TDA")},
        )
    jobs = [
        (tag, name, directory, raw[tag], rot, w, source, films[tag]["bloch"])
        for name in VARIANTS
        for tag in old.LATTICE
    ]
    print("Atomic and input preparation", time.monotonic() - begin, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tag, name, result in pool.map(spectral, jobs):
            films[tag]["models"][name] = result
    if sources != inputs():
        raise ValueError("response sources changed")
    return dict(
        baseline="43571bc0",
        source_sha256=sources,
        pySCF=pyscf.__version__,
        NIST_sha256=old.base.TSV_SHA,
        NIST_url=old.base.SOURCE,
        structure=saved["structure"],
        gas=record,
        films=films,
        summary=summary(films),
        response_wall_s=time.monotonic() - begin,
    )


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("asd", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= 3 or lib.num_threads() != 1:
        raise ValueError("single-threaded libraries and one to three workers")
    with TemporaryDirectory() as location:
        directory = Path(location)
        electronic(directory, args.workers)
        jobs = [
            (tag, var, directory) for var in ("main", "small_O") for tag in old.LATTICE
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fragment, jobs))
        result = report(directory, args.asd, args.workers)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
