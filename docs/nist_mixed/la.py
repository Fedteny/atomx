"""Differential La 5p -> 4f response in a neutralized local oxygen cage."""

import argparse
import hashlib
import inspect
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, qmmm, scf

from atomx.constants import BOHR_RADIUS_M, HARTREE_EV
from atomx.properties.transitions import la_ligands as lig
from docs.nist_response import la as old

AO = BOHR_RADIUS_M * 1e10
AUX = "def2-universal-jkfit"
BASIS = {
    "main": ("def2-qzvp", "def2-tzvp"),
    "small_O": ("def2-qzvp", "def2-svp"),
    "small_La": ("def2-tzvp", "def2-svp"),
}
HERE = Path(__file__).resolve().parent


def geometry(tag):
    a, c = old.LATTICE[tag]
    oxygen = old.cage(a, c)
    sites = {}
    for shift, offset in product(product(range(-2, 3), repeat=3), [0, 0.5]):
        for z in (0, old.Z_LA, -old.Z_LA):
            v = (np.array(shift) + offset + [0, 0, z - old.Z_LA]) * [a, a, c] / AO
            sites[z != 0, tuple(v)] = 0
    for index, o in enumerate(oxygen):
        planar = 1 <= index <= 4
        for is_la, count in ((False, 2 if planar else 1), (True, 4 if planar else 5)):
            group = sorted(
                (s for s in sites if s[0] == is_la),
                key=lambda s: np.linalg.norm(o - s[1]),
            )
            if (
                np.linalg.norm(o - group[count][1])
                - np.linalg.norm(o - group[count - 1][1])
                < 1e-5
            ):
                raise ValueError("partial coordination shell")
            for site in group[:count]:
                sites[site] += 1
    charges = {v: n / 3 for (_, v), n in sites.items() if n > 0}
    if not np.isclose(charges.pop((0.0, 0.0, 0.0)), 3) or not np.isclose(
        sum(charges.values()), 15
    ):
        raise ValueError("non-neutral boundary")
    return oxygen, np.array(list(charges)), np.array(list(charges.values()))


def solve(tag, variant):
    la, o = BASIS[variant]
    coords = [("La", (0, 0, 0))]
    if tag:
        oxygen, border, charges = geometry(tag)
        coords.extend(("O", v) for v in oxygen)
    molecule = gto.M(
        atom=coords,
        basis={"La": la, "O": o} if tag else {"La": la},
        ecp={"La": la},
        unit="Bohr",
        charge=-15 if tag else 3,
        verbose=0,
        max_memory=2300,
    )
    if molecule.nelectron != (98 if tag else 8) or molecule.atom_nelec_core(0) != 46:
        raise ValueError("electron count/ECP")
    mf = scf.RHF(molecule).density_fit(auxbasis=AUX)
    if tag:
        mf = qmmm.mm_charge(mf, border, charges, unit="Bohr")
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 2e-6
    mf.max_cycle = 220
    mf.chkfile = None
    mf.kernel()
    restarts = 0
    if not mf.converged:
        restarts = 1
        mf.diis_space = 16
        mf.kernel(dm0=mf.make_rdm1())
    s = mf.get_ovlp()
    f = mf.get_fock()
    n = molecule.nelectron // 2
    c = mf.mo_coeff
    gap = mf.mo_energy[n] - mf.mo_energy[n - 1]
    residual = np.linalg.norm(2 * c[:, n:].T @ f @ c[:, :n])
    if (
        not mf.converged
        or not gap > 0
        or not residual < 1e-5
        or not np.all(mf.mo_occ[:n] == 2)
    ):
        raise ValueError(f"nonstationary RHF {tag} {variant}: {gap} {residual}")
    np.testing.assert_allclose(c.T @ s @ c, np.eye(len(s)), atol=1e-8, rtol=0)
    identity = hashlib.sha256(
        repr(
            (
                molecule._basis,
                molecule._ecp,
                mf.with_df.auxmol._basis,
                molecule.atom_coords().tolist(),
            )
        ).encode()
    ).hexdigest()
    return mf, dict(
        atomic_input_sha256=identity,
        energy_Ha=mf.e_tot,
        occupied=n,
        gap_Ha=gap,
        gradient_Ha=residual,
        cycles=mf.cycles,
        restarts=restarts,
        ao=molecule.nao,
        aux=mf.with_df.get_naoaux(),
    )


def angular_ids(mol, l, atom=0):
    loc = mol.ao_loc_nr()
    return np.array(
        [
            i
            for b in range(mol.nbas)
            if mol.bas_angular(b) == l and mol.bas_atom(b) == atom
            for i in range(loc[b], loc[b + 1])
        ]
    )


def atomic_frame(mf, hole=False):
    """Use the lowest radial eigenvector at each l, preserving real harmonic axes."""
    from scipy.linalg import eigh

    f, s = mf.get_fock(), mf.get_ovlp()
    frame = []
    for l in (0, 1, 3):
        if l == 3 and hole:
            f = f - mf.get_veff(dm=frame[1] @ frame[1].T / 3)
        indices = angular_ids(mf.mol, l).reshape(-1, 2 * l + 1)
        ix = np.ix_(indices[:, 0], indices[:, 0])
        eig, vec = eigh(f[ix], s[ix])
        basis = np.zeros((len(s), 2 * l + 1))
        for k, rows in enumerate(indices):
            basis[rows] = np.eye(2 * l + 1) * vec[k, 0]
        np.testing.assert_allclose(f @ basis, eig[0] * (s @ basis), rtol=0, atol=1e-7)
        frame.append(basis)
    return np.hstack(frame)


def fragment(mf, frame):
    from scipy.linalg import null_space

    f, s = mf.get_fock(), mf.get_ovlp()
    n = mf.mol.nelectron // 2
    c = mf.mo_coeff
    target = np.pad(frame, ((0, len(s) - len(frame)), (0, 0)))

    def split(mos, local):
        selected, weights = lig.isometry(mos.T @ s @ local)
        rest = mos @ null_space(selected.T)
        ev, rot = np.linalg.eigh(rest.T @ f @ rest)
        return mos @ selected, weights, rest @ rot, ev

    core, po, donor, do = split(c[:, :n], target[:, :4])
    acceptor, pv, other, dv = split(c[:, n:], target[:, 4:])
    holes = np.hstack([core[:, 1:], donor])
    orbitals = np.hstack([holes, acceptor, other])
    np.testing.assert_allclose(
        orbitals.T @ s @ orbitals, np.eye(len(s) - 1), atol=1e-8, rtol=0
    )
    nh = len(holes.T)
    top = nh + 7
    # Reuse the same Coulomb fitting metric as the ground-state exchange.
    b = np.empty((mf.with_df.get_naoaux(), top, len(s) - 1))
    index = 0
    for packed in mf.with_df.loop(blksize=28):
        b[index : index + len(packed)] = (
            orbitals[:, :top].T @ lib.unpack_tril(packed) @ orbitals
        )
        index += len(packed)
    if index != len(b):
        raise ValueError("missing auxiliary integrals")
    boo = b[:, :nh, :nh]
    bvv = b[:, nh:top, nh:top]
    bov = b[:, :nh, nh:top]
    fo, fv = holes.T @ f @ holes, acceptor.T @ f @ acceptor
    h = lig.tda_blocks(fo, fv, boo, bvv, bov)
    info = dict(
        occupied_projection=po.tolist(),
        virtual_projection=pv.tolist(),
        local_orbital_gap_eV=HARTREE_EV * (np.trace(fv) / 7 - np.trace(fo[:3, :3]) / 3),
    )
    if n == 4:
        return h, info, None
    idx = np.concatenate([angular_ids(mf.mol, 1, i) for i in range(1, 10)])
    overlap = (s @ donor)[idx]
    op = overlap.T @ np.linalg.solve(s[np.ix_(idx, idx)], overlap)
    hop = fo[:3, 3:]
    weights, transform = np.linalg.eigh(op)
    info["oxygen_p_edges"] = weights[[17, 18]].tolist()
    if weights[17] < 0.5 < weights[18]:
        valence = hop @ transform[:, 18:]
        info["oxygen_2p_hopping_eV"] = (
            HARTREE_EV * np.linalg.svd(valence, compute_uv=False)
        ).tolist()
    gap = dv[None, :] - do[:, None]
    ip, rpa, residual = lig.reaction(boo[:, :3, :3], bvv, b[:, 3:nh, top:], gap)
    info.update(
        ligand_gap_eV=gap.min() * HARTREE_EV,
        screening_residual=residual,
        oxygen_p_projector_trace=np.trace(op),
        p_hopping_norm_eV=np.linalg.norm(hop) * HARTREE_EV,
        oxygen_p_hopping_fraction=np.trace(hop @ op @ hop.T) / np.sum(hop**2),
        screening_range_eV=(np.linalg.eigvalsh(rpa)[[0, -1]] * HARTREE_EV).tolist(),
    )
    return h, info, (ip, rpa)


def digest(a):
    return hashlib.sha256(a).hexdigest()


def stage_identity():
    functions = (
        geometry,
        solve,
        angular_ids,
        atomic_frame,
        fragment,
        build,
        lig.isometry,
        lig.tda_blocks,
        lig.reaction,
    )
    return digest(
        repr(
            (
                pyscf.__version__,
                BASIS,
                AUX,
                AO,
                HARTREE_EV,
                old.LATTICE,
                old.Z_LA,
                old.Z_O,
                digest(Path(old.__file__).read_bytes()),
                *[inspect.getsource(f) for f in functions],
            )
        ).encode()
    )


def build(job):
    tag, variant, workdir = job
    start = time.perf_counter()
    atom, free_report = solve("", variant)
    mf, report = solve(tag, variant)
    matrices = {}
    details = {}
    for locator in ("ground",) if variant == "small_La" else ("ground", "hole"):
        frame = atomic_frame(atom, locator == "hole")
        free, ref, _ = fragment(atom, frame)
        h, info, react = fragment(mf, frame)
        details[locator] = dict(fragment=info, gas=ref)
        for key, value in (("molecule", h), ("gas", free), ("response", react)):
            matrices[locator + "_" + key] = np.asarray(value)
    metadata = dict(
        variant=variant,
        tag=tag,
        pyscf=pyscf.__version__,
        method=stage_identity(),
        ground=report,
        gas_ground=free_report,
        projections=details,
        matrix_sha256={k: digest(a.tobytes()) for k, a in matrices.items()},
    )
    path = workdir / f"{tag}_{variant}.npz"
    np.savez(path, metadata=json.dumps(metadata), **matrices)
    return dict(
        task=path.stem,
        elapsed_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def prepare(workdir, workers):
    start = time.perf_counter()
    if lib.num_threads() != 1 or not 1 <= workers <= 4:
        raise ValueError("use single-threaded libraries and up to four workers")
    workdir.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(tag, variant, workdir) for variant in BASIS for tag in old.LATTICE]
        for timing in pool.map(build, jobs):
            print(timing, flush=True)
    print("Stage wall (s)", time.perf_counter() - start)


def recouple(basis):
    from pyscf.symm.sph import sph_real2pure

    _, w, u, particle, hole = basis

    def transform(pair, l):
        spins, radial = pair
        large = radial[:, 0]
        norm = np.sqrt((large**2) @ w)
        i = norm.argmax()
        overlaps = large @ (w * large[i]) / norm[i]
        angular = sph_real2pure(l)
        result = np.zeros((2, 2 * l + 1, len(spins)), dtype=complex)
        for j, (r, k, m) in enumerate(spins):
            for t, ms in enumerate((-1, 1)):
                if abs(m - ms) > 2 * l:
                    continue
                cg = old.rixs.clebsch_gordan(2 * l, m - ms, 1, ms, 2 * abs(k) - 1, m)
                result[t, :, j] = (
                    (-1) ** abs(k) * overlaps[r] * cg * angular[:, l + (m - ms) // 2]
                )
        return result

    p, h = transform(particle, 3), transform(hole, 1)
    coefficients = np.einsum("afp,bih,phk->abifk", p, h.conj(), u, optimize=True)
    dd, du = coefficients[0]
    ud, uu = coefficients[1]
    channel = np.stack([(dd + uu) / np.sqrt(2), (dd - uu) / np.sqrt(2), du, ud])
    return lig.isometry(channel.reshape(84, 84))


def observe(tag, raw, h, source, extended=False):
    """Solve all multiplets. Propagate unequal lifetimes as a rank-three update."""
    meta, x, y = raw
    if meta["id"] != old.rixs.PREFIX + tag:
        raise ValueError("film identity")
    np.testing.assert_allclose(h, h.T.conj(), rtol=0, atol=1e-9)
    magnetic = np.array([m for _, m in old.BASIS])
    forbidden = np.subtract.outer(magnetic, magnetic) % 4 != 0
    c4_leak = np.max(np.abs(h[:84, :84][forbidden]))
    e, v = np.linalg.eigh(h)
    residual = np.max(np.abs(h @ v - v * e))
    if not e[0] > 0 or not residual < 1e-8:
        raise ValueError(f"excitation failed {e[0]} {residual}")
    basis = [k for k, _ in old.BASIS]
    vproj = v[: len(basis)].conj().T
    narrow = vproj[:, [k == old.D1 for k in basis]]
    d2 = vproj[:, [k == old.D2 for k in basis]]
    weights = np.mean(abs(narrow) ** 2, axis=1)
    peak = e @ weights
    mean2 = e @ np.mean(abs(d2) ** 2, axis=1)
    sd = np.sqrt((e - peak) ** 2 @ weights)
    head = [i for i, k in enumerate(basis) if k == old.D1]
    np.testing.assert_allclose(peak, h.diagonal()[head].mean(), rtol=0, atol=1e-8)
    src = source.copy()
    src[[k not in (old.D1, old.D2) for k in basis]] = 0
    b = (vproj @ src.reshape(len(basis), -1)) * np.maximum(old.rixs.INCIDENT - e, 0)[
        :, None
    ] ** 1.5
    b /= np.linalg.norm(b)

    def profile(n):
        points, gw = np.polynomial.hermite.hermgauss(n)
        grid = x[:, None] + points * old.rixs.FWHM / np.sqrt(4 * np.log(2))
        values = lig.response(grid.ravel(), e, narrow, b, old.rixs.GAMMA)
        return (values.reshape(grid.shape) @ gw) / np.sqrt(np.pi)

    main = profile(16)
    _, obs, uncertainty = old.rixs.FILMS[tag]
    item = dict(
        n=len(e),
        residual_eV=residual,
        local_c4_leak_eV=c4_leak,
        d1_eV=peak,
        d1_sigma_eV=sd,
        d1_error_eV=peak - obs,
        within=bool(abs(peak - obs) <= uncertainty),
        d2_minus_d1_eV=mean2 - peak,
        min_eV=e.min(),
        max_eV=e.max(),
        in_window_d1_weight=weights[(x.min() <= e) & (e <= x.max())].sum(),
        absolute=old.compare(x, y, main),
        window_fraction=old.rixs.trapezoid(main, x),
        maximum_eV=x[main.argmax()],
    )
    if extended:
        diff = np.max(abs(profile(32) - main)) / main.max()
        if not diff < 1e-7:
            raise ArithmeticError("Gaussian quadrature")
        # Check the contracted result by an unrelated inversion on the full
        # matrix in the original basis at a fixed point in the window.
        direct = v @ b
        widths = np.full(len(e), old.rixs.GAMMA[1])
        widths[head] = old.rixs.GAMMA[0]
        omega = x[len(x) // 2]
        z = np.linalg.solve(np.diag(omega + 1j * widths) - h, direct)
        delta = abs(
            lig.response(np.array([omega]), e, narrow, b, old.rixs.GAMMA)[0]
            + np.vdot(direct, z).imag / np.pi
        )
        if not delta < 1e-8:
            raise ArithmeticError("direct inversion mismatch")
        # At equal incident m weights, CG orthogonality cancels D1/D2
        # cross terms. In the m=0 source the individual signs still matter.
        flip = src.copy()
        flip[[k == old.D2 for k in basis]] *= -1
        alternate = (vproj @ flip.reshape(len(basis), -1)) * np.maximum(
            old.rixs.INCIDENT - e, 0
        )[:, None] ** 1.5
        alternate /= np.linalg.norm(alternate)
        interference = {}
        for label, cols in [("unpolarized", slice(None)), ("axial", slice(3, 6))]:
            plus, minus = (
                lig.response(x, e, narrow, amp[:, cols], old.rixs.GAMMA)
                for amp in (b, alternate)
            )
            interference[label] = np.max(np.abs(plus - minus)) / plus.max()
        if not interference["unpolarized"] < 1e-9:
            raise ArithmeticError("angular average did not cancel the cross term")
        item.update(
            d2_phase_flip_before_gaussian=interference,
            quad_max_relative=diff,
            direct_error=delta,
            normalized_profile=(main / item["window_fraction"]).tolist(),
        )
    return item


def load_fragment(workdir, tag, variant):
    with np.load(workdir / f"{tag}_{variant}.npz") as data:
        m = json.loads(str(data["metadata"]))
        if (m["tag"], m["variant"], m["method"]) != (tag, variant, stage_identity()):
            raise ValueError("different calculation")
        matrices = {}
        for key, sha in m["matrix_sha256"].items():
            matrix = data[key]
            if digest(matrix.tobytes()) != sha:
                raise ValueError("different matrix")
            matrices[key] = matrix
        return m, matrices


def film(job):
    workdir, tag, raw, gas_energies, source, rotation, history, prior = job
    meta = raw[0]
    identity = {k: meta[k] for k in ("id", "sha256", "data_sha256")}
    if any(v != prior[k] or v != history[k] for k, v in identity.items()):
        raise ValueError("experimental data drift")
    atom = observe(tag, raw, np.diag(gas_energies), source)
    for key in ("r", "R"):
        if abs(atom["absolute"][key] - prior["atom"]["absolute"][key]) > 1e-8:
            raise ArithmeticError("zero-field response")
    identity.update(a_A=old.LATTICE[tag][0], c_A=old.LATTICE[tag][1])
    data = dict(atom=atom)
    fragments = {}
    for variant in BASIS:
        fragments[variant], mat = load_fragment(workdir, tag, variant)
        for locator in fragments[variant]["projections"]:
            molecule, free, response = [
                mat[f"{locator}_{key}"] for key in ("molecule", "gas", "response")
            ]
            if (
                molecule.shape != (2, 336, 336)
                or free.shape != (2, 21, 21)
                or response.shape != (2, 21, 21)
            ):
                raise ValueError("incomplete transfer space")
            controls = (
                {}
                if locator == "hole" or variant != "main"
                else dict(
                    local=np.zeros((21, 21)),
                    transfer=np.zeros((21, 21)),
                    uncoupled=response[0],
                )
            )
            for mechanism, term in {**controls, "screened": response[1]}.items():
                key = mechanism if locator == "ground" else "hole"
                if variant != "main":
                    key = variant + "_" + key
                h = (
                    lig.transfer_blocks(
                        molecule, free, rotation, term, transfer=mechanism != "local"
                    )
                    * HARTREE_EV
                )
                h[:84, :84] += np.diag(gas_energies)
                data[key] = observe(tag, raw, h, source, extended=variant == "main")
                if mechanism == "screened":
                    data[key]["transfer_norm_eV"] = np.linalg.norm(h[:84, 84:])
                    data[key]["transfer_min_eV"] = (
                        min(
                            np.linalg.eigvalsh(block[21:, 21:])[0] for block in molecule
                        )
                        * HARTREE_EV
                    )
    for key, orig in [("finite", prior["finite"]), ("TDA", history["scores"]["TDA"])]:
        err = orig["d1_error_eV"]
        _, energy, sigma = old.rixs.FILMS[tag]
        data[key] = dict(
            d1_error_eV=err,
            d1_eV=err + energy,
            absolute=orig["absolute"],
            within=bool(abs(err) <= sigma),
        )
    return dict(**identity, fragments=fragments, models=data)


def summary(scans):
    if scans.keys() != old.LATTICE.keys():
        raise ValueError("missing film")
    by_tag = {tag: value["models"] for tag, value in scans.items()}
    result = {}
    for name in by_tag["lco"]:
        items = [data[name] for data in by_tag.values()]
        mae = np.mean([abs(v["d1_error_eV"]) for v in items])
        steps = np.diff(
            [by_tag[tag][name]["d1_eV"] for tag in ("lcco", "lsco", "lbco")]
        )
        against = {}
        for case in ("atom", "finite", "TDA"):
            ref = [data[case] for data in by_tag.values()]
            against[case] = dict(
                smaller_mae=bool(mae < np.mean([abs(v["d1_error_eV"]) for v in ref])),
                higher_r=all(
                    a["absolute"]["r"] > b["absolute"]["r"]
                    for a, b in zip(items, ref, strict=True)
                ),
                lower_R=all(
                    a["absolute"]["R"] < b["absolute"]["R"]
                    for a, b in zip(items, ref, strict=True)
                ),
            )
        result[name] = dict(
            mae_d1_eV=mae,
            mean_r=np.mean([v["absolute"]["r"] for v in items]),
            mean_R=np.mean([v["absolute"]["R"] for v in items]),
            all_within=all(v["within"] for v in items),
            doped_steps_eV=steps.tolist(),
            doped_order=bool(np.all(steps < 0)),
            against=against,
        )
    for name in ("screened", "hole"):
        changes = {}
        for k, test in [
            ("oxygen", "small_O_" + name),
            ("lanthanum", "small_La_screened"),
        ]:
            ref = name if k == "oxygen" else "small_O_" + name
            changes[k] = max(
                abs(d[ref]["d1_eV"] - d[test]["d1_eV"]) for d in by_tag.values()
            )
        changes["overall"] = max(
            abs(d[name]["d1_eV"] - d["small_La_screened"]["d1_eV"])
            for d in by_tag.values()
        )
        result[name]["basis_change_eV"] = changes
        result[name]["basis_ok"] = bool(max(changes.values()) < 0.01)
    return result


PRIOR = Path(old.__file__).resolve().with_suffix(".json")


def sources():
    root = HERE.parents[1]
    return old.sources() | {
        str(p.relative_to(root)): digest(p.read_bytes())
        for p in (HERE / "la.py", Path(lig.__file__).resolve(), PRIOR)
    }


def report(asd, workdir, workers):
    start = time.perf_counter()
    if lib.num_threads() != 1 or not 1 <= workers <= 4:
        raise ValueError("use single-threaded libraries and up to four workers")
    initial = sources()
    prior = json.loads(PRIOR.read_bytes())
    if old.sources() != prior["source_sha256"]:
        raise ValueError("prior sources changed")
    history = json.loads(old.HISTORY.read_bytes())
    table = old.base.read_asd(asd)
    gas, w, source, basis = old.atomic(100, history, "davidson")
    gas["score"] = old.base.score(
        {k: gas["levels"][old.base.label(k)] for k in old.KEYS}, table
    )
    rot, s = recouple(basis)
    gas["projection_range"] = [s.min(), s.max()]
    if np.linalg.norm(rot[:21, :3]) > 1e-10:
        raise ArithmeticError("singlet admixture in J=1")
    raw = old.rixs.films(old.rixs.records())
    jobs = [
        (
            workdir,
            tag,
            raw[tag],
            w,
            source,
            rot,
            history["films"]["scans"][tag],
            prior["results"]["100"]["films"][tag],
        )
        for tag in old.LATTICE
    ]
    print("Gas phase (s)", time.perf_counter() - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scans = dict(zip(old.LATTICE, pool.map(film, jobs), strict=True))
    if sources() != initial:
        raise ValueError("changed sources during solve")
    return dict(
        baseline="419f8f19",
        source_sha256=initial,
        NIST_url=old.base.SOURCE,
        NIST_sha256=old.base.TSV_SHA,
        basis=BASIS,
        aux=AUX,
        lattice_doi=prior["lattice_doi"],
        prototype=prior["prototype"],
        fractional_z=prior["fractional_z"],
        atom=gas,
        summary=summary(scans),
        films=scans,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asd", type=Path)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--reuse", action="store_true", help="read a complete run by prepare"
    )
    args = parser.parse_args()
    if not args.reuse:
        prepare(args.workdir, args.workers)
    out = report(args.asd, args.workdir, args.workers)
    args.output.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(out["summary"])
