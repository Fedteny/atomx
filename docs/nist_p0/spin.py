"""Restricted active-space ionization with exactly one electron in a chosen 1s.

All Hamiltonian contractions use spatial Coulomb integrals. The 1s valence
exchange is retained by enforcing only the *sum* of the two spin occupations.
"""

import argparse
import json
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from docs.non_xas import xps

EV = xps.core.constants.HARTREE_EV
SUBSETS = ("2p", "2s2p")
METHODS = ("frozen", "relaxed")
NAMES = ("ozone", "nitrogen")
BASES = ("heavy_s", "uncontracted")
CONTROL = Path(__file__).resolve().parents[1] / "nist_spin" / "spin.json"


def provenance():
    return xps.sources() | {
        "p0_spin.py": xps.core.sha(__file__),
        "previous_spin.json": xps.core.sha(CONTROL),
    }


def make_hf(item, charge, basis, eri=None):
    from pyscf import gto, lib, scf

    lib.num_threads(1)
    xyz = item[2]
    # Use only the molecular coordinates, nuclear model and AO basis.
    if basis not in BASES:
        raise ValueError("unknown orbital basis")
    shells = (
        xps.basis.uncontract_heavy_s(xyz) if basis == "heavy_s" else "unc-def2-tzvp"
    )
    mol = gto.M(
        atom=xyz,
        unit="Angstrom",
        basis=shells,
        nucmod="gauss",
        charge=charge,
        spin=charge,
        verbose=0,
    )
    if (
        mol.nao > 138
        or mol.has_ecp()
        or not np.all(mol._atm[:, gto.NUC_MOD_OF] == gto.NUC_GAUSS)
    ):
        raise ValueError("unexpected AO model")
    mf = (scf.ROHF if charge else scf.RHF)(mol).sfx2c1e()
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 120
    mf.max_memory = mol.max_memory = 1400
    mf.chkfile = None
    mf._eri = mol.intor("int2e", aosym="s8") if eri is None else eri
    return mf


@dataclass
class Space:
    closed: np.ndarray
    active: np.ndarray
    count: int  # occupied valence orbitals, exclusive of the singly occupied core
    hole: bool

    def target(self, s, ref):
        """Replace the doubly occupied target by an active singly occupied orbital."""
        if self.hole or abs(ref @ s @ ref - 1) > 1e-8:
            raise ValueError("expected a normalized 1s reference")
        vector = self.closed.T @ s @ ref
        if abs(vector @ vector - 1) > 1e-8:
            raise ValueError("target is outside the frozen occupied space")
        complement = self.closed @ null_space(vector[None, :])
        return Space(complement, np.column_stack((self.active, ref)), self.count, True)


def projected_orbitals(mol, orbitals, minao, indices, n):
    """Leading principal subspace of a specified atomic reference, in the AO metric."""
    from pyscf import gto

    cross = gto.intor_cross("int1e_ovlp", mol, minao)[:, indices]
    metric = minao.intor_symmetric("int1e_ovlp")[np.ix_(indices, indices)]
    x = orbitals.T @ cross
    eig, u = np.linalg.eigh(x @ np.linalg.solve(metric, x.T))
    gap = eig[-n] - eig[-n - 1]
    if not (eig[-n] > 0.0 and gap > 1e-4 and eig[-1] <= 1 + 1e-8):
        raise ValueError(f"ambiguous atomic projection {eig[-n]}, gap {gap}")
    return orbitals @ u[:, -n:], orbitals @ u[:, :-n], dict(minimum=eig[-n], gap=gap)


def spaces(mf):
    from pyscf import gto

    mol = mf.mol
    minao = gto.M(atom=mol.atom, basis="minao", unit=mol.unit, verbose=0)
    labels = minao.ao_labels(fmt=False)
    twos = [i for i, row in enumerate(labels) if row[2] == "2s"]
    if len(twos) != mol.natm or minao.nao != 5 * mol.natm:
        raise ValueError("unexpected minimal shell ordering")
    occ, c, e = mf.mo_occ, mf.mo_coeff, mf.mo_energy
    spectator = c[:, (occ == 2) & (e < -5)]
    val = c[:, (occ == 2) & (e >= -5)]
    hole = c[:, occ == 1]
    if spectator.shape[1] + hole.shape[1] != mol.natm or hole.shape[1] != mol.charge:
        raise ValueError("invalid 1s occupation")
    extra, _, vv = projected_orbitals(
        mol, c[:, occ == 0], minao, list(range(minao.nao)), 3
    )
    lower, outer, ss = projected_orbitals(mol, val, minao, twos, mol.natm)
    active = {}
    for name, closed, occupied in (
        ("2p", np.column_stack((spectator, lower)), outer),
        ("2s2p", spectator, val),
    ):
        active[name] = Space(
            closed,
            np.column_stack((occupied, extra, hole)),
            occupied.shape[1],
            bool(mol.charge),
        )
    return active, dict(virtual=vv, two_s=ss)


def integrals(g, space):
    from pyscf import ao2mo, mcscf

    a = space.active
    c = np.column_stack((space.closed, a))
    np.testing.assert_allclose(
        c.T @ g.get_ovlp() @ c, np.eye(c.shape[1]), rtol=0, atol=1e-8
    )
    h, offset = mcscf.casci.h1e_for_cas(g, c, a.shape[1], space.closed.shape[1])
    eri = ao2mo.incore.full(g._eri, a, compact=True)
    return h, eri, float(offset)


class FixedCoreCI:
    """PHP action restricted to target occupation one, or all neutral valence strings."""

    def __init__(self, h, eri, count, hole):
        from pyscf.fci import cistring, direct_spin1

        self.n = n = len(h)
        self.ne = ne = (count + int(hole), count)
        self.spin2 = 0.75 if hole else 0.0
        self.h2 = direct_spin1.absorb_h1e(h, eri, n, ne, 0.5)
        self.links = tuple(cistring.gen_linkstr_index_trilidx(range(n), k) for k in ne)
        alpha, beta = (cistring.make_strings(range(n), k) for k in ne)
        self.shape = (len(alpha), len(beta))
        target = 1 << (n - 1)
        keep = (
            ((alpha[:, None] ^ beta[None, :]) & target) != 0
            if hole
            else np.ones(self.shape, dtype=bool)
        )
        self.index = np.flatnonzero(keep)
        self.diag = direct_spin1.make_hdiag(h, eri, n, ne)[self.index]
        # S² couples different spin assignments of the same spatial
        # configuration. Precondition all assignments identically, retaining
        # the exact individual diagonals in the Hamiltonian action.
        ia, ib = np.unravel_index(self.index, self.shape)
        singles = alpha[ia] ^ beta[ib]
        pairs = alpha[ia] & beta[ib]
        _, group = np.unique((pairs << n) | singles, return_inverse=True)
        self.preconditioner = (np.bincount(group, self.diag) / np.bincount(group))[
            group
        ]
        filled = (1 << count) - 1
        af = filled | target if hole else filled
        addr = cistring.str2addr(n, ne[0], af) * len(beta) + cistring.str2addr(
            n, ne[1], filled
        )
        self.reference = int(np.flatnonzero(self.index == addr).item())

    def embed(self, x):
        c = np.zeros(self.shape)
        c.ravel()[self.index] = x
        return c

    def action(self, x):
        from pyscf.fci import direct_spin1, spin_op

        full = self.embed(x)
        h = direct_spin1.contract_2e(self.h2, full, self.n, self.ne, self.links)
        s = spin_op.contract_ss(full, self.n, self.ne) - self.spin2 * full
        return np.asarray(h).ravel()[self.index], np.asarray(s).ravel()[self.index]

    def solve(self, offset, hf_total):
        from pyscf import lib

        start = time.monotonic()
        np.testing.assert_allclose(
            self.diag[self.reference] + offset, hf_total, rtol=0, atol=1e-8
        )
        guess = np.zeros_like(self.diag)
        guess[self.reference] = 1
        calls = 0

        def apply(vectors):
            nonlocal calls
            calls += len(vectors)
            return [sum(self.action(x)) for x in vectors]

        converged, e, roots = lib.davidson1(
            apply,
            [guess],
            self.preconditioner,
            tol=1e-12,
            tol_residual=1e-9,
            max_cycle=400,
            max_space=60,
            max_memory=800,
            lindep=1e-22,
            verbose=0,
        )
        v = roots[0]
        hv, sv = self.action(v)
        eps = float(v @ hv)
        norm_error = abs(v @ v - 1)
        residual = np.linalg.norm(hv - eps * v)
        spin_residual = np.linalg.norm(sv)
        if not (
            converged[0]
            and norm_error < 1e-9
            and residual <= 1e-7
            and spin_residual <= 1e-7
            and abs(e[0] - eps) <= 1e-8
            and eps <= self.diag[self.reference] + 1e-9
        ):
            raise ArithmeticError(
                f"root failure {converged} {norm_error} {residual} {spin_residual}"
            )
        full = self.embed(v)
        hole = self.ne[0] != self.ne[1]
        if hole:
            from pyscf.fci import direct_spin1

            ra, rb = direct_spin1.make_rdm1s(full, self.n, self.ne)
            target = float(ra[-1, -1] + rb[-1, -1])
            if abs(target - 1) > 1e-9:
                raise ArithmeticError("core refilled")
        return full, dict(
            energy_Ha=eps + offset,
            reference_Ha=hf_total,
            correlation_eV=(eps + offset - hf_total) * EV,
            dimension=len(v),
            orbitals=self.n,
            electrons=list(self.ne),
            fixed_1s=target if hole else None,
            reference_weight=float(v[self.reference] ** 2),
            s2=float(v @ sv + self.spin2),
            spin_residual=spin_residual,
            residual_Ha=residual,
            norm_error=norm_error,
            calls=calls,
            solve_wall_s=time.monotonic() - start,
        )


def strings(space, alpha, initial):
    """Occupied columns with the doubly frozen spectators preceding the active ones."""
    from pyscf.fci import cistring

    n = space.active.shape[1]
    start = space.closed.shape[1]
    if initial:
        words = cistring.gen_occslst(range(n - 1), space.count)
        if alpha:
            words = np.column_stack((words, np.full(len(words), n - 1)))
    else:
        words = cistring.gen_occslst(range(n), space.count + int(alpha))
    fixed = np.broadcast_to(np.arange(start), (len(words), start))
    return np.column_stack((fixed, start + words))


def sudden(initial, final, s, neutral, ion):
    """Squared overlap of the ion and the neutral after target beta removal.

    The initial target is the last orbital. Removing its beta electron gives
    the same phase for all strings. The initial closed spectators have already
    been rotated within the frozen space to isolate the target.
    """
    if not (initial.hole and final.hole and initial.count == final.count):
        raise ValueError("incompatible valence spaces")
    cross = (
        np.column_stack((final.closed, final.active)).T
        @ s
        @ np.column_stack((initial.closed, initial.active))
    )

    def minors(alpha):
        left = strings(final, alpha, False)
        right = strings(initial, alpha, True)
        overlap = np.empty((len(left), len(right)))
        for i in range(0, len(left), 16):
            block = left[i : i + 16]
            overlap[i : i + 16] = np.linalg.det(
                cross[block[:, None, :, None], right[None, :, None, :]]
            )
        return overlap

    source = minors(True) @ neutral @ minors(False).T
    from pyscf.fci import cistring

    n = final.active.shape[1] - 1
    ra = cistring.num_strings(n, final.count + 1)
    rb = cistring.num_strings(n, final.count)
    source[:ra, :rb] = 0.0
    source[ra:, rb:] = 0.0
    norm = float(np.linalg.norm(source) ** 2)
    weight = float(abs(np.vdot(ion, source)) ** 2)
    if not (weight <= norm + 1e-8 and norm <= 1 + 1e-8):
        raise ArithmeticError("invalid determinant overlap")
    return weight, norm


def root(g, space, determinant):
    h, eri, offset = integrals(g, space)
    return FixedCoreCI(h, eri, space.count, space.hole).solve(offset, determinant)


def singlet_projection(h, eri, offset):
    """Exact P(S_val=0) sandwich of the singly occupied core Hamiltonian."""
    from pyscf import ao2mo

    v = ao2mo.restore(1, eri, len(h))
    hv = h[:-1, :-1] + v[:-1, :-1, -1, -1] - 0.5 * v[:-1, -1, -1, :-1]
    return hv, v[:-1, :-1, :-1, :-1].copy(), offset + h[-1, -1]


def spin_channels(vec, count, nval):
    """Independently measure valence spin by contraction and core beta population."""
    from pyscf.fci import cistring, spin_op

    split_a = cistring.num_strings(nval, count + 1)
    split_b = cistring.num_strings(nval, count)
    alpha = vec[split_a:, :split_b].copy()
    beta = vec[:split_a, split_b:].copy()
    s2 = sum(
        np.vdot(c, spin_op.contract_ss(c, nval, ne))
        for c, ne in ((alpha, (count, count)), (beta, (count + 1, count - 1)))
    )
    triplet = float(s2 / 2)
    beta_norm = float(np.vdot(beta, beta))
    if not (0 <= triplet <= 1 + 1e-9 and abs(triplet - 1.5 * beta_norm) <= 1e-7):
        raise ArithmeticError("valence spin coupling mismatch")
    return dict(valence_triplet=triplet, core_beta=beta_norm)


def neutral(item, basis):
    g = make_hf(item, 0, basis)
    g.kernel()
    result = xps.core.verify(g, item[-1])
    a, proj = spaces(g)
    vectors = {}
    result.update(projectors=proj, cas={})
    for key, v in a.items():
        vectors[key], result["cas"][key] = root(g, v, g.e_tot)
    return result, (
        a,
        vectors,
        g.mo_coeff[:, g.mo_energy < -5],
        np.asarray(g.make_rdm1()) / 2,
        g.get_hcore(),
    )


def site(item, prep, index, basis):
    states, vectors, cores, one, hcore = prep
    g = make_hf(item, 0, basis)
    s = g.get_ovlp()
    np.testing.assert_allclose(g.get_hcore(), hcore, atol=1e-10, rtol=0)
    lo, hi = g.mol.aoslice_by_atom()[index, 2:]
    ref, p, gap = xps.localize(cores, s, lo, hi)
    n = item[-1] - 1
    mf = make_hf(item, 1, basis, g._eri)
    np.testing.assert_allclose(mf.get_ovlp(), s, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mf.get_hcore(), hcore, rtol=0, atol=1e-10)

    def mom(e, c):
        return xps.core.adapter._mom_core_hole_occ(c, e, s, ref, n, 1)

    mf.get_occ = lambda mo_energy, mo_coeff: mom(mo_energy, mo_coeff)[0]
    frozen = np.stack((one, one - np.outer(ref, ref)))
    e0 = mf.energy_tot(dm=frozen)
    if basis == "uncontracted":
        mf.diis_space = 20
    mf.kernel(dm0=frozen.copy())
    out = xps.core.verify(mf, n)
    occ, orb, overlap = mom(mf.mo_energy, mf.mo_coeff)
    weight = float(xps.projection(mf.mo_coeff[:, orb], s, lo, hi))
    if (
        not np.array_equal(occ, mf.mo_occ)
        or not 0.9 <= weight <= 1 + 1e-7
        or not 0.9 <= overlap <= 1 + 1e-7
    ):
        raise ArithmeticError("lost 1s hole")
    active, proj = spaces(mf)
    out.update(
        atom_index=index,
        initial_weight=p,
        initial_gap=gap,
        final_weight=weight,
        overlap=overlap,
        frozen_Ha=e0,
        projectors=proj,
        cas={},
    )
    for key in SUBSETS:
        source = states[key].target(s, ref)
        out["cas"][key] = {}
        for model, space, det in (
            ("frozen", source, e0),
            ("relaxed", active[key], mf.e_tot),
        ):
            h, eri, offset = integrals(g, space)
            ci = FixedCoreCI(h, eri, space.count, True)
            vec, record = ci.solve(offset, det)
            record.update(spin_channels(vec, space.count, len(h) - 1))
            if key == "2s2p" and model == "relaxed":
                hv, vv, e0v = singlet_projection(h, eri, offset)
                _, narrow = FixedCoreCI(hv, vv, space.count, False).solve(e0v, det)
                if narrow["energy_Ha"] + 1e-7 < record["energy_Ha"]:
                    raise ArithmeticError("variational order violated")
                record["valence_singlet_only"] = narrow
            pole, norm = sudden(source, space, s, vectors[key], vec)
            record.update(beta_removal_weight=pole, source_norm=norm)
            out["cas"][key][model] = record
            print(
                basis,
                item[0],
                index,
                key,
                model,
                record["energy_Ha"],
                pole,
                record["calls"],
                record["solve_wall_s"],
                flush=True,
            )
    return out


def metrics(values, exp):
    # Each input carries the three oxygen sites followed by both N sites.
    v = np.asarray(values)
    if not (
        v.shape == (5,)
        and np.isfinite(v).all()
        and max(abs(v[1] - v[2]), abs(v[3] - v[4])) <= 0.01
    ):
        raise ValueError("incomplete or inequivalent sites")
    be = np.array([v[0], v[1:3].mean(), v[3:].mean()])
    errors = be - exp
    return dict(
        binding_eV=be.tolist(),
        errors_eV=errors.tolist(),
        mae_eV=abs(errors).mean(),
        max_eV=abs(errors).max(),
        splitting_eV=be[0] - be[1],
        splitting_error_eV=errors[0] - errors[1],
    )


def summarize(data):
    if (
        data["failures"]
        or data["source_sha256"] != provenance()
        or data["geometry_sha256"] != xps.core.GEOMETRY_SHA256
        or data["HARTREE_EV"] != EV
        or set(data["runs"]) != set(BASES)
    ):
        raise ValueError("invalid provenance or incomplete run")
    control = json.loads(CONTROL.read_text())
    ref = json.loads((CONTROL.parents[1] / "non_xas" / "scan3.json").read_text())
    if (
        control["geometry_sha256"] != data["geometry_sha256"]
        or ref["table_sha256"] != xps.core.TABLE_SHA256
        or xps.core.sha(CONTROL.parents[1] / "non_xas" / "scan3.json")
        != control["source_sha256"]["scan3.json"]
    ):
        raise ValueError("changed experimental reference")
    pairs = [(n, k) for n in NAMES for k in xps.SITES[n]]
    exp = np.asarray(
        [ref["molecules"][n]["lines"][k]["experiment_eV"] for n, k in pairs]
    )
    previous = [s for n in NAMES for s in control["molecules"][n]["sites"]]
    comparisons = {
        key: metrics([s[key]["binding_eV"] for s in previous], exp)
        for key in ("ROKS", "UKS")
    }

    def better(a, b):
        return bool(
            a["mae_eV"] < b["mae_eV"]
            and abs(a["splitting_error_eV"]) < abs(b["splitting_error_eV"])
        )

    reports = {}
    for basis, run in data["runs"].items():
        cases = []
        for n in NAMES:
            g = run[n]["initial"]
            sites = run[n]["sites"]
            if [s["atom_index"] for s in sites] != [
                i for ids in xps.SITES[n].values() for i in ids
            ]:
                raise ValueError("wrong atom assignments")
            cases.extend((g, s) for s in sites)
        out = {}
        for model, ref_name in (("relaxed", "energy_Ha"), ("frozen", "frozen_Ha")):
            out[model + "_HF"] = metrics(
                [(s[ref_name] - g["energy_Ha"]) * EV for g, s in cases], exp
            )
            for key in SUBSETS:
                v = [
                    (s["cas"][key][model]["energy_Ha"] - g["cas"][key]["energy_Ha"])
                    * EV
                    for g, s in cases
                ]
                weights = [
                    s["cas"][key][model]["beta_removal_weight"] for g, s in cases
                ]
                out[model + "_" + key] = dict(
                    **metrics(v, exp),
                    weights=weights,
                    identity_pass=bool(min(weights) >= 0.5),
                )
        final = "relaxed_2s2p"
        a = out[final]
        singlet = metrics(
            [
                (
                    s["cas"]["2s2p"]["relaxed"]["valence_singlet_only"]["energy_Ha"]
                    - g["cas"]["2s2p"]["energy_Ha"]
                )
                * EV
                for g, s in cases
            ],
            exp,
        )
        change = np.array(singlet["binding_eV"]) - a["binding_eV"]
        step = np.array(a["binding_eV"]) - out["relaxed_2p"]["binding_eV"]
        reports[basis] = dict(
            methods=out,
            singlet_only=singlet,
            spin_coupling_lowering_eV=change.tolist(),
            terminal_larger=bool(change[1] > change[0]),
            space_change_eV=step.tolist(),
            space_stable=bool(max(abs(step)) <= 0.05),
            improved_vs_HF=a["identity_pass"] and better(a, out["relaxed_HF"]),
            improved_vs_SCAN=a["identity_pass"]
            and all(better(a, v) for v in comparisons.values()),
            primary_accuracy=a["identity_pass"]
            and bool(a["max_eV"] <= 0.22 and abs(a["splitting_error_eV"]) <= 0.10),
        )
    primary, check = (reports[k]["methods"]["relaxed_2s2p"] for k in BASES)
    delta = np.subtract(check["binding_eV"], primary["binding_eV"])
    shift = check["splitting_eV"] - primary["splitting_eV"]
    return dict(
        experiment_eV=exp.tolist(),
        reference_doi=ref["benchmark_doi"],
        table_sha256=ref["table_sha256"],
        order=pairs,
        previous=comparisons,
        results=reports,
        basis_change_eV=delta.tolist(),
        basis_splitting_change_eV=shift,
        basis_stable=bool(
            primary["identity_pass"]
            and check["identity_pass"]
            and max(abs(shift), max(abs(delta))) <= 0.05
        ),
    )


def calculate(geometry):
    import pyscf

    identity = provenance()
    start = time.monotonic()
    load_start = os.getloadavg()[0]
    items = xps.inputs(geometry)
    runs = {basis: {} for basis in BASES}
    failures = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        jobs = {
            (basis, n): pool.submit(neutral, items[n], basis)
            for basis in BASES
            for n in NAMES
        }
        ions = {}
        for n in NAMES:
            for basis in BASES:
                try:
                    result, prep = jobs[basis, n].result()
                except (
                    ValueError,
                    RuntimeError,
                    ArithmeticError,
                    AssertionError,
                ) as ex:
                    failures[f"{basis} {n}"] = repr(ex)
                    continue
                runs[basis][n] = dict(initial=result, sites=[])
                for ids in xps.SITES[n].values():
                    for i in ids:
                        ions[basis, n, i] = pool.submit(site, items[n], prep, i, basis)
        for (basis, n, i), job in ions.items():
            try:
                runs[basis][n]["sites"].append(job.result())
            except (ValueError, RuntimeError, ArithmeticError, AssertionError) as ex:
                failures[f"{basis} {n} {i}"] = repr(ex)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = (
        4 * children.ru_maxrss + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ) / 1024
    print(
        "wall_s",
        time.monotonic() - start,
        "cpu_s",
        children.ru_utime + children.ru_stime,
        "worker_peak_MiB",
        children.ru_maxrss / 1024,
        "rss_bound_MiB",
        peak,
        flush=True,
    )
    if peak > 8192 or children.ru_maxrss > 1.8 * 1024**2:
        raise MemoryError("exceeded budget")
    return dict(
        timing=dict(
            wall_s=time.monotonic() - start,
            worker_cpu_s=children.ru_utime + children.ru_stime,
            worker_peak_MiB=children.ru_maxrss / 1024,
            rss_bound_MiB=peak,
            load_1min=[load_start, os.getloadavg()[0]],
        ),
        source_sha256=identity,
        geometry_sha256=xps.core.sha(geometry),
        pyscf=pyscf.__version__,
        HARTREE_EV=EV,
        runs=runs,
        failures=failures,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = calculate(args.geometry)
    try:
        record["score"] = summarize(record)
    finally:
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(record["score"]["results"]["heavy_s"]["methods"]["relaxed_2s2p"])
