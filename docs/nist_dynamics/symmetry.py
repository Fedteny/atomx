"""Body-centring in the real Bloch AO metric of conventional La2CuO4."""

import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import lib
from pyscf.pbc import dft
from scipy.linalg import eigh

from docs.nist_dynamics import la

EV = la.EV
HERE = Path(__file__).resolve().parent
RUNS = {
    "even50": ("main", True),
    "even65": ("fine", True),
    "odd50": ("main", False),
    "odd65": ("fine", False),
}


def translation(cell, k):
    at = cell.atom_coords() @ np.linalg.inv(cell.lattice_vectors())
    slices = cell.aoslice_by_atom()[:, 2:]
    U = np.zeros((len(k), cell.nao, cell.nao))
    for i, r in enumerate(at):
        delta = r + 0.5 - at
        (j,) = np.where(np.linalg.norm(delta - np.rint(delta), axis=1) < 1e-8)[0]
        if cell.atom_symbol(i) != cell.atom_symbol(j):
            raise ValueError("different translated species")
        a, b = slices[i]
        p, q = slices[j]
        phase = np.exp(-2j * np.pi * k @ np.rint(delta[j]))
        U[:, p:q, a:b] = la.real(phase)[:, None, None] * np.eye(b - a)
    phase = la.real(np.exp(-2j * np.pi * k.sum(axis=1)))
    np.testing.assert_allclose(
        U @ U, phase[:, None, None] * np.eye(cell.nao), atol=1e-12
    )
    return U


def average(a, U):
    return 0.5 * (a + U.transpose(0, 2, 1) @ a @ U)


def solve(job):
    key, directory = job
    before = time.monotonic()
    mode, even = RUNS[key]
    cutoff, nk = la.MODES[mode]
    c = la.cell("lco", cutoff)
    if even:
        c.mesh = c.mesh + c.mesh % 2
    k = c.make_kpts([nk, nk, 1])
    U = translation(c, c.get_scaled_kpts(k))
    s = la.real(c.pbc_intor("int1e_ovlp", hermi=1, kpts=k))
    np.testing.assert_allclose(s, average(s, U), atol=1e-8, rtol=0)
    mf = dft.KRKS(c, k)
    mf.xc = "PBE"
    pm = mf.get_hcore(kpts=np.concatenate([k, -k]))
    pair = (pm[: len(k)] + pm[len(k) :]) / 2
    h = 0.5 * (pair.real + pair.real.transpose(0, 2, 1))

    def difference(a):
        return np.max(abs(a - average(a, U))) * 2 * EV

    print(key, c.mesh, difference(h), flush=True)
    evaluate = la.periodic_grid(c, k)
    d = average(la.real(mf.get_init_guess(key="minao")), U)
    diis = lib.diis.DIIS()
    diis.space = 12
    for step in range(1, 131):  # noqa: B007
        v, n = evaluate(d)
        f = average(h + v, U)
        err = f @ d @ s
        err -= err.transpose(0, 2, 1).copy()
        trial = diis.update(f, err)
        e, u = map(
            np.asarray,
            zip(*(eigh(a, b) for a, b in zip(trial, s, strict=True)), strict=True),
        )
        occ, mu = la.occupations(e)
        dm = average((u * occ[:, None, :]) @ u.transpose(0, 2, 1), U)
        change = np.linalg.norm(dm - d)
        if np.linalg.norm(err) < 1e-7 and change < 1e-6:
            break
        d = 0.6 * dm + 0.4 * d
    else:
        raise ArithmeticError("SCF")
    v, n = evaluate(dm)

    def residual(f):
        return np.linalg.norm(
            u.transpose(0, 2, 1) @ f @ u - np.eye(c.nao) * e[:, None, :]
        )

    scf = residual(average(h + v, U))
    number = np.einsum("kij,kji->", s, dm) / len(k)
    if not scf < 1e-5 or abs(number - 114) > 1e-8 or abs(n - 114) > 0.01:
        raise ArithmeticError("projected SCF")
    block, report = la.remove("lco", mode, e, occ, u, s)
    sites = np.array(report["site_eV"])
    report.update(
        mesh=c.mesh.tolist(),
        k=c.get_scaled_kpts(k).tolist(),
        cycles=step,
        change=change,
        cutoff_Ha=cutoff,
        raw_core_defect_eV=difference(h),
        raw_effective_defect_eV=difference(v),
        raw_fock_defect_eV=difference(h + v),
        k_pair_difference_Ha=np.max(abs(pm[: len(k)] - pm[len(k) :])),
        pair_imag_Ha=np.max(abs(pair.imag)),
        metric_defect=np.max(abs(s - average(s, U))) * 2,
        raw_residual_Ha=residual(h + v),
        residual_Ha=scf,
        integrated_number=n,
        electrons=number,
        equivalent_difference_eV=np.max(abs(sites[:4] - sites[4:])),
        mu_Ha=mu,
        bands=e.tolist(),
        occupations=occ.tolist(),
        bath_eV=block.tolist(),
        operator_sha256=la.prev.digest((h + v).tobytes() + s.tobytes() + U.tobytes()),
        wall_s=time.monotonic() - before,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(
        key,
        report["wall_s"],
        report["equivalent_difference_eV"],
        report["cage_eV"],
        report["oxygen_weight_min"],
        report["raw_residual_Ha"],
        flush=True,
    )
    (directory / f"{key}.json").write_text(json.dumps(report, allow_nan=False))


def inputs():
    base = HERE / "la.json"
    return la.inputs() | {
        str(p.relative_to(HERE.parents[1])): la.prev.digest(p.read_bytes())
        for p in (base, Path(__file__).resolve())
    }


def prepare(directory, asd):
    """Obtain the same gas multiplets and the original unshifted count scan."""
    saved = json.loads((HERE / "la.json").read_bytes())
    if saved["source_sha256"] != la.inputs():
        raise ValueError("prior source identity")
    raw = la.old.rixs.films(la.old.rixs.records())["lco"]
    ref = saved["films"]["lco"]
    identity = {k: ref[k] for k in ("id", "sha256", "data_sha256")}
    if any(raw[0][k] != v for k, v in identity.items()):
        raise ValueError("changed experiment")
    with np.load(directory / "lco_main_cluster.npz") as r:
        info = json.loads(str(r["info"]))
        previous = ref["fragments"]["main"]
        if (
            info["ground"]["atomic_input_sha256"]
            != previous["ground"]["atomic_input_sha256"]
        ):
            raise ValueError("changed fragment basis or geometry")
        hashes = info["fields"]["3"]["matrix_sha256"]
        if hashes != previous["fields"]["3"]["matrix_sha256"]:
            raise ValueError(
                "fragment matrices differ; verify SCF, solver versions and basis order"
            )
    table = la.old.base.read_asd(asd)
    record, w, source, basis = la.old.atomic(
        100, json.loads(la.old.HISTORY.read_bytes()), "davidson"
    )
    score = la.old.base.score(
        {k: record["levels"][la.old.base.label(k)] for k in la.old.KEYS}, table
    )
    for key, error in score["errors_eV"].items():
        if abs(error - saved["gas"]["score"]["errors_eV"][key]) > 1e-8:
            raise ArithmeticError("gas reference changed")
    rot, _ = la.prev.prior.recouple(basis)
    return (raw, rot, w, source), dict(
        **identity,
        score=score,
        fragment_sha256=hashes,
        NIST_sha256=saved["NIST_sha256"],
    )


def comparison(rows):
    ans = {}
    for parity in ("even", "odd"):
        a, b = (rows[parity + m] for m in ("50", "65"))
        ans[parity] = dict(
            cage_difference_eV=abs(a["cage_eV"] - b["cage_eV"]),
            fermi_difference_eV=abs(a["fermi_eV"] - b["fermi_eV"]),
            site_max_eV=max(r["equivalent_difference_eV"] for r in (a, b)),
            max_profile_difference=max(
                abs(
                    np.subtract(
                        a["spectrum"]["normalized_profile"],
                        b["spectrum"]["normalized_profile"],
                    )
                )
            ),
            peak_difference_eV=abs(
                a["spectrum"]["maximum_eV"] - b["spectrum"]["maximum_eV"]
            ),
            area_difference=abs(
                a["spectrum"]["window_fraction"] - b["spectrum"]["window_fraction"]
            ),
        )
    return ans


def report(directory, asd, workers):
    start = time.monotonic()
    sha = inputs()
    common, header = prepare(directory, asd)
    previous = json.loads((HERE / "la.json").read_bytes())["films"]["lco"]
    rows = {}
    jobs = []
    for key, (mode, even) in RUNS.items():
        y = json.loads((directory / f"{key}.json").read_bytes())
        former = previous["bloch"][mode]
        mesh = np.array(former["mesh"])
        if even:
            mesh += mesh % 2
        if (
            y["mesh"] != mesh.tolist()
            or y["cutoff_Ha"] != former["cutoff_Ha"]
            or y["k"] != former["k"]
        ):
            raise ValueError("different reciprocal mesh")
        y["fermi_eV"] = y["mu_Ha"] * EV - y["la5p_eV"]
        rows[key] = y
        # The same response routine and quadrature for all four controls.
        jobs.append(("lco", "bath", directory, *common, {"main": y}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, (_, _, trial) in zip(RUNS, pool.map(la.spectral, jobs), strict=True):
            if abs(trial["d1_eV"] - previous["models"]["local"]["d1_eV"]) > 1e-8:
                raise ArithmeticError("local first moment changed")
            rows[key]["spectrum"] = trial
    if sha != inputs():
        raise ValueError("source change")
    return dict(
        **header,
        baseline="43571bc0",
        sources=sha,
        pySCF=la.pyscf.__version__,
        rows=rows,
        summary=comparison(rows),
        response_wall_s=time.monotonic() - start,
    )


def main():
    import argparse
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("asd", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    if not 1 <= options.workers <= 4 or lib.num_threads() != 1:
        raise ValueError("single-threaded libraries and up to four workers")
    with TemporaryDirectory() as root:
        directory = Path(root)
        with ProcessPoolExecutor(max_workers=options.workers) as pool:
            list(pool.map(solve, [(key, directory) for key in RUNS]))
        la.fragment(("lco", "main", directory))
        result = report(directory, options.asd, options.workers)
        options.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
