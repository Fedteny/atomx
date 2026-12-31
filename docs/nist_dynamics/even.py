"""Body-centred periodic La removal operators for all four XRD cells."""

import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import lib
from pyscf.pbc import dft
from scipy.linalg import eigh

from docs.nist_dynamics import la, symmetry

EV = la.EV
HERE = Path(__file__).resolve().parent
MODES = ("even50", "even65")
TAGS = ("lcco", "lsco", "lbco")


def solve(job):
    tag, key, directory = job
    before = time.monotonic()
    mode, _ = symmetry.RUNS[key]
    cutoff, nk = la.MODES[mode]
    c = la.cell(tag, cutoff)
    c.mesh = c.mesh + c.mesh % 2
    k = c.make_kpts([nk, nk, 1])
    U = symmetry.translation(c, c.get_scaled_kpts(k))
    s = la.real(c.pbc_intor("int1e_ovlp", hermi=1, kpts=k))
    np.testing.assert_allclose(s, symmetry.average(s, U), atol=1e-8, rtol=0)
    mf = dft.KRKS(c, k)
    mf.xc = "PBE"
    pm = mf.get_hcore(kpts=np.concatenate([k, -k]))
    pair = (pm[: len(k)] + pm[len(k) :]) / 2
    h = 0.5 * (pair.real + pair.real.transpose(0, 2, 1))

    def difference(a):
        return np.max(abs(a - symmetry.average(a, U))) * 2 * EV

    print(key, c.mesh, difference(h), flush=True)
    evaluate = la.periodic_grid(c, k)
    d = symmetry.average(la.real(mf.get_init_guess(key="minao")), U)
    diis = lib.diis.DIIS()
    diis.space = 12
    for step in range(1, 131):  # noqa: B007
        v, n = evaluate(d)
        f = symmetry.average(h + v, U)
        err = f @ d @ s
        err -= err.transpose(0, 2, 1).copy()
        trial = diis.update(f, err)
        e, u = map(
            np.asarray,
            zip(*(eigh(a, b) for a, b in zip(trial, s, strict=True)), strict=True),
        )
        occ, mu = la.occupations(e)
        dm = symmetry.average((u * occ[:, None, :]) @ u.transpose(0, 2, 1), U)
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

    scf = residual(symmetry.average(h + v, U))
    number = np.einsum("kij,kji->", s, dm) / len(k)
    if not scf < 1e-5 or abs(number - 114) > 1e-8 or abs(n - 114) > 0.01:
        raise ArithmeticError("projected SCF")
    block, report = la.remove(tag, mode, e, occ, u, s)
    sites = np.array(report["site_eV"])
    report.update(
        tag=tag,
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
        metric_defect=np.max(abs(s - symmetry.average(s, U))) * 2,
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
    (directory / f"{tag}_{key}.json").write_text(json.dumps(report, allow_nan=False))


def generate(directory, workers):
    jobs = [(tag, key, directory) for key in reversed(MODES) for tag in TAGS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(solve, jobs))


def inputs():
    entries = (Path(__file__).resolve(), HERE / "symmetry.json")
    return symmetry.inputs() | {
        str(p.relative_to(HERE.parents[1])): la.prev.digest(p.read_bytes())
        for p in entries
    }


def merged(added):
    if set(added) != set(TAGS):
        raise ValueError("three additional cells required")
    base = json.loads((HERE / "symmetry.json").read_bytes())
    if base["sources"] != symmetry.inputs():
        raise ValueError("LCO archive drift")
    return {
        "lco": {k: base["rows"][k] for k in MODES},
        **{t: added[t]["rows"] for t in TAGS},
    }


def summarize(added):
    rows = merged(added)
    former = json.loads((HERE / "la.json").read_bytes())["films"]
    specs = {
        tag: dict(**{k: row[k]["spectrum"] for k in MODES}, **former[tag]["models"])
        for tag, row in rows.items()
    }
    averages = {}
    for key in (*MODES, "local", "bath", "fine", "TDA"):
        items = [d[key] for d in specs.values()]
        averages[key] = dict(
            mae_eV=np.mean([abs(i["d1_error_eV"]) for i in items]),
            mean_r=np.mean([i["absolute"]["r"] for i in items]),
            mean_R=np.mean([i["absolute"]["R"] for i in items]),
            mean_window=np.mean([i["window_fraction"] for i in items]),
        )
    comparisons = {}
    for model in ("TDA", "local", "bath"):
        pairs = [(d["even50"], d[model]) for d in specs.values()]
        comparisons[model] = dict(
            lower_mae=bool(
                averages[model]["mae_eV"] - averages["even50"]["mae_eV"] > 1e-8
            ),
            higher_r=all(a["absolute"]["r"] > b["absolute"]["r"] for a, b in pairs),
            lower_R=all(a["absolute"]["R"] < b["absolute"]["R"] for a, b in pairs),
            higher_area=all(
                a["window_fraction"] > b["window_fraction"] for a, b in pairs
            ),
        )
    changes = {}
    for tag, row in rows.items():
        a, b = (row[x] for x in MODES)
        sa, sb = a["spectrum"], b["spectrum"]
        changes[tag] = dict(
            cage_eV=abs(a["cage_eV"] - b["cage_eV"]),
            fermi_eV=abs(a["fermi_eV"] - b["fermi_eV"]),
            peak_eV=abs(sa["maximum_eV"] - sb["maximum_eV"]),
            window=abs(sa["window_fraction"] - sb["window_fraction"]),
            max_centroid_difference_eV=max(
                abs(x["d1_eV"] - specs[tag]["local"]["d1_eV"]) for x in (sa, sb)
            ),
        )
    return dict(means=averages, against=comparisons, changes=changes)


def report(directory, asd, workers):
    start = time.monotonic()
    sources = inputs()
    common, head = symmetry.prepare(directory, asd)
    scans = la.old.rixs.films(la.old.rixs.records())
    former = json.loads((HERE / "la.json").read_bytes())["films"]
    jobs = []
    added = {}
    for tag in TAGS:
        ref = former[tag]
        with np.load(directory / f"{tag}_main_cluster.npz") as f:
            frag = json.loads(str(f["info"]))
            hashes = frag["fields"]["3"]["matrix_sha256"]
            if hashes != ref["fragments"]["main"]["fields"]["3"]["matrix_sha256"]:
                raise ValueError("different fragment input")
        identity = {k: ref[k] for k in ("id", "data_sha256", "sha256")}
        if any(scans[tag][0][k] != v for k, v in identity.items()):
            raise ValueError("different experimental data")
        rows = {}
        for key in MODES:
            v = json.loads((directory / f"{tag}_{key}.json").read_bytes())
            mode, _ = symmetry.RUNS[key]
            previous = ref["bloch"][mode]
            mesh = np.array(previous["mesh"])
            if (
                v["tag"] != tag
                or v["mesh"] != (mesh + mesh % 2).tolist()
                or v["k"] != previous["k"]
                or v["cutoff_Ha"] != previous["cutoff_Ha"]
            ):
                raise ValueError("inconsistent mesh")
            v["fermi_eV"] = v["mu_Ha"] * EV - v["la5p_eV"]
            rows[key] = v
            jobs.append((tag, "bath", directory, scans[tag], *common[1:], {"main": v}))
        added[tag] = dict(**identity, fragment_sha256=hashes, rows=rows)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (tag, _, item) in enumerate(pool.map(la.spectral, jobs)):
            row = added[tag]["rows"][MODES[i % 2]]
            if abs(item["d1_eV"] - former[tag]["models"]["local"]["d1_eV"]) > 1e-8:
                raise ArithmeticError("local centroid changed")
            row["spectrum"] = item
    if sources != inputs():
        raise ValueError("source drift")
    return dict(
        baseline="43571bc0",
        sources=sources,
        pySCF=la.pyscf.__version__,
        NIST_sha256=head["NIST_sha256"],
        films=added,
        summary=summarize(added),
        response_wall_s=time.monotonic() - start,
    )


def main():
    import argparse
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("asd", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or lib.num_threads() != 1:
        raise ValueError("single-threaded libraries and up to four workers")
    with TemporaryDirectory() as root:
        directory = Path(root)
        generate(directory, args.workers)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(
                pool.map(
                    la.fragment, [(tag, "main", directory) for tag in la.old.LATTICE]
                )
            )
        result = report(directory, args.asd, args.workers)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
