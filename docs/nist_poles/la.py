"""La film spectra with an explicitly substituted bath and joint charge relaxation."""

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import lib
from scipy.linalg import eigh

from docs.nist_dynamics import even, la
from docs.nist_poles import doped, la_local

prev = la.prev
EV = la.EV
HERE = Path(__file__).resolve().parent


def sources():
    paths = (
        HERE / "la.py",
        HERE / "doped.py",
        HERE / "la_local.py",
        Path(la_local.rel.__file__).resolve(),
        even.HERE / "even.json",
    )
    return even.inputs() | {
        str(p.relative_to(HERE.parents[1])): prev.digest(p.read_bytes()) for p in paths
    }


def map_cage(tag, c, site, oxygen):
    # The -z La sites use inversion, including a common minus on all p
    # orbitals. The latter cancels exactly in the compressed bath.
    sign = 1 if site % 14 in (0, 7) else -1
    coords = c.atom_coords()
    inv = np.linalg.inv(c.lattice_vectors())
    delta = (
        sign * la.old.cage(*la.old.LATTICE[tag])[:, None]
        + coords[site]
        - coords[oxygen]
    ) @ inv
    err = np.linalg.norm(delta - np.rint(delta), axis=2)
    if not np.all((err < 1e-7).sum(axis=1) == 1):
        raise ValueError("unmatched oxygen in substituted environment")
    sites = err.argmin(axis=1)
    shifts = np.rint(delta[np.arange(9), sites]).astype(int)
    rel = (coords[site] - coords[0]) @ inv
    distance = np.linalg.norm((rel - np.rint(rel)) @ c.a)
    return sites, shifts, distance, sign


def project_sites(tag, row, u, s):
    """Compress removal energies about each absorbing La's own 5p center."""
    c = doped.cell(tag)
    e = np.array(row["bands"]) * EV
    o = np.array(row["occupations"])
    k = np.array(row["k"])
    nk, nao = e.shape
    if (
        e.shape != (2, c.nao)
        or u.shape != (nk, nao, nao)
        or s.shape != u.shape
        or row["tag"] != tag
        or row["dopant"] != doped.DOPANTS[tag]
        or row["mesh"] != c.mesh.tolist()
        or row["source_sha256"] != prev.digest(doped.SOURCE.read_bytes())
        or row["states_sha256"] != prev.digest(u.tobytes() + s.tobytes())
        or row["residual_Ha"] >= 1e-5
        or abs(o.sum() / nk - c.nelectron) > 1e-8
        or not np.all((o >= 0) & (o <= 2))
    ):
        raise ValueError("inconsistent substituted cell")
    np.testing.assert_allclose(
        k, c.get_scaled_kpts(c.make_kpts([1, 2, 1])), rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        u.transpose(0, 2, 1) @ s @ u,
        np.broadcast_to(np.eye(nao), u.shape),
        rtol=0,
        atol=1e-8,
    )
    # 12 closed s,p semicore quartets and 24 oxygen s orbitals.
    core = 72
    gap = e[:, core].min() - e[:, core - 1].max()
    if gap <= 0 or np.any(o[:, :core] < 2 - 1e-8):
        raise ValueError(f"unisolated shallow core sector {gap}")
    a = (s @ u) * np.sqrt(o[:, None, :] / 2)
    oxygen = [i for i in range(c.natm) if c.atom_symbol(i) == "O"]
    indices = np.concatenate([prev.prior.angular_ids(c, 1, i) for i in oxygen])
    frames, weights = [], []
    for b, t in zip(a, s, strict=True):
        seed = b[indices, core:].T @ la.bath.inverse_root(t[np.ix_(indices, indices)])
        p, w = la.bath.isometry(seed, min_weight=1e-10)
        frames.append(p)
        weights.append(w.min())
    rows = {}
    all_energies, all_frames = [], []
    for i in range(c.natm):
        if c.atom_symbol(i) != "La":
            continue
        idx = prev.prior.angular_ids(c, 1, i)
        v = a[:, idx, :core].transpose(0, 2, 1).reshape(-1, 6) / np.sqrt(nk)
        w, rot = eigh(v.T @ v, s.mean(axis=0)[np.ix_(idx, idx)])
        if not w[2] < w[3] or w[3] < 0.5:
            raise ValueError("ambiguous 5p projection")
        q = v @ rot[:, -3:] / np.sqrt(w[-3:])
        origin = np.sum(q * q * e[:, :core].reshape(-1, 1)) / 3
        sites, images, distance, sign = map_cage(tag, c, i, oxygen)
        frame = la.bath.cage_frame(np.array(frames), k, sites, images)
        relative = e[:, core:] - origin
        h, info = la.bath.bath_block(relative, frame)
        all_energies.append(relative)
        all_frames.append(frame)
        rows[str(i)] = dict(
            info,
            sites=sites.tolist(),
            images=images.tolist(),
            distance_A=distance,
            orientation=sign,
            la5p_eV=origin,
            la_weight_min=w[3],
            la_rejected_max=w[2],
            cage_eV=np.trace(h[:27, :27]) / 27,
            fermi_eV=row["mu_Ha"] * EV - origin,
            bath_eV=h.tolist(),
        )
    if len(rows) != 11:
        raise ValueError("site count")
    h, info = la.bath.bath_block(
        np.concatenate(all_energies), np.concatenate(all_frames) / np.sqrt(len(rows))
    )
    return dict(
        core_gap_eV=gap,
        oxygen_weight_min=min(weights),
        positions=rows,
        average=dict(info, bath_eV=h.tolist(), cage_eV=np.trace(h[:27, :27]) / 27),
    )


def baths(directory):
    baseline = json.loads((even.HERE / "even.json").read_bytes())
    if baseline["sources"] != even.inputs():
        raise ValueError("host source changed")
    host = even.merged(baseline["films"])
    out = {}
    for tag in la.old.LATTICE:
        row = dict(host_eV=host[tag]["even50"]["bath_eV"])
        if tag != "lco":
            with np.load(directory / (tag + ".npz")) as f:
                scf = json.loads(str(f["info"]))
                row.update(scf=scf, **project_sites(tag, scf, f["u"], f["s"]))
        out[tag] = row
    return out


def spectrum(job):
    tag, name, directory, raw, block = job
    start = time.monotonic()
    with np.load(directory / "atom.npz") as a:
        levels, rotation, source = a["levels"], a["rotation"], a["source"]
    with np.load(directory / (tag + "_local.npz")) as f:
        info = json.loads(str(f["info"]))
        values = {k: f[k] for k in info["fragment_sha256"]}
        reaction = f["reaction"]
    if (
        info["sources"] != la_local.sources()
        or info["tag"] != tag
        or prev.digest(reaction.tobytes()) != info["reaction_sha256"]
        or any(
            info["fragment_sha256"][k] != prev.digest(a.tobytes())
            for k, a in values.items()
        )
    ):
        raise ValueError("local charge identity")
    mat = la.bath.replace_holes(
        values["mat"],
        values["fo"],
        values["fv"],
        values["basis"],
        np.array(block),
        "dynamic",
    )
    h, idx, c, meta = prev.rad.embed(
        mat,
        values["gas"],
        np.zeros_like(values["resp"]),
        rotation,
        levels,
        values["metric"],
        active=True,
    )
    if prev.digest(h[np.ix_(idx, idx)].tobytes()) != info["local_h_sha256"]:
        raise ValueError("different local Hamiltonian")
    h[np.ix_(idx, idx)] += (
        reaction if name != "instant" else np.kron(np.eye(4), values["resp"])
    )
    result = prev.observe(
        tag, raw, h, idx, c, source, fine=(tag == "lco" and name == "host")
    )
    result.update(
        meta,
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


def average_samples(raw, samples):
    """Average absolute calculated cross sections before window normalisation."""
    _, x, y = raw
    strength = np.array([row["source_strength"] for row in samples])
    if not np.all(strength > 0):
        raise ValueError("no spectral weight")
    intensity = np.array(
        [
            np.array(row["normalized_profile"]) * row["window_fraction"]
            for row in samples
        ]
    )
    profile = np.average(intensity, axis=0, weights=strength)
    area = la.old.rixs.trapezoid(profile, x)
    if not 0 < area < 1:
        raise ValueError("inconsistent calculated window")
    avg = {
        k: np.mean([row[k] for row in samples])
        for k in ("d1_eV", "d1_error_eV", "d2_minus_d1_eV", "source_strength")
    }
    return dict(
        avg,
        window_fraction=area,
        maximum_eV=x[profile.argmax()],
        normalized_profile=(profile / area).tolist(),
        absolute=la.old.compare(x, y, profile),
    )


def scan_rows():
    records = la.old.rixs.films(la.old.rixs.records())
    previous = json.loads((la.HERE / "la.json").read_bytes())["films"]
    for tag, (meta, x, y) in records.items():
        if (
            len(x) != 214
            or len(y) != 214
            or any(meta[k] != previous[tag][k] for k in ("id", "data_sha256", "sha256"))
        ):
            raise ValueError("experimental scan changed")
    return records


def jobs(directory, tag, row, raw):
    yield tag, "host", directory, raw, row["host_eV"]
    yield tag, "instant", directory, raw, row["host_eV"]
    if tag == "lco":
        return
    yield tag, "average", directory, raw, row["average"]["bath_eV"]
    for site, item in row["positions"].items():
        yield tag, site, directory, raw, item["bath_eV"]


def state_keys(directory, tag):
    return dict(
        atom=prev.digest((directory / "atom.npz").read_bytes()),
        local=prev.digest((directory / (tag + "_local.npz")).read_bytes()),
    )


def save_spectrum(job):
    before = sources()
    keys = state_keys(job[2], job[0])
    tag, name, result = spectrum(job)
    if before != sources() or keys != state_keys(job[2], tag):
        raise ValueError("changed spectrum inputs")
    _, _, directory, _, block = job
    bound = dict(
        sources=before,
        state_keys=keys,
        tag=tag,
        name=name,
        bath_sha256=prev.digest(np.array(block).tobytes()),
        result=result,
    )
    (directory / f"{tag}-{name}.json").write_text(json.dumps(bound, allow_nan=False))


def summary(films):
    out = {}
    for name in ("host", "average", "joint"):
        items = [f["spectra"][name] for f in films.values()]
        out[name] = dict(
            mae_eV=np.mean([abs(i["d1_error_eV"]) for i in items]),
            mean_r=np.mean([i["absolute"]["r"] for i in items]),
            mean_R=np.mean([i["absolute"]["R"] for i in items]),
            mean_window=np.mean([i["window_fraction"] for i in items]),
        )
    return out


def report(directory, workers, archive=None):
    start = time.monotonic()
    bound = sources()
    rows = baths(directory)
    base = even.merged(json.loads((even.HERE / "even.json").read_bytes())["films"])
    scans = scan_rows()
    if workers:
        submissions = [
            job
            for tag, row in rows.items()
            for job in jobs(directory, tag, row, scans[tag])
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(save_spectrum, submissions))
    with np.load(directory / "atom.npz") as a:
        atom = json.loads(str(a["info"]))
        atom["matrix_sha256"] = {
            k: prev.digest(a[k].tobytes()) for k in ("rotation", "source", "levels")
        }
    for tag, row in rows.items():
        with np.load(directory / (tag + "_local.npz")) as f:
            local = json.loads(str(f["info"]))
        record = scans[tag]
        spectra = {}
        for _, name, _, _, block in jobs(directory, tag, row, record):
            data = json.loads((directory / f"{tag}-{name}.json").read_bytes())
            if data["state_keys"] != state_keys(directory, tag):
                raise ValueError("different charge-state calculation")
            if (
                data["sources"] != bound
                or data["tag"] != tag
                or data["name"] != name
                or data["bath_sha256"] != prev.digest(np.array(block).tobytes())
            ):
                raise ValueError("changed calculation")
            spectra[name] = data["result"]
        original = base[tag]["even50"]["spectrum"]
        error = (
            np.array(spectra["instant"]["normalized_profile"])
            - original["normalized_profile"]
        )
        row["static_relative_max"] = np.max(abs(error)) / np.max(
            original["normalized_profile"]
        )
        if archive is not None:
            row["gauge"] = check_gauge(tag, directory, archive)
        if tag == "lco":
            spectra["joint"] = spectra["average"] = spectra["host"]
        else:
            spectra["joint"] = average_samples(
                record, [spectra[i] for i in row["positions"]]
            )
            moments = np.array(
                [item["d1_eV"] for key, item in spectra.items() if key != "instant"]
            )
            if np.ptp(moments) > 1e-8:
                raise ValueError("ligand removal changed the local moment")
        row.update(
            local=local,
            spectra=spectra,
            **{k: record[0][k] for k in ("id", "sha256", "data_sha256")},
        )
    if bound != sources():
        raise ValueError("changed sources")
    return dict(
        sources=bound,
        pySCF=la.pyscf.__version__,
        gas=atom,
        films=rows,
        summary=summary(rows),
        report_s=time.monotonic() - start,
    )


def check_gauge(tag, directory, archive):
    """Audit equivalent rotated donors. This diagnostic never changes a state."""
    ref = json.loads((la.HERE / "la.json").read_bytes())["films"][tag]["fragments"][
        "main"
    ]
    hashes = ref["fields"]["3"]["matrix_sha256"]
    with np.load(archive / (tag + "_main_cluster.npz")) as f:
        old = {k: f[k + "3"] for k in hashes}
    if any(prev.digest(v.tobytes()) != hashes[k] for k, v in old.items()):
        raise ValueError("wrong archived donor sample")
    with np.load(directory / (tag + "_local.npz")) as f:
        new = {k: f[k] for k in hashes}

    def columns(v):
        t = v["mat"][:, 63:, :63].reshape(2, 45, 21 * 63)
        return np.column_stack([v["basis"], v["fo"][3:, :3], *t])

    x, y = columns(new), columns(old)
    u, s, v = np.linalg.svd(x @ y.T)
    if s[-1] <= 1e-15:
        raise ValueError("ambiguous donor rotation")
    r = np.eye(48)
    r[3:, 3:] = u @ v
    q = np.kron(r, np.eye(21))
    delta = {k: np.max(abs(new[k] - old[k])) for k in old}
    aligned = new | dict(
        basis=r[3:, 3:].T @ new["basis"],
        fo=r.T @ new["fo"] @ r,
        mat=q.T @ new["mat"] @ q,
    )
    errors = {k: np.max(abs(aligned[k] - old[k])) for k in old}
    return dict(
        raw=delta, after=errors, overlap_range=s[[0, -1]].tolist(), archived_hash=hashes
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("asd", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 7 or lib.num_threads() != 1:
        raise ValueError(
            "one to seven workers with single-threaded numerical libraries"
        )
    with TemporaryDirectory() as path:
        directory = Path(path)
        with ProcessPoolExecutor(max_workers=min(3, args.workers)) as pool:
            list(pool.map(doped.solve, [(tag, directory) for tag in doped.DOPANTS]))
        la.fragment(("lco", "main", directory))
        la_local.prepare(directory, args.asd)
        with ProcessPoolExecutor(max_workers=min(4, args.workers)) as pool:
            list(pool.map(la_local.local, [(tag, directory) for tag in la.old.LATTICE]))
        data = report(directory, args.workers, args.reference)
        args.out.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
