"""Local first-order dispersion diagnostics in connected QP and eight-band KS frames."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.embedding.density_vertices import q_partners
from docs.gw_feedback import connection as c
from docs.gw_feedback import connection_anchors as anchors
from docs.gw_feedback import connection_mesh as mesh

HERE = Path(__file__).resolve().parent


def adj(a):
    return a.conj().swapaxes(-1, -2)


def velocity(e, d, overlap, weights):
    """Block velocities by unitary edge transport, interband ones via length."""
    v = np.zeros((len(e), 3, 8, 8), complex)
    sigma = []
    for block in (slice(4), slice(4, None)):
        a, s, r = np.linalg.svd(overlap[:, :, block, block])
        sigma.append(s.min())
        if s.min() <= np.sqrt(np.finfo(float).eps):
            raise ValueError("rank-deficient transport")
        link = a @ r
        shifted = link * e[weights["partner"]][:, :, None, block]
        v[:, :, block, block] = np.einsum(
            "ekij,ex->kxij", shifted @ adj(link), weights["vectors"], optimize=True
        )
    v[:, :, 4:, :4] = (
        1j * (e[:, 4:, None] - e[:, None, :4])[..., None] * d[:, 4:, :4]
    ).transpose(0, 3, 1, 2)
    v[:, :, :4, 4:] = adj(v[:, :, 4:, :4])
    if not np.allclose(v, adj(v), rtol=0, atol=1e-10):
        raise ValueError("non-Hermitian velocity")
    return v, sigma


def expand(e, d, v, delta):
    """Use a single projected Hamiltonian and compare two optical operators."""
    h = e[:, :, None] * np.eye(8) + np.einsum("kxij,x->kij", v, delta, optimize=True)
    a, u = np.linalg.eigh(h)
    gaps = a[:, 4:, None] - a[:, None, :4]
    if gaps.min() <= 0:
        raise ValueError("gap closed")
    l, r = adj(u[:, :, 4:])[:, None], u[:, :, :4][:, None]
    frozen = l @ np.moveaxis(d, -1, 1) @ r
    live = (l @ v @ r) / (1j * gaps[:, None])
    return a, gaps, np.mean(abs(frozen) ** 2, axis=1), np.mean(abs(live) ** 2, axis=1)


def score(eps, moment, omega, nk):
    x = c.optics.coordinates(nk)
    pred = np.interp(x, omega, eps)
    obs = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    return dict(
        score=c.optics.score(pred, obs),
        moment=moment,
        window_ratio=trapezoid(x * pred.imag, x) / trapezoid(x * obs.imag, x),
        peak_eV=x[pred.imag.argmax()] * mesh.EV,
        real=pred.real.tolist(),
        imag=pred.imag.tolist(),
    )


def compute(e, d, v, occ, b, n, ratios):
    with np.load(c.optics.ARCHIVE, allow_pickle=False) as data:
        nk, w = data["nk"], data["omega"]
    right = np.searchsorted(w, c.optics.coordinates(nk))
    w = w[np.unique(np.r_[right - 1, right])]
    vol = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    bins = {
        (r, method): [np.zeros(len(w), complex), 0.0, np.inf, -np.inf]
        for r in ratios
        for method in ("fixed", "moving")
    }
    gap0 = e[:, 4:, None] - e[:, None, :4]
    changes = dict.fromkeys(ratios, 0.0)
    for delta, targets in mesh.offsets(ratios):
        a, gaps, fixed, moving = expand(e, d, v, delta @ b / n)
        # Energy-only displacement of the ordered gap spectrum. No transition
        # identities or dipole weights are carried through degeneracies here.
        err = np.sum((gaps - gap0) ** 2 * occ[:, None, None]) / (16 * np.sum(occ))
        for r, f in targets:
            changes[r] += f * err
        for method, s in (("fixed", fixed), ("moving", moving)):
            y = (
                c.optics.paired(gaps.ravel(), (s * occ[:, None, None]).ravel(), w, vol)
                - 1
            )
            moment = 2 * np.sum(gaps * s * occ[:, None, None])
            for r, f in targets:
                x = bins[r, method]
                x[0] += f * y
                x[1] += f * moment
                x[2] = min(x[2], a[:, 4].min())
                x[3] = max(x[3], a[:, 3].max())
    rows = []
    for (r, method), (chi, moment, cbm, vbm) in bins.items():
        if cbm <= vbm:
            raise ArithmeticError("indirect gap closed")
        rows.append(
            dict(
                grid=n * r,
                operator=method,
                rms_gap_change_eV=mesh.EV * np.sqrt(changes[r]),
                indirect_gap_eV=mesh.EV * (cbm - vbm),
                **score(1 + chi, moment, w, nk),
            )
        )
    return rows


def input_ks(folder, n):
    """Direct eight-band KS length on irreducible centers, then unfold for 7³."""
    b, k, get, src = mesh.si_fresh.dataset(folder, n)
    old = next(
        v for v in json.loads(mesh.REF.read_bytes())["optical"] if v["mesh"] == n
    )
    if src != old["source"]:
        raise ValueError("SCF drift")
    if n != 7:
        del get
    out = folder / "OUT.ABACUS"
    energy, occ = c.optics.bo.read_eig_occ(out / "eig_occ.txt")
    energy -= energy[:, :4].max()
    if np.min(energy[:, 8] - energy[:, 7]) < 1e-4:
        raise ValueError("ambiguous band endpoint")
    kb = mesh.si_projector.read(folder / "Si.UPF")
    blocks = []
    dipoles = []
    nk = len(k) if n == 7 else len(energy)
    for i in range(nk):
        if n == 7:
            item = get(i)
            block = mesh.BlochBlock(
                k[i], item.energy_ha[:8], item.miller, item.coefficients[:8].copy()
            )
        else:
            w = c.optics.bo.read_wavefunc(out / f"wfk{i + 1}_pw.dat")
            g, _ = c.optics.bo.signed_g(w["gidx"], (48,) * 3, w["rec"], w["tpiba"])
            block = mesh.BlochBlock(
                w["k"] @ np.linalg.inv(w["rec"]),
                energy[i, :8] / mesh.EV,
                g,
                w["bands"][:8, None].copy(),
            )
        wave = block.coefficients[:, 0]
        cart = (block.k_fractional + block.miller) @ b
        p = c.optics.bo.velocity_matrix(wave[4:], wave[:4], cart) / 1j + kb.velocity(
            block, b
        )
        dip = np.zeros((8, 8, 3), complex)
        dip[4:, :4] = p / (
            1j * (block.energy_ha[4:, None, None] - block.energy_ha[None, :4, None])
        )
        dip[:4, 4:] = dip[4:, :4].conj().swapaxes(0, 1)
        blocks.append(block)
        dipoles.append(dip)
    if n == 7:
        steps, weights = c.oc._stencil(np.full(3, n), b)
        bystep = []
        partner = []
        for step in steps:
            p, g = q_partners(k, (n,) * 3, step / n)
            partner.append(p)
            bystep.append(
                np.stack(
                    [
                        adj(
                            c.gw._fast_vertex(
                                blocks[j], blocks[i], np.zeros((1, 3), int), g[i]
                            )[..., 0]
                        )
                        for i, j in enumerate(p)
                    ]
                )
            )
        a = np.array([block.energy_ha for block in blocks])
        d = np.array(dipoles)
        v, minimum = velocity(
            a, d, np.stack(bystep), dict(partner=np.array(partner), vectors=weights)
        )
        rows = compute(a, d, v, np.full(nk, 2 / nk), b, n, (1, 2))
    else:
        # At delta=0 use only the exact off-diagonal source.
        a, d = energy[:, :8] / mesh.EV, np.array(dipoles)
        v = (1j * (a[:, :, None] - a[:, None, :])[..., None] * d).transpose(0, 3, 1, 2)
        minimum = None
        rows = compute(a, d, v, occ[:, 0], b, n, (1,))
    return dict(source=src, minimum=minimum, rows=rows)


def projected(folder, n):
    report = json.loads((folder / f"anchors{n}.json").read_bytes())
    path = folder / f"anchors{n}.npz"
    if (
        report["sources"] != anchors.sources()
        or c.optics.digest(path) != report["sha256"]
        or report["n"] != n
    ):
        raise ValueError("stale anchors")
    with np.load(path, allow_pickle=False) as data:
        e, u, ks, d0, d1, p, w, s, b = [
            data[key]
            for key in (
                "e",
                "u",
                "ks",
                "ks_d",
                "qp_d",
                "partner",
                "weights",
                "overlap",
                "b",
            )
        ]
    reference = json.loads((HERE / "connection.json").read_bytes())
    target = reference["cases"][f"n{n}"]
    if (
        reference["sources"] != c.sources()
        or target["parameters"] != report["parameters"]
        or target["source"]["inputs_sha256"] != report["source"]["inputs_sha256"]
        or report["residuals"][-1] >= 1e-10
    ):
        raise ValueError("unmatched fixed point")
    occ = np.full(len(e), 2 / len(e))
    out = {}
    for label, a, d, links in (("ks", ks, d0, s), ("qp", e, d1, adj(u) @ s @ u[p])):
        v, minimum = velocity(a, d, links, dict(partner=p, vectors=w))
        out[label] = dict(minimum=minimum, rows=compute(a, d, v, occ, b, n, (1, 3, 5)))
        for row in out[label]["rows"][:2]:
            for field in ("real", "imag", "moment"):
                np.testing.assert_allclose(
                    row[field], target["spectra"][label][field], rtol=0, atol=1e-6
                )
    return dict(anchor=report, **out)


def sources():
    return (
        anchors.sources()
        | mesh.sources()
        | {
            str(p.relative_to(HERE.parents[1])): c.optics.digest(p)
            for p in [Path(__file__), HERE / "connection.json"]
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("n", type=int, nargs="?", choices=(4, 6, 7, 14))
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    n = args.n
    src = sources()
    if n is None:
        cases = {}
        for m in (4, 6, 7, 14):
            record = json.loads((args.path / f"qp{m}.json").read_bytes())
            if record["sources"] != src or record["case"]["mesh"] != m:
                raise ValueError("stale source")
            cases[str(m)] = record["case"]
        data = dict(sources=src, cases=cases)
        file = args.path / "connection_qp.json"
    else:
        t = time.perf_counter()
        cpu = time.process_time()
        load = os.getloadavg()[0]
        details = (
            projected(args.path, n)
            if n in (4, 6)
            else input_ks(args.reference / f"s{n}", n)
        )
        data = dict(
            sources=src,
            case=dict(
                mesh=n,
                **details,
                wall=time.perf_counter() - t,
                cpu=time.process_time() - cpu,
                load=[load, os.getloadavg()[0]],
                peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                affinity=sorted(os.sched_getaffinity(0)),
            ),
        )
        file = args.path / f"qp{n}.json"
    if src != sources():
        raise RuntimeError("source drift")
    file.write_text(json.dumps(data, allow_nan=False) + "\n")
