"""Reconstruct the archived driver in scratch and compare A/B in fresh processes."""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = [
    "scripts/tier2_rixs.py",
    "src/atomx/embedding/core_spectra.py",
    "src/atomx/embedding/ed_dmft.py",
    "src/atomx/embedding/impurity.py",
    "src/atomx/embedding/charge_transfer_multiplet.py",
    "src/atomx/embedding/abacus_cf.py",
    "docs/spectra_tier2/rixs/case.json",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(root):
    return {Path(f).name: digest(root / f) for f in FILES}


def original(tmp):
    shutil.copytree(
        ROOT / "src/atomx",
        tmp / "src/atomx",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for f in (FILES[0], FILES[-1]):
        (tmp / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, tmp / f)
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / "original.patch")],
        cwd=tmp,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    old = json.loads((HERE / "report.json").read_text())["sha256"]
    if any(old[name] != value for name, value in source_hashes(tmp).items()):
        raise ValueError("old sources disagree with archived hashes")


def signed_reference(t, model):
    st, h, d, nc = model
    i, n = nc == 6, nc == 5
    ei, vi = np.linalg.eigh(h[np.ix_(i, i)])
    en, vn = np.linalg.eigh(h[np.ix_(n, n)])
    kh = t.cs.prepare_core_kh(h, st, d, ns=10)
    ops = {
        q: t.cs._one_body_sparse(
            np.array(st)[i],
            np.array(st)[n],
            [(a, b, v) for (a, b, k), v in d.items() if k == q],
        )
        for q in "zyLR"
    }
    maxima = {}
    for a, b in t.CHANNELS:
        tf = ops[b] @ vi
        errors = []
        for g, sl, amp in kh.amplitudes(t.INC, a, b):
            src = vn.conj().T @ (ops[a] @ vi[:, g])
            ref = [
                tf.conj().T @ (vn @ (src / (om - (en - ei[g]) + 0.3j)))
                for om in t.INC[sl]
            ]
            errors.extend(abs(amp - ref).ravel())
        if len(errors) != 201 * 3 * 45 or not max(errors) <= 1e-11:
            raise ArithmeticError("signed amplitude failure")
        maxima[a + b] = max(errors)
    return maxima


def worker():
    from scripts import tier2_rixs as t

    if not all(
        Path(m.__file__).resolve().is_relative_to(Path.cwd())
        for m in (t, t.cs, t.ed_dmft)
    ):
        raise ValueError("wrong worker import path")
    row = {}
    for label in ("cold", "warm"):
        before = os.getloadavg()[0]
        cpu = time.process_time()
        wall = time.perf_counter()
        v = t.atomx()
        elapsed = time.perf_counter() - wall
        ratio = (time.process_time() - cpu) / elapsed
        load = max(before, os.getloadavg()[0])
        row[label] = dict(
            wall_s=elapsed,
            cpu_over_wall=ratio,
            load=load,
            valid=bool(load < 16 and ratio >= 0.85),
        )
        if label == "cold":
            first = v
        else:
            for key in first:
                np.testing.assert_array_equal(first[key], v[key])
    model = t.atomx_model()
    st, h, d, _ = model
    stamp = hashlib.sha256(np.array(st, dtype="<i8").tobytes() + h.tobytes())
    for label, value in sorted(d.items()):
        stamp.update(str(label).encode())
        stamp.update(np.complex128(value).tobytes())
    row["model_sha256"] = stamp.hexdigest()
    if Path.cwd() == ROOT:
        row["amplitude_max"] = signed_reference(t, model)
    with np.load(HERE / "spectra.npz") as archive:
        for name in ("atomx", "edrixs"):
            check = t.compare({k: archive[name + "_" + k] for k in v}, v)
            if not check["passed"] or (
                name == "atomx"
                and max(max(q.values()) for q in check["spectra"].values()) > 1e-10
            ):
                raise ArithmeticError("archived spectrum mismatch")
            row[name] = check
    row["rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(row, allow_nan=False))


def paired(out):
    cpu = list(os.sched_getaffinity(0))
    if len(cpu) != 1:
        raise ValueError("pin to one CPU with taskset")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH="src:.",
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp)
        original(old)
        report = dict(
            cpu=cpu,
            python=sys.version.split()[0],
            numpy=np.__version__,
            original=source_hashes(old),
            production=source_hashes(ROOT),
            inputs={
                f: digest(HERE / f)
                for f in ("original.patch", "paired.py", "report.json", "spectra.npz")
            },
        )
        for key in "ABBAABBA":
            text = subprocess.check_output(
                [sys.executable, __file__, "--worker"],
                cwd=old if key == "A" else ROOT,
                env=env,
                text=True,
            )
            row = json.loads(text)
            print(key, row["cold"], row["warm"], flush=True)
            if rows and row["model_sha256"] != rows[0]["model_sha256"]:
                raise ValueError("changed states, Hamiltonian or operators")
            rows.append(dict(version=key, **row))
    info = {
        "amplitude_max": rows[1]["amplitude_max"],
        "vs_old": rows[1]["atomx"],
        "vs_edrixs": rows[1]["edrixs"],
    }
    for label in ("cold", "warm"):
        pairs = [
            {r["version"]: r[label]["wall_s"] for r in rows[i : i + 2]}
            for i in range(0, len(rows), 2)
        ]
        ratios = [p["A"] / p["B"] for p in pairs]
        valid = all(r[label]["valid"] for r in rows)
        info[label] = dict(
            all_valid=valid,
            paired_ratios=ratios,
            median_s={tag: np.median([p[tag] for p in pairs]) for tag in "AB"},
            median_ratio=np.median(ratios) if valid else None,
        )
    report.update(
        info,
        runs=[
            {
                k: v
                for k, v in r.items()
                if k not in ("atomx", "edrixs", "amplitude_max")
            }
            for r in rows
        ],
    )
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker()
    else:
        paired(Path(sys.argv[1]))
