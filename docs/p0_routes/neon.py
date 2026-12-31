"""Post-hoc comparison of the first two odd Ne I J=1 poles, with no fitted shift."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import rpa
from paired import digest

HERE = Path(__file__).resolve()
ASD = HERE.parents[2] / "benchmarks/nist_asd/levels/asd.010000"
EXPECTED = "31d3d459f74d8fdfb5563b7c7ee3df24cef7b54954714ebc1686ae0caadbeaec"


def compute(arm):
    import atomx
    from atomx.constants import HARTREE_CM1

    if Path(atomx.__file__).resolve().parent != Path.cwd() / "src/atomx":
        raise ValueError("wrong atomic source")
    call, extract = rpa.prepare(arm)
    result = call()
    values = extract(result)
    block = result[0]
    np.testing.assert_array_equal(values["id_manifold_starts"][:3], [0, 1, 2])
    weights = []
    for i, hole in enumerate(((2, -2), (2, 1))):
        ids = [j for j, (p, h) in enumerate(block.ph_pairs) if h == hole and p[1] == -1]
        weights.append(float(np.sum(block.X[ids, i] ** 2 - block.Y[ids, i] ** 2)))
    print(
        json.dumps(
            dict(
                poles_Ha=block.omega_au[:2].tolist(),
                weights=weights,
                strengths=values["e1_strength"][:2].tolist(),
                conversion=HARTREE_CM1,
                rpa=digest(Path(atomx.methods.rpa.__file__)),
            ),
            allow_nan=False,
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if digest(ASD) != EXPECTED:
        raise ValueError("Ne ASD source changed")
    lines = ASD.read_text().splitlines()
    ref = np.array([float(lines[i - 1].split("|")[3]) for i in (196, 199)])
    np.testing.assert_array_equal(ref, [134459.2871, 135888.7173])
    env = dict(
        os.environ,
        PYTHONPATH="src:.",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    rows = []
    for arm, root in (("A", args.base), ("B", args.candidate)):
        data = json.loads(
            subprocess.check_output(
                [sys.executable, str(HERE), "--worker", arm],
                cwd=root.resolve(),
                env=env,
                text=True,
            )
        )
        energy = np.asarray(data["poles_Ha"]) * data["conversion"]
        data["computed_cm1"] = energy.tolist()
        data["errors_cm1"] = (energy - ref).tolist()
        data["accepted"] = (
            (np.array(data["weights"]) > 0.5) & (np.array(data["strengths"]) > 0)
        ).tolist()
        rows.append(data)
    for key in ("poles_Ha", "weights", "strengths"):
        np.testing.assert_allclose(
            rows[1][key], rows[0][key], rtol=rpa.RTOL, atol=rpa.ATOL, equal_nan=False
        )
    np.testing.assert_array_equal(rows[0]["accepted"], rows[1]["accepted"])
    record = dict(
        script=digest(HERE),
        model=digest(Path(rpa.__file__)),
        source=digest(ASD),
        reference_cm1=ref.tolist(),
        baseline=rows[0],
        candidate=rows[1],
    )
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        compute(sys.argv[2])
    else:
        main()
