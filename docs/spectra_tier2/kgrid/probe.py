"""Screen complex64 factor reuse with a true complex128 residual, before adoption."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg.lapack import csysv, csytrs, zsysv

from scripts import cu_k_satellite_predict as live

rec = live.cu.reciprocal


def probe():
    rows = []
    (xyz, p, d, a), _ = live.inputs()
    grid = [0, 10, 30, 60, 90]

    def pair(h, b, perm, g, work):
        rhs = rec._system(h, b, perm, g)
        norm = max(1.0, np.linalg.norm(rhs / g))

        def run(mixed):
            t = time.perf_counter()
            if mixed:
                fac, ipiv, y, info = csysv(h.T, rhs[:, None], lower=1, lwork=work)
                y = y[:, 0].astype(complex)
            else:
                _, _, y, info = zsysv(h.T, rhs[:, None], lower=1, lwork=work)
                y = y[:, 0]
            if info:
                raise ArithmeticError(info)
            residuals = []
            for ix in range(5):
                e = rhs - rec._matvec(h, y)
                err = np.linalg.norm(e / g) / norm
                residuals.append(float(err))
                if not mixed or err < 1e-13 or ix == 4:
                    break
                dy, info = csytrs(fac, ipiv, e[:, None], lower=1)
                if info:
                    raise ArithmeticError(info)
                y += dy[:, 0]
            z = rhs @ y / g[0]
            return dict(seconds=time.perf_counter() - t, errors=residuals), z

        i = len(rows)
        if i % 2:
            r1, z1 = run(True)
            r0, z0 = run(False)
        else:
            r0, z0 = run(False)
            r1, z1 = run(True)
        rows.append(
            dict(
                k=grid[i // 2] / 10,
                T=[11, 293][i % 2],
                direct=r0,
                refined=r1,
                error=float(abs(z1 - z0)),
            )
        )
        print(i, r0["seconds"] / r1["seconds"], r1["errors"], abs(z1 - z0), flush=True)
        return rhs @ (rhs / g)[perm] / g[0], z0, r0["errors"][0]

    data = xyz, p[grid], d[grid], a[grid]
    live.cu.propagate_series((xyz, p[:1], d[:1], a[:1]), [11], "reciprocal")
    with patch.object(rec, "_solve", pair):
        live.cu.propagate_series(data, [11, 293], "reciprocal")
    ratio = np.median([r["direct"]["seconds"] / r["refined"]["seconds"] for r in rows])
    print("median", ratio)
    return dict(sources=live.sources(), rows=rows, median_ratio=float(ratio))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(probe(), indent=2, allow_nan=False) + "\n")
