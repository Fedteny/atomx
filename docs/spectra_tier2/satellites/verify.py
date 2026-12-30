"""Verify the independent 91-point, ten-temperature forward solve."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_satellite_predict as live
from scripts import cu_k_satellites as model


def verify(path, out):
    chi, _ = model.spectra()
    frozen = model.D / "prediction.csv"
    if (
        model.sha(frozen)
        != json.loads((model.D / "report.json").read_text())["prediction"]
    ):
        raise ValueError("reference prediction changed")
    ref = np.loadtxt(frozen, delimiter=",", skiprows=1).reshape(10, 61, 6)[:, :, 2]
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        if meta["sources"] != live.sources():
            raise ValueError("source mismatch")
        np.testing.assert_array_equal(z["k_input"], np.arange(91) / 10)
        np.testing.assert_array_equal(z["k"], model.K)
        np.testing.assert_array_equal(z["temperatures_K"], model.val.series.T)
        if (
            z["residual"].shape != chi.shape
            or not np.isfinite(z["residual"]).all()
            or z["residual"].max() > 1e-9
        ):
            raise ArithmeticError("failed resolvent")
        errors = {}
        for key, a in [("chi_input", chi), ("chi", ref)]:
            np.testing.assert_allclose(z[key], a, atol=1e-9, rtol=0)
            errors[key] = float(abs(z[key] - a).max())
        info = dict(
            meta=meta,
            driver=model.sha(Path(__file__)),
            reference=model.sha(frozen),
            max_abs=errors,
            max_residual=float(z["residual"].max()),
        )
    out.write_text(json.dumps(info, indent=2) + "\n")
    print(errors, info["max_residual"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prediction", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    verify(args.prediction, args.out)
