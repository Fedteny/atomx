"""Compare signed experimental errors after bending without rescaling any curve."""

import json
from pathlib import Path

import numpy as np

from docs.spectra_tier2.diagnostics import residuals
from scripts.excited_cu_score import sha256

HERE = Path(__file__).resolve().parent


def run():
    path = HERE / "verification.json"
    data = json.loads(path.read_text())
    summary = json.loads((HERE / "summary.json").read_text())
    if sha256(path) != summary["verification_sha256"]:
        raise ValueError("unverified inputs")
    cases = {**data["temperatures"], **data["aps"], "cooling": data["cooling"]}
    output = dict(
        scores_sha256=sha256(path),
        script_sha256=sha256(Path(__file__)),
        identity_sha256=sha256(Path(residuals.__file__)),
    )
    for prefix, window in (("", "full"), ("high_", "high")):
        rows = output[window] = {}
        for name, values in cases.items():
            row = rows[name] = {}
            for other in ("feff", "atomx"):
                a, r = np.array(
                    [
                        [values[m][prefix + key] for m in ("bent", other)]
                        for key in ("amplitude", "R")
                    ]
                )
                row["bent_minus_" + other] = residuals.decompose(a, r)
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
