"""Validate the periodic case manifests and export the reproducible small space."""

import argparse
import json
import re
import shutil
from pathlib import Path

from docs.gw_p0 import cycle
from docs.non_xas.optics import digest


def assemble(root, executable):
    src = cycle.sources()

    def read(tag):
        raw = json.loads((root / f"cycle_{tag}.json").read_bytes())
        if raw["sources"] != src:
            raise ValueError(f"source drift in {tag}")
        return raw["result"]

    cases = {}
    scf = {}
    for tag, parameters in cycle.JOBS.items():
        result = read(tag)
        if (
            result["case"] != tag
            or not result["fast"]
            or tuple(result["parameters"]) != parameters
            or result["residuals"][-1] >= 1e-10
        ):
            raise ValueError(tag)
        n = parameters[0]
        folder = root / f"s{n}"
        if n not in scf:
            log = (folder / "run.log").read_text()
            seconds = re.findall(r"TOTAL\s+Time\s*:\s*([0-9.]+)", log)
            scf[n] = dict(
                seconds=float(seconds[-1]),
                inputs=cycle.q_si.dataset(folder, n)[-1]["inputs_sha256"],
            )
        if scf[n]["inputs"] != result["source"]["inputs_sha256"]:
            raise ValueError(f"SCF drift for {tag}")
        cases[tag] = result
    times = {}
    for t, tag in (("timing", "n2"), ("timing3", "n3")):
        row = read(t)
        if row["case"] != tag or "".join(r["method"] for r in row["runs"]) != "ABBA":
            raise ValueError(t)
        times[t] = row
    return dict(
        sources=src,
        cases=cases,
        **times,
        scf=scf,
        abacus_sha256=digest(executable),
        projection_sha256=digest(root / "cycle.npz"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--out", type=Path, default=cycle.HERE)
    args = parser.parse_args()
    data = assemble(args.root, args.executable)
    args.out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(args.root / "cycle.npz", args.out / "cycle.npz")
    (args.out / "cycle.json").write_text(json.dumps(data, allow_nan=False) + "\n")
