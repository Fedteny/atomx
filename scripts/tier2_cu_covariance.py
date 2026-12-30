"""Close all paths with half-length through 8 Å at 293 K in the 177-site model."""

import argparse
from pathlib import Path

import numpy as np

from atomx.scattering import closed_paths, debye
from scripts import excited_cu_score as foil
from scripts.tier2_cu_shells import sites


def run(archive, base, output):
    xyz, shell = sites(8)
    with np.load(archive) as f:
        np.testing.assert_array_equal(f["ip16_32_k"], foil.GRID)
        d = np.stack(
            [f["ip16_32_p_" + key][:, :13] for key in ("1_0", "16_0", "16_2")], axis=1
        )
        phases = d[:, (shell == 0).astype(int) + 2 * (shell == 2)]
        p = f["ip16_32_p"]
        kappa = f["ip16_32_electronic"] + f["ip16_32_core"]
    paths = closed_paths.closed_paths(
        xyz, p, phases, kappa, half_length_A=8, temperature_K=293, max_legs=6
    )
    np.testing.assert_array_equal(paths["count"], [176, 5310, 41910, 108960, 42240])
    with np.load(base) as f:
        if f["source"] != foil.sha256(archive) or f["debye"] != foil.sha256(
            Path(debye.__file__)
        ):
            raise ValueError("wrong electronic or thermal model")
        np.testing.assert_array_equal(xyz, f["xyz"])
        for key in ("exact", "leg", "count", "classes"):
            np.testing.assert_array_equal(paths[key][:3], f[key])
        chi = f["full"] + (paths["exact"] - paths["leg"]).sum(0)
        print(paths["count"], max(abs(chi - f["chi"])), flush=True)
    np.savez_compressed(
        output,
        **paths,
        chi=chi,
        source=foil.sha256(archive),
        base=foil.sha256(base),
        code=foil.sha256(Path(__file__)),
        paths=foil.sha256(Path(closed_paths.__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "base", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.archive, args.base, args.output)
