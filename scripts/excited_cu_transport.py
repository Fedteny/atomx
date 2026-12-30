"""Cu phase-2 LAPW sticks to a relative, angle-collected core-loss spectrum."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from atomx import constants
from atomx.embedding import elnes_transport
from atomx.lineshapes import profiles


def read_cu(path):
    """Accept the phase-2 aggregate or its standalone cu-ae.npz."""
    with np.load(path) as data:
        prefix = "cu_" if "cu_q" in data else ""
        q, weights, delta, split = (
            data[prefix + key] for key in ("q", "weights", "delta", "split")
        )
    if (
        q.ndim != 1
        or len(q) < 3
        or q[0] != 0
        or delta.shape != (2, 29, 29)
        or weights.shape != (2, len(q), 29, 29)
        or split.ndim != 0
        or split <= 0
    ):
        raise ValueError("expected phase-2 Cu LAPW L3/L2 sticks including dipole")
    np.testing.assert_allclose(
        np.linalg.norm(weights[:, 1] / q[1] ** 2 - weights[:, 0])
        / np.linalg.norm(weights[:, 0]),
        0,
        atol=1e-5,
    )
    return q, weights, delta, split.item()


def run(path, *, beam_eV, inner_mrad, outer_mrad, mean_losses):
    q, weights, delta, split = read_cu(path)
    anchor = 932.7
    step = 0.05
    widths = (0.5, 3.5)
    loss = anchor + step * np.arange(-2000, 6001)
    edges = np.append(loss, loss[-1] + step) - step / 2
    signal = np.zeros((2, len(loss)))
    mass = np.zeros(2)
    aperture = dict(beam_eV=beam_eV, inner_mrad=inner_mrad, outer_mrad=outer_mrad)
    for edge, width in enumerate(widths):
        centers = anchor + edge * split + delta[edge].ravel()
        s = weights[edge].reshape(len(q), -1)
        sticks = np.stack(
            [
                elnes_transport.annular_sticks(centers, q[1:], table, **aperture)
                for table in (s[1:], q[1:, None] ** 2 * s[0])
            ]
        )
        mass += sticks.sum(axis=1)
        sigma = width / profiles.gaussian_fwhm(1)
        # Bin-integrated Gaussian. Bound the dense CDF scratch to 32 rows.
        for i in range(0, len(centers), 32):
            block = slice(i, i + 32)
            cdf = ndtr((edges - centers[block, None]) / sigma)
            signal += sticks[:, block] @ np.diff(cdf, axis=1)
    np.testing.assert_allclose(signal.sum(axis=1), mass, atol=0, rtol=1e-10)
    single, dipole = signal
    # Explicit conditional test, not a measured Cu loss function.
    pmf = np.zeros(round(20 / step) + 1)
    pmf[-1] = 1
    result = elnes_transport.plural_scattering(single, pmf, mean_losses)
    total = single.sum()
    if not total > 0 or result.overflow / total >= 1e-10:
        raise ValueError("zero intensity or excessive mass outside the loss grid")
    metadata = dict(
        **aperture,
        L3_anchor_eV=anchor,
        splitting_eV=split,
        fwhm_eV=widths,
        step_eV=step,
        model_low_loss_eV=20.0,
        mean_losses=mean_losses,
        units="relative bin masses",
        assumptions="Cu LAPW six-axis mean as isotropic, parallel scalar Born, independent low losses",
        single_mass=total,
        dipole_mass=dipole.sum(),
        plural_mass=result.spectrum.sum(),
        overflow_fraction=result.overflow / total,
        zero_extra_probability=result.kernel[0],
        dipole_L1_vs_single=abs(dipole - single).sum() / total,
        plural_L1_vs_single=abs(result.spectrum - single).sum() / total,
        centroid_shift_eV=(
            loss @ result.spectrum / result.spectrum.sum() - loss @ single / total
        ),
        sha256={
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                path,
                __file__,
                elnes_transport.__file__,
                constants.__file__,
                profiles.__file__,
            )
        },
    )
    return dict(
        loss_eV=loss,
        single=single,
        dipole=dipole,
        plural=result.spectrum,
        kernel=result.kernel,
        low_loss_pmf=pmf,
        metadata=json.dumps(metadata, indent=2, allow_nan=False),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--beam-eV", type=float, default=200_000.0)
    p.add_argument("--inner-mrad", type=float, default=0.0)
    p.add_argument("--outer-mrad", type=float, default=20.0)
    p.add_argument("--mean-losses", type=float, default=0.5)
    args = p.parse_args()
    if args.output.suffix != ".npz" or args.output.resolve() == args.input.resolve():
        p.error("provide a distinct .npz output")
    arrays = run(
        args.input,
        beam_eV=args.beam_eV,
        inner_mrad=args.inner_mrad,
        outer_mrad=args.outer_mrad,
        mean_losses=args.mean_losses,
    )
    np.savez_compressed(args.output, **arrays)
    print(arrays["metadata"])


if __name__ == "__main__":
    main()
