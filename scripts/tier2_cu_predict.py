"""Predict unweighted Cu K EXAFS using fixed high-frequency or Thomas-Fermi poles.

Accept pinned ip16_32.json, ip16_32_tf.json, or the original results.npz.
Repacking either changes its digest. No spectra or FEFF files are read.
chi is the correlated six-leg baseline, delta_chi the optional collinear
bending increment, and combined their sum. All three use [temperature, k].
"""

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from atomx.scattering import closed_paths, debye, real_space, reciprocal
from scripts import cu_k_bending as bend
from scripts import excited_cu_score as foil
from scripts import tier2_cu_shells as shells

COUNT = [176, 5310, 41910, 108960, 42240]
CLASSES = [9, 141, 977, 2405, 910]
GRID = np.arange(30, 91) / 10
COMPACT = (
    Path(__file__).resolve().parents[1] / "docs/spectra_tier2/production/ip16_32.json"
)
JSON_SHA256 = "9b052b0756615ca674729c6415df52dcb409c86b87baf21e6bd0fbdfe55ccdbf"
SITE_TABLES = ("p_16_0", "p_16_2", "p_1_0")
VECTORS = ("k", "p", "core", "electronic")
IDENTITY = {
    "model": "ip16_32",
    "source_sha256": bend.EXPECTED["results.npz"],
    "units": {
        "k": "1/angstrom",
        "p": "1/angstrom",
        "core": "1/angstrom",
        "electronic": "1/angstrom",
        "phases_l0_to_l12": "radian",
    },
}


TF_COMPACT = COMPACT.parents[1] / "dispersion/ip16_32_tf.json"
TF_IDENTITY = {
    "model": "ip16_32_tf",
    "source_sha256": "ebd57527eb57594e746b98128b91a455dccf607b546087e2521191b513d17828",
    "units": IDENTITY["units"],
}
TF_SHA256 = "6b8254686491ceb4a0e925576142ba109d086d69807a8f3bcecc7956bcedcd21"


def export_json(archive):
    """Return the reproducible compact input as bytes from the verified NPZ."""
    if foil.sha256(Path(archive)) == TF_IDENTITY["source_sha256"]:
        identity, prefix = TF_IDENTITY, ""
    else:
        bend.source(archive)
        identity, prefix = IDENTITY, "ip16_32_"
    with np.load(archive, allow_pickle=False) as f:
        arrays = {key: f[prefix + key].tolist() for key in VECTORS}
        arrays.update({key: f[prefix + key][:, :13].tolist() for key in SITE_TABLES})

    # repr-based JSON floats preserve all binary64 digits. One phase row per line.
    def encode(x):
        return json.dumps(x, allow_nan=False, separators=(",", ":"))

    fields = []
    for key, value in {**identity, **arrays}.items():
        if key in SITE_TABLES:
            text = "[\n    " + ",\n    ".join(map(encode, value)) + "\n  ]"
        else:
            text = encode(value)
        fields.append(f'  "{key}": {text}')
    return ("{\n" + ",\n".join(fields) + "\n}\n").encode()


def _compact_tables(path):
    raw = path.read_bytes()
    identity = {JSON_SHA256: IDENTITY, TF_SHA256: TF_IDENTITY}.get(
        hashlib.sha256(raw).hexdigest()
    )
    if identity is None:
        raise ValueError("compact Cu input digest changed")
    doc = json.loads(raw)
    if any(doc[key] != value for key, value in identity.items()):
        raise ValueError("incompatible Cu model, archive or units")
    return {
        "ip16_32_" + k: np.asarray(doc[k], dtype=float)
        for k in (*VECTORS, *SITE_TABLES)
    }


def inputs(archive):
    """Cross-check all sites against the independent three-site bending order."""
    archive = Path(archive)
    if archive.suffix == ".json":
        data = _compact_tables(archive)
        p = data["ip16_32_p"]
        phase = np.stack([data["ip16_32_" + key] for key in SITE_TABLES], axis=1)
        decay = data["ip16_32_electronic"] + data["ip16_32_core"]
    else:
        p, phase, decay = bend.source(archive)
        with np.load(archive, allow_pickle=False) as f:
            data = {"ip16_32_" + k: f["ip16_32_" + k] for k in (*VECTORS, *SITE_TABLES)}
    np.testing.assert_array_equal(data["ip16_32_k"], GRID)
    xyz, momentum, delta, attenuation = shells.electronic_inputs(data, 8, 12)
    np.testing.assert_array_equal(momentum, p)
    np.testing.assert_array_equal(attenuation, decay)
    if xyz.shape != (177, 3) or phase.shape != (61, 3, 13):
        raise ValueError("expected 177 sites and three l<=12 phase tables")
    radius = np.linalg.norm(xyz, axis=1)
    # Absorber, nearest neighbours, then bulk copper.
    kind = np.where(radius == 0, 0, np.where(np.isclose(radius, bend.R), 1, 2))
    np.testing.assert_array_equal(np.bincount(kind), [1, 12, 164])
    np.testing.assert_array_equal(delta, phase[:, kind])
    return (xyz, momentum, delta, attenuation), (p, phase, decay)


def propagate_series(electronic, temperatures, engine, *, refine=False):
    """Solve each damped resolvent, sharing fixed angular data only."""
    if engine == "direct":
        if refine:
            raise ValueError("refinement requires reciprocal propagation")
        return [shells.propagate(electronic, t) for t in temperatures]
    if engine != "reciprocal":
        raise ValueError("unknown Cu propagation engine")
    xyz, p, phases, decay = electronic

    def transmission(k, r, *, temp):
        msrd = debye.correlated_debye_msrd(r, temperature_K=temp)
        return np.exp(-decay[:, None] * r - k * k * msrd)

    return reciprocal.cubic_k_edge_series(
        xyz,
        p,
        phases,
        leg_factors=[partial(transmission, temp=t) for t in temperatures],
        refine=refine,
    )


def run(archive, output, *, temperatures=(293.0,), bending=False, engine="reciprocal"):
    archive, output = Path(archive), Path(output)
    if output.suffix != ".npz" or (output.exists() and output.samefile(archive)):
        raise ValueError("provide a distinct .npz output")
    temps = np.asarray(temperatures)
    if (
        temps.ndim != 1
        or not temps.size
        or temps.dtype.kind not in "iuf"
        or not np.isfinite(temps).all()
        or (temps < 0).any()
    ):
        raise ValueError(
            "expected a nonempty vector of finite nonnegative temperatures"
        )
    temps = temps.astype(float)
    electronic, triplet = inputs(archive)
    xyz, p, _, decay = electronic
    files = [
        Path(__file__),
        *(
            Path(mod.__file__)
            for mod in (closed_paths, debye, real_space, bend, shells, foil)
        ),
    ]
    if engine == "reciprocal":
        files.append(Path(reciprocal.__file__))
    elif engine != "direct":
        raise ValueError("unknown Cu propagation engine")
    digest = foil.sha256(archive)
    identity = TF_IDENTITY if digest == TF_SHA256 else IDENTITY
    meta = dict(
        engine=engine,
        archive_sha256=digest,
        original_npz_sha256=identity["source_sha256"],
        source_sha256={f.name: foil.sha256(f) for f in files},
        model=identity["model"],
        dispersion="thomas_fermi" if identity is TF_IDENTITY else "high_frequency",
        sites=177,
        lmax=12,
        max_legs=6,
        half_length_A=8,
        lattice_A=3.615,
        theta_K=343,
        S02=1.0,
        shift_eV=0.0,
        bending=bending,
        units="T in kelvin, k and p in inverse angstroms, dimensionless unweighted chi",
    )
    paths = closed_paths.closed_paths_temperatures(
        *electronic, temperatures_K=temps, half_length_A=8, max_legs=6
    )
    rows = []
    full = propagate_series(electronic, temps, engine)
    for temp, item, result in zip(temps, paths, full, strict=True):
        np.testing.assert_array_equal(item["count"], COUNT)
        np.testing.assert_array_equal(item["classes"], CLASSES)
        np.testing.assert_array_equal(result.k, p)
        if (
            result.residual.shape != GRID.shape
            or not np.isfinite(result.residual).all()
            or result.residual.max() > 1e-9
        ):
            raise ArithmeticError("invalid all-order residual")
        base = shells.assemble(xyz, result, item)
        increment = bend.correction(temp, *triplet) if bending else np.zeros_like(p)
        chi = base["chi"]
        if (
            increment.shape != GRID.shape
            or chi.shape != GRID.shape
            or not np.isfinite([chi, increment, chi + increment]).all()
        ):
            raise ArithmeticError("invalid prediction")
        rows.append(
            dict(
                chi=chi,
                delta_chi=increment,
                combined=chi + increment,
                residual=result.residual,
                channels=result.channels,
                full=result.full,
                single=result.single,
                exact=item["exact"],
                leg=item["leg"],
            )
        )
    meta["max_residual"] = float(max(row["residual"].max() for row in rows))
    np.savez_compressed(
        output,
        k=GRID,
        temperatures_K=temps,
        xyz_A=xyz,
        p_Ainv=p,
        kappa_Ainv=decay,
        count=COUNT,
        classes=CLASSES,
        metadata=json.dumps(meta, allow_nan=False),
        **{key: np.stack([row[key] for row in rows]) for key in rows[0]},
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=[293.0], metavar="K"
    )
    parser.add_argument(
        "--bending",
        action="store_true",
        help="add the signed correction for 60 collinear paths once",
    )
    parser.add_argument(
        "--engine",
        choices=("reciprocal", "direct"),
        default="reciprocal",
        help="share cubic translations or repeat the original per-temperature solve",
    )
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
