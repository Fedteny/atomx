"""La N4,5 RIXS cuts deposited by Siewierska et al., Kusch et al. Fig. 1B."""

import hashlib
import io
from pathlib import Path

import numpy as np

_DIGEST = "05c09101c61a355e1f239767afd887f9d51df75513bebf481581bfe46a977223"
_FILMS = {
    "LSCO": "La1.84Sr0.16CuO4",
    "LBCO": "La1.84Ba0.16CuO4",
    "LCO": "La2CuO4",
    "LCCO": "La1.84Ca0.16CuO4",
}


def iter_records(root: Path):
    """Read the four cuts, retaining the distinct energy calibration of each film."""
    raw = (root / "Fig_1_B.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("changed Zenodo 17701942 Fig_1_B.csv")
    header = raw.splitlines()[0].decode("ascii").split(",")
    for label, formula in _FILMS.items():
        fields = [f"{label}_energy", f"{label}_raw_RIXS_int"]
        if any(header.count(n) != 1 for n in fields):
            raise ValueError(f"ambiguous RIXS columns for {label}")
        energy, counts = np.loadtxt(
            io.BytesIO(raw),
            delimiter=",",
            skiprows=1,
            usecols=[header.index(n) for n in fields],
        ).T
        if (
            len(energy) != 214
            or not np.all(np.diff(energy) < 0)
            or not np.isfinite([energy, counts]).all()
            or not np.all(counts >= 0)
            or not np.array_equal(counts, np.rint(counts))
        ):
            raise ValueError(f"unexpected La RIXS data for {label}")
        key = f"zenodo-17701942-{label.lower()}"
        meta = dict(
            id=key,
            scan_id=key,
            technique="RIXS",
            kind="curve",
            material=formula,
            element="La",
            edge="N4,5",
            channel="linear horizontal",
            axis="energy_loss",
            x_unit="eV",
            signal="raw_RIXS_int",
            y_unit="counts",
            source="Zenodo",
            url="https://doi.org/10.5281/zenodo.17701942",
            citation="K. Siewierska et al., Zenodo 17701942. M. Kusch, K. E. Siewierska et al., La N4,5-edge RIXS, Sci. Rep. (2026), Fig. 1B.",
            paper_url="https://doi.org/10.1038/s41598-026-74863-z",
            locator=f"Fig_1_B.csv ({', '.join(fields)})",
            sha256=_DIGEST,
            license="CC-BY-4.0",
            access="bundled",
            processing="仅取 ³D₁、³D₂ 附近的实测列，能损和计数同步倒序。未平移、归一化或加入拟合列。单一入射能切片，非二维谱图。",
            conditions=dict(
                beamline="BESSY II UE112-PGM1",
                temperature="room temperature",
                incident_energy_eV=101.8,
                incident_energy_uncertainty_eV=0.1,
                grazing_angle_deg=30,
                substrate="LaSrAlO4 (001)",
                film_thickness_nm=40 if label == "LCO" else 20,
            ),
        )
        yield meta, energy[::-1], counts[::-1]
