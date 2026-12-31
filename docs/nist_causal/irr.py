"""Reassemble point-nucleus screened SE and separate mixed-model data tests."""

import hashlib
import json
from pathlib import Path

import numpy as np

from atomx.constants import ALPHA, HARTREE_EV
from docs.nist_causal import irr_mesh as mesh
from docs.nist_causal import irr_vertex as vr
from docs.nist_dynamics import qed
from docs.nist_poles import vertex

HERE = Path(__file__).resolve()
OUT = HERE.with_suffix(".json")
# physics/0506036 Table I B, diagonal 1s self energy. Zero + one potential,
# first 15 complete |kappa| blocks, Mohr reference total.
DIAGONAL = (
    -0.171545,
    1.632207,
    0.012042,
    0.008313,
    0.003806,
    0.001988,
    0.001158,
    0.000731,
    0.000490,
    0.000344,
    0.000251,
    0.000188,
    0.000145,
    0.000114,
    0.000091,
    0.000074,
)
MOHR = 1.4909160


def _uranium(ground):
    """Only replace the known 1s² screened self-energy in the 2005 background."""
    legacy = qed.se.spherical_shell(92)
    if legacy.rms_fm != 5.860:
        raise ValueError("different radius")
    matrix = np.array(qed.U_TOTAL)
    shift = ground - legacy.matrix_eV[0]
    matrix[0] += shift
    values, _ = qed.se.he_like_levels(matrix)
    lines = qed.stats({label: values[i] - values[0] for label, i in qed.LINES.items()})
    # Any ground-state correction shifts x and y equally. Test whether
    # their one-uncertainty windows could overlap after ANY common shift.
    dx, dy = (lines["err_eV"][k] for k in ("x", "y"))
    sx, sy = (qed.MEASURED[k][1] for k in ("x", "y"))
    gap = abs(dx - dy) - np.hypot(sx, qed.CAL) - np.hypot(sy, qed.CAL)
    return dict(
        replacement_eV=shift,
        lines=lines,
        xy_interval_defect_eV=dx - dy,
        xy_interval_pull=(dx - dy) / np.hypot(sx, sy),
        xy_common_shift_gap_eV=max(0.0, gap),
        external=qed.stats({key: v[2] for key, v in qed.MEASURED.items()}),
    )


def collect(m, v):
    if m["sources"] != mesh.sources() or v["sources"] != vr.sources():
        raise ValueError("source mismatch")
    ir = mesh.summarize(m["rows"])
    vertex_data = vr.summarize(v["rows"])
    if ir != m["summary"] or vertex_data != v["summary"]:
        raise ValueError("changed source terms")
    u = m["rows"][0]
    if u["z"] != 92 or u["grid"] != list(mesh.FINE):
        raise ValueError("missing diagonal anchor")
    parts = [u["zero"][0] + u["one"][0]] + [x[0] for x in u["partials"][0][:15]]
    diagonal = dict(
        partial_defects_F=np.subtract(parts, DIAGONAL).tolist(),
        total_defect_F=u["diagonal_F"] - MOHR,
        ordinary_defect_F=u["ordinary"][0] - MOHR,
    )
    by_z = {}
    for z in vertex.CHARGES:
        k = str(z)
        i, b = ir[k], vertex_data[k]
        scale = HARTREE_EV * (z * ALPHA) ** 3
        point = vertex.RR[z][3] if z in vertex.RR else vertex.OLD[z][-1]
        unc = 0.0004 if z == 92 else 0.0003
        energy = i["irr_eV"] + b["vr_eV"]
        common = [
            sum(r["bound"]["windows"][-1]["partial_eV"][:37]) for r in v["rows"][k]
        ]
        increments = {
            "irr_" + name: i[name]
            for name in (
                "double_mesh_eV",
                "angular_eV",
                "other_eV",
                "frequency_eV",
                "radial_eV",
            )
            if name in i
        }
        increments.update(
            {
                "vr_" + name: b[name]
                for name in ("mesh_eV", "angular_eV", "frequency_eV")
            }
        )
        increments.update(
            vr_quadrature_eV=common[1] - common[0],
            joint_eV=i["double_mesh_eV"] + b["mesh_eV"],
        )
        checks = increments.values()
        d = dict(
            point_eV=energy,
            reference_eV=scale * point,
            published_unc_eV=scale * unc,
            residual_eV=energy - scale * point,
            F=energy / scale,
            reference_F=point,
            increments=increments,
            max_step_eV=max(map(abs, checks)),
            converged_steps=all(abs(x) < 0.0001 for x in checks),
            within_table=abs(energy - scale * point) <= scale * unc,
        )
        if z in vertex.OLD:
            pwr = vertex.OLD[z][0] * HARTREE_EV
            log = v["rows"][k][-1]["bound"]["log_moment_eV"]
            d["convention"] = dict(
                pwr_eV=pwr,
                log_eV=log,
                raw_difference_eV=pwr - i["irr_eV"],
                transformed_difference_eV=pwr - log - i["irr_eV"],
            )
        if z in vertex.RR:
            exp, sigma, external, _, shell = vertex.RR[z]
            size = scale * (shell - point)
            mixed = external + d["residual_eV"]
            d["experiment"] = dict(
                external_eV=external,
                size_eV=size,
                observed_eV=exp,
                sigma_eV=sigma,
                mixed_eV=mixed,
                pull=(mixed - exp) / sigma,
                omitted_irr_pull=(mixed - i["irr_eV"] - exp) / sigma,
                external_pull=(external - exp) / sigma,
            )
            if z == 92:
                d["uranium"] = _uranium(energy + size)
        by_z[k] = d
    return dict(nuclei=by_z, diagonal=diagonal)


def score():
    m, v = [json.loads(p.read_bytes()) for p in (mesh.OUT, vr.OUT)]
    return dict(
        sources={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE, mesh.OUT, vr.OUT)
        },
        report=collect(m, v),
    )


if __name__ == "__main__":
    data = score()
    OUT.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    for z, row in data["report"]["nuclei"].items():
        print(z, row["point_eV"], row["residual_eV"], row["max_step_eV"])
