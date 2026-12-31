"""One-radiative-insertion response to a stationary static Breit field.

Real B-spline orbitals and the fixed positive-energy projector of
:class:`MagneticResponse` are required. The model changes the orbitals,
not the model QED kernels. There is no explicit two-electron radiative
vertex or energy derivative of a bound-state QED self-energy here.
"""

import numpy as np

from atomx.corrections import qed
from atomx.corrections.qedmod import get_backend
from atomx.corrections.qedmod.wk import V_wichmann_kroll_fmn
from atomx.properties.transitions.kl_magnetic import MagneticResponse


def self_energy_matrix(ws, z, kappa):
    """Shabaev expectation on the whole padded radial basis, including P-Q."""
    if kappa not in (-1, 1, -2, 2, -3):
        raise ValueError("Shabaev projectors require s, p or d")
    n = ws["ns"]
    states = [(v[:n], v[n:], kappa) for v in np.eye(2 * n)]
    return get_backend("shabaev").radial_matrix(states, ws, z)


def _vp_matrix(ws, kernel):
    """A scalar potential does not couple P to Q or different kappas."""
    n = ws["ns"]
    unit = np.eye(n)
    zero = np.zeros(n)
    p = qed.short_range_radial_matrix([(u, zero, -1) for u in unit], ws, kernel)
    if ws["ksp"] == ws["ksq"] and np.array_equal(ws.get("tp", ws["t"]), ws["t"]):
        q = p
    else:
        q = qed.short_range_radial_matrix([(zero, u, -1) for u in unit], ws, kernel)
    out = np.zeros((2 * n, 2 * n))
    out[:n, :n], out[n:, n:] = p, q
    return out


class _Coupled(MagneticResponse):
    """Use the same Cayley chart and signed saddle solver for b B + t A."""

    def __init__(self, model, b, t, operator):
        bare = model.magnetic
        self.ws = bare.ws
        self.dc = bare.dc
        self.breit = bare.breit
        self.blocks = bare.blocks
        self.model = model
        self.b = b
        self.t = t
        self.operator = operator
        self.reference = (
            bare.reference[0],
            b * bare.reference[1] + t * model.reference[operator],
        )
        self.last = None

    def evaluate(self, chart, angles):
        x, pull = self.unpack(chart, angles)
        d, g = self.dc.evaluate(x)
        b, gb = self.breit.evaluate(x)
        a, ga = self.model.action(x, self.operator)
        self.last = (b, a, x)
        return d, self.b * b + self.t * a, pull(g), pull(self.b * gb + self.t * ga)


class MixedResponse:
    """Two external fields on a single fixed one-hole radial manifold.

    ``S`` inserts the semilocal and nonlocal Shabaev self-energy.
    ``Q`` also inserts Uehling and FMN Wichmann--Kroll. All three are
    one-body operators with the same calibration as the reference model.
    The nuclear potential in the Dirac solver remains unchanged.
    """

    def __init__(self, result, hole):
        self.magnetic = m = MagneticResponse(result, hole)
        ws, z = m.ws, result.Z
        self.shells = tuple(result.subshells)
        self.z = z
        self.uehling = _vp_matrix(ws, lambda r: qed.uehling_potential(r, z))
        self.wk = _vp_matrix(ws, lambda r: V_wichmann_kroll_fmn(r, z))
        self.blocks = []
        for block in m.blocks:
            idx = block.indices
            k = self.shells[idx[0]].kappa
            s = self_energy_matrix(ws, z, k)
            self.blocks.append((idx, {"S": s, "Q": s + self.uehling + self.wk}))
        chart = m.chart()
        bare = m.unpack(chart, np.zeros_like(chart[1]))[0]
        self.reference = {k: self.action(bare, k)[0] for k in ("S", "Q")}
        self.original = self.trace(bare)
        self.check(self.original, self.reference)

    def trace(self, x):
        """Direct expectations on occupied spinors, independent of basis assembly."""
        occ = [
            (*u, s.occupation, s.kappa, s.label)
            for u, s in zip(x, self.shells, strict=True)
        ]
        args = occ, self.magnetic.ws, self.z
        return dict(
            se=get_backend("shabaev").compute(*args).E_SE,
            vp=qed.compute_vp_energy(*args),
            wk=qed.compute_wk_vp_energy(*args, method="fmn"),
        )

    @staticmethod
    def check(direct, projected):
        if not (
            abs(direct["se"] - projected["S"]) < 1e-9
            and abs(sum(direct.values()) - projected["Q"]) < 1e-9
        ):
            raise ArithmeticError("inconsistent one-body radiative operators")

    def action(self, x, operator):
        """Return expectation and unconstrained coefficient derivative (Hartree)."""
        if operator not in ("S", "Q") or x.shape != (
            len(self.shells),
            2,
            self.magnetic.ws["ns"],
        ):
            raise ValueError("invalid operator or coefficient shape")
        g = np.empty_like(x, dtype=float)
        for idx, mats in self.blocks:
            q = self.magnetic.dc.q[idx, None]
            v = x[idx].reshape(len(idx), -1)
            g[idx] = (q * (v @ mats[operator])).reshape(len(idx), 2, -1)
        return float(np.vdot(x, g)), 2 * g

    def stationary(self, b, t, operator="Q"):
        """Solve D + b B + t A for signed real fields on the same saddle.

        Return occupied spinors and a ledger. The ledger's reduced energy
        subtracts D(0,0) + b B(0,0) + t A(0,0) before differencing.
        Finite t is for differentiation only.
        """
        if not (-1 <= b <= 1 and -1 <= t <= 1 and operator in ("S", "Q")):
            raise ValueError("invalid signed field or operator")
        mixed = _Coupled(self, b, t, operator)
        _, d = mixed.solve()
        breit, a, x = mixed.last
        costs = {
            k: d[k]
            for k in (
                "iterations",
                "gradient_Ha",
                "angle_norm",
                "minimum_retained",
                "gram",
                "dimension",
                "occupied_rotations",
            )
        }
        return x, dict(
            b=b,
            t=t,
            operator=operator,
            dc_Ha=d["dc_Ha"],
            breit_Ha=breit,
            insertion_Ha=a,
            reduced_Ha=d["response_Ha"],
            **costs,
        )


def field_points(h):
    """Central stencils for the mixed partials and first-order insertion."""
    if not 0 < h < 1:
        raise ValueError("field step must be in (0,1)")
    for x in (-h, h):
        yield x, 0, "S"
        yield 0, x, "S"
        yield 0, x, "Q"
        yield 1, x, "Q"
        for y in (-h, h):
            yield x, y, "S"
