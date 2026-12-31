"""Vacancy-traceless two-hole source in coupled residual-ion coordinates.

Designed for a matched difference of two responses. A pole ledger already
containing the neutral nonspherical closed shift must *replace* the affected
response, never append this as a second contribution.
"""

import numpy as np

from atomx.properties.transitions import ionic_response as ion


def projected_pair_elements(left, right, vacancy, kappa, direct, exchange):
    """Return a signed source for every allowed 2J, before ionic rotation.

    Bound orbital labels must be (n, kappa) pairs in a common orbital set.
    Input radial tensors and output normalization match ion.pair_elements.
    Neither a projection by J alone nor removal after applying the resolvent
    preserves the trace-free channel interference.
    """
    for label in (left, right, vacancy):
        if (
            not isinstance(label, tuple)
            or len(label) != 2
            or any(type(i) is not int for i in label)
            or label[1] == 0
            or label[0] <= ion.mb.l_of_kappa(label[1])
        ):
            raise ValueError("require (n, kappa) orbital identities")
    if type(kappa) is not int or not kappa:
        raise ValueError("invalid outgoing kappa")
    b, c, h = left[1], right[1], vacancy[1]
    same = left == right
    if same and (
        direct.keys() != exchange.keys()
        or not all(np.array_equal(v, exchange[j]) for j, v in direct.items())
    ):
        raise ValueError("identical donors require identical Slater tensors")
    result = ion.pair_elements(b, c, h, kappa, direct, exchange, same)
    if left == vacancy and c == kappa:
        d, x = {0: 1.0}, {}
    elif right == vacancy and b == kappa:
        d, x = {}, {0: 1.0}
    else:
        return result

    # A unit scalar Slater integral spans the magnetic trace. In the reversed
    # donor order its phase varies with J. Equivalent donors already live in
    # the Pauli-allowed subspace and use that space's smaller trace norm.
    q = ion.pair_elements(b, c, h, kappa, d, x, same)
    norm = sum((j + 1) * y * y for j, y in q.items())
    if not norm > 0:
        raise ArithmeticError("empty scalar direction")
    mean = sum((j + 1) * y * result[j] for j, y in q.items()) / norm
    return {j: value - q[j] * mean for j, value in result.items()}
