"""Build matched donor spaces before applying daughter CI or dispersion."""

from scipy.sparse import hstack

from atomx.properties.transitions import causal_vertices as cv
from docs.nist_dynamics import ca


def angular_spaces(state, groups):
    """All daughter blocks, without a kinetic-energy test or donor pruning."""
    labels = sorted({s for b in state["blocks"].values() for s in b["labels"]})
    reference = {"ref_" + h: [ca.ang.csf_signature(ca.reference(h))] for h in labels}
    active = {name: b["signatures"] for name, b in state["blocks"].items()}
    old = {}
    complete = {}
    for key, (sig, _) in groups.items():
        targets = reference if key[0] == 2 else active
        for name, initial in targets.items():
            legacy = ca.decay.vertices(initial, sig, ca.CORE)
            extra = cv.completion(initial, sig, ca.CORE)
            for k in sorted(legacy.keys() | extra.keys()):
                index = key, name, k
                if k in legacy:
                    old[index] = legacy[k]
                if k in legacy and k in extra:
                    a, x = legacy[k]
                    b, y = extra[k]
                    if set(a) & set(b):
                        raise ValueError("overlapping vertices")
                    complete[index] = a + b, hstack((x, y), format="csr")
                else:
                    complete[index] = legacy[k] if k in legacy else extra[k]
    return old, complete
