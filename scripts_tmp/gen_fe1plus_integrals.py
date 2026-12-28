"""One-off: Dirac-Fock integrals for Fe+ 3d7 (metallic Fe cluster proxy), merged into atomic_integrals.json."""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, "/data/code/atomx/src")
from atomx.embedding.charge_transfer_multiplet import dirac_fock_ion

OUT = Path("/data/code/atomx/output/fp_xas/atomic_integrals.json")
data = json.loads(OUT.read_text())
t = time.time()
r = dirac_fock_ion(26, 7)
data["Fe1+"] = asdict(r)
f = r.final
print(f"Fe1+ 3d7: zeta_p {f.zeta_p:.3f}  F2pd {f.F2pd:.3f}  G1 {f.G1pd:.3f}  F2dd(i/f) {r.initial.F2dd:.3f}/{f.F2dd:.3f}  ({time.time()-t:.0f} s)")
OUT.write_text(json.dumps(data, indent=1, default=float))
