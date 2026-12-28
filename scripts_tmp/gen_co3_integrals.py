"""One-off: Dirac-Fock atomic integrals for Co3+ 3d6 (LiCoO2), merged into atomic_integrals.json."""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atomx.embedding.charge_transfer_multiplet import dirac_fock_ion

OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas" / "atomic_integrals.json"

data = json.loads(OUT.read_text())
t = time.time()
r = dirac_fock_ion(27, 6)
data["Co3+"] = asdict(r)
f = r.final
print(f"Co3+: zeta_p {f.zeta_p:.3f} (Koopmans {f.zeta_p_koopmans:.3f})  F2pd {f.F2pd:.3f}  G1 {f.G1pd:.3f}  "
      f"G3 {f.G3pd:.3f}  F2dd(i/f) {r.initial.F2dd:.3f}/{f.F2dd:.3f}  zeta_d(i/f) {r.initial.zeta_d:.4f}/{f.zeta_d:.4f}  "
      f"({time.time() - t:.0f} s)")
OUT.write_text(json.dumps(data, indent=1, default=float))
print("merged into", OUT)
