"""Reproducible hBN optical-limit B K-edge tensors from exciting."""

import argparse
import shutil
import subprocess
from pathlib import Path

from atomx.constants import BOHR_RADIUS_M


def prepare(path, species, mesh):
    path.mkdir(parents=True, exist_ok=True)
    for element in ("B", "N"):
        shutil.copyfile(species / (element + ".xml"), path / (element + ".xml"))
    a, c = 2.504 / (BOHR_RADIUS_M * 1e10), 6.661 / (BOHR_RADIUS_M * 1e10)
    ka = "3 3 1" if mesh == 3 else "4 4 2"
    (path / "input.xml").write_text(f"""<input>
<title>hBN B K</title>
<structure speciespath="." autormt="true">
 <crystal scale="{a}">
  <basevect>1 0 0</basevect>
  <basevect>-0.5 0.8660254037844386 0</basevect>
  <basevect>0 0 {c / a}</basevect>
 </crystal>
 <species speciesfile="B.xml"><atom coord="0 0 0"/><atom coord="0.3333333333333333 0.6666666666666666 0.5"/></species>
 <species speciesfile="N.xml"><atom coord="0.3333333333333333 0.6666666666666666 0"/><atom coord="0 0 0.5"/></species>
</structure>
<groundstate ngridk="6 6 2" xctype="GGA_PBE_SOL" gmaxvr="14.0" rgkmax="6"/>
<xs xstype="BSE" ngridk="{ka}" vkloff="0.05 0.15 0.25" ngridq="{ka}" nempty="30" gqmax="2.0" broad="0.018" tevout="true">
 <screening screentype="full" nempty="40"/>
 <BSE xas="true" xasspecies="1" xasatom="1" xasedge="K" bsesolver="lapack" bsetype="singlet" nstlxas="1 12"/>
 <qpointset><qpoint>0 0 0</qpoint></qpointset>
 <energywindow intv="5.8 9.0" points="1401"/>
 <BseTypeSet><type name="IP"/><type name="singlet"/></BseTypeSet>
</xs>
</input>
""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("species", type=Path)
    p.add_argument("exe", type=Path)
    args = p.parse_args()
    for n in (3, 4):
        path = args.path / str(n)
        prepare(path, args.species, n)
        with (path / "log").open("w") as log:
            subprocess.run(
                [args.exe.resolve()],
                cwd=path,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
