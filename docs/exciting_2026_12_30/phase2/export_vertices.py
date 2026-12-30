"""Add serial vertex dumps to a disposable exciting 49b8d08d source copy.

Run once before compiling. This never exports the assembled BSE matrix,
eigenstates, oscillator strengths or spectra. Only for the LiF scalar case.
"""

import argparse
from pathlib import Path


def insert(root, file, marker, body):
    path = root / "src/src_xs" / file
    s = path.read_text()
    if s.count(marker) != 1 or "ax_vertices" in s:
        raise ValueError(f"unexpected source version in {path}")
    path.write_text(s.replace(marker, body + "\n" + marker))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("copy", type=Path)
    src = parser.parse_args().copy
    insert(
        src,
        "scrcoulint.f90",
        "      cmuu = conjg(cmuu)",
        """
      open(991,file='ax_vertices_direct',access='stream',form='unformatted',position='append')
      write(991) iknr,jknr,numgq,cmuu,cmoo,wfc
      close(991)""",
    )
    insert(
        src,
        "exccoulint.f90",
        "      emat12 = conjg(emat12)",
        """
      if(iknr == jknr) then
        open(992,file='ax_vertices_exchange',access='stream',form='unformatted',position='append')
        write(992) iknr,numgq,ematuok(:,:,:,ik),potcl
        close(992)
      endif""",
    )
    insert(
        src,
        "m_setup_dmat.f90",
        "      deallocate(pmuok)",
        """
      open(993,file='ax_vertices_dipole',access='stream',form='unformatted',status='replace')
      write(993) pmuok
      close(993)""",
    )
