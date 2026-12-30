"""Instrument a disposable serial exciting tree to dump Cu LAPW partial waves."""

import argparse
from pathlib import Path

CODE = """
      block
        logical :: ax_dump
        integer :: ax_band,ax_n
        character(64) :: ax_name
        complex(dp), allocatable :: ax_wf(:,:)
        inquire(file='ax_export_cu',exist=ax_dump)
        if (tlast.and.ax_dump) then
          if (natmtot/=1.or.nspnfv/=1.or.input%groundstate%tevecsv) error stop 'scalar Cu only'
          ax_n=nrmt(1)
          write(ax_name,'("ax_cu_",i4.4)') ik
          open(994,file=trim(ax_name),access='stream',form='unformatted',status='replace')
          write(994) ik,nstfv,lmmaxapw,ax_n,vkl(:,ik),wkpt(ik),evalfv(:,1)
          write(994) spr(1:ax_n,1),rwfcr(1:ax_n,:,3:4,1)
          allocate(ax_wf(lmmaxapw,ax_n))
          do ax_band=1,nstfv
            call wavefmt(1,input%groundstate%lmaxapw,1,1,ngk(1,ik),apwalm(:,:,:,:,1),evecfv(:,ax_band,1),lmmaxapw,ax_wf)
            write(994) ax_wf
          enddo
          close(994)
        endif
      end block
"""

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("copy", type=Path)
    path = p.parse_args().copy / "src/seceqn.f90"
    s = path.read_text()
    marker = "      Deallocate (apwalm)"
    if s.count(marker) != 1 or "ax_export_cu" in s:
        raise ValueError("unexpected seceqn source")
    path.write_text(s.replace(marker, CODE + marker))
