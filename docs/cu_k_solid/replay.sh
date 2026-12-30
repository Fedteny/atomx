#!/usr/bin/env bash
# Run from the project root. Use a new work directory. Each stage also works alone.
set -euo pipefail
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
d=${1:?work directory}
exe=${2:?absolute path of exciting_serial}
export MPLCONFIGDIR="$d/mpl"
mkdir -p "$d"
run_cu() { .venv/bin/python "scripts/cu_k_$1.py" "${@:2}"; }
temps=(293 11 50 100 150 175 200 225 250 275)
for n in 1 8 16; do run_cu lapw "$d" "$n" --exe "$exe"; done
run_cu fields "$d" "$d/current.npz"
for mesh in 12 16; do run_cu optical "$d/opt$mesh" --mesh "$mesh" --exe "$exe"; done
run_cu empty "$d/opt16" "$d/optwide" --exe "$exe"
run_cu feff "$d/feff"
run_cu temperature "$d/feff" "$d/transfer"
run_cu feff_extent "$d/extent" --primary "$d/feff"
run_cu solid "$d/current.npz" "$d/phases.npz"
run_cu solid "$d/phases.npz" "$d/s2.npz" --shell 2
for n in 4 6 8; do run_cu disorder "$d/phases.npz" "$d/path" --shell "$n"; done
for n in 2 10; do
  run_cu disorder "$d/phases.npz" "$d/path" --shell "$n" --temperature "${temps[@]}"
  run_cu disorder "$d/phases.npz" "$d/path" --shell "$n" --lmax 14
done
for flag in mp ip; do
  extra=()
  if [[ $flag == ip ]]; then extra=(--interstitial); fi
  for pair in 12_32 16_32 16_64; do
    name="$d/$flag$pair"
    run_cu solid "$d/current.npz" "$name.npz" --optical "$d/opt${pair%_*}/elf.npz" --bins "${pair#*_}" "${extra[@]}"
    for n in 2 10; do
      if [[ $flag == mp && $pair != 16_32 && $n == 10 ]]; then continue; fi
      if [[ $flag$pair == ip16_32 ]]; then
        run_cu disorder "$name.npz" "$name" --shell "$n" --temperature "${temps[@]}"
      else
        run_cu disorder "$name.npz" "$name" --shell "$n"
      fi
      if [[ $pair == 16_32 ]]; then run_cu disorder "$name.npz" "$name" --shell "$n" --lmax 14; fi
    done
  done
done
run_cu disorder "$d/ip16_32.npz" "$d/ip16_32" --shell 8
run_cu path_extent "$d/ip16_32.npz" "$d/extent.npz"
for kind in elf n32; do
  name="$d/wide_$kind"
  run_cu solid "$d/current.npz" "$name.npz" --optical "$d/optwide/$kind.npz" --interstitial
  for n in 2 10; do run_cu disorder "$name.npz" "$name" --shell "$n"; done
done
.venv/bin/python docs/cu_k_solid/report.py "$d" "$d/feff" "$d/transfer" "$d/extent" "$d/report"
