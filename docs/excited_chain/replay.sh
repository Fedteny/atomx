#!/usr/bin/env bash
# Replay from matched phase-2 files, keeping a failed foil comparison visible.
set -euo pipefail
if [ "$#" -eq 2 ] && [ "$1" = "--finish" ]; then
    out=$2
    test -s "$out/nio.npz" && test -s "$out/loss.npz" || exit 2
    if [ -e "$out/feff" ] || [ -e "$out/cu-ms.npz" ] || [ -e "$out/exchange.npz" ]; then
        echo "finish requires only NiO and Cu loss outputs" >&2
        exit 2
    fi
elif [ "$#" -eq 4 ]; then
    out=$4
    mkdir "$out"
else
    echo "usage: bash $0 CU_LAPW.npz NIO_SCF_DIR NIO.npz NEW_OUTPUT_DIR" >&2
    exit 2
fi
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py=.venv/bin/python
export MPLCONFIGDIR="$out/mpl"
"$py" -m pytest -q tests/test_{real_space,r_matrix_exchange,excited_cu_score,elnes_transport,excited_nio_map}.py
if [ "$#" -eq 4 ]; then
    "$py" scripts/excited_nio_map.py --work "$2" --reference "$3" --output "$out/nio.npz"
    "$py" scripts/excited_cu_transport.py "$1" "$out/loss.npz"
fi
"$py" scripts/excited_cu_ms.py "$out/cu-ms.npz"
"$py" scripts/excited_cu_exchange.py "$out/exchange.npz"
status=0
"$py" scripts/excited_cu_score.py "$out/cu-ms.npz" "$out/feff" || status=$?
if [ "$status" != 0 ] && { [ "$status" != 1 ] || [ ! -s "$out/feff/scores.json" ]; }; then
    exit "$status"
fi
"$py" docs/excited_chain/report.py "$out" "$out/report"
exit "$status"
