#!/usr/bin/env bash
# Build a serial instrumented source copy and run the frozen LiF input.
set -euo pipefail
src=${EXCITING_SRC:-$HOME/code/exciting/exciting}
build=${1:?fresh source copy path}
run=${2:?fresh LiF run path}
[[ $(git -C "$src" rev-parse HEAD) == 49b8d08dcc9a0f4037366d9ca18644b16512bc40 ]]
mkdir "$build" "$run" "$run-raw"
cp -r "$src"/{CMakeLists.txt,cmake,src,xml,external} "$build/"
mkdir "$build/test"
cp "$src/test/CMakeLists.txt" "$build/test/"
.venv/bin/python "$(dirname "$0")/export_vertices.py" "$build"
.venv/bin/python "$(dirname "$0")/export_cu.py" "$build"
export PATH="$HOME/miniconda3/envs/ambit/bin:$PATH"
export FC=gfortran CC=gcc CXX=g++ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake=${CMAKE:-$HOME/.local/bin/cmake}
"$cmake" -S "$build" -B "$build/b" -DMPI=OFF -DOMP=OFF -DIDIEL=OFF -DSPGLIB=OFF \
    -DFFTW3_ROOT="$HOME/miniconda3/envs/abacus" -DCMAKE_PREFIX_PATH="$HOME/miniconda3/envs/ambit" \
    -DCMAKE_Fortran_FLAGS_RELEASE="-O1" -DCMAKE_C_FLAGS_RELEASE="-O1"
nice -n 15 "$cmake" --build "$build/b" -j 4
cp "$src"/test/test_farm/BSE/PBE_SOL-LiF/ref/{Li.xml,F.xml,input.xml} "$run/"
exe=$(realpath "$build/b/src/exciting_serial")
(cd "$run" && "$exe" >run.log 2>&1)
cp "$run"/{Li.xml,F.xml,input.xml} "$run-raw/"
sed -i 's/<BSE bsetype=/<BSE nosymspec="true" bsetype=/' "$run-raw/input.xml"
(cd "$run-raw" && "$exe" >run.log 2>&1)
