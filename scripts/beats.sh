#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for n in pepper-intro pepper-fast coleman gut-bucket coltrane morgan dodds brown trane-blue fuller bechet; do
 out=data/wjd/derived/${n}_timing
 [[ -s ${out}.csv ]] || ../bpm2/run.sh --swing data/wjd/derived/"$n".wav -o "${out}.wav"
done
