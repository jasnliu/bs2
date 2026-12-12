#!/bin/bash
# File replay; no physical capture, MIDI connection, or music playback.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="$(cat release-profile.txt)"
p=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$p scripts/verify_release.py
prefix="${1:?Give a NEW run prefix, e.g. confirm1}"
$p scripts/evaluate.py "$profile" --split dev --name "$prefix-dev"
$p scripts/evaluate.py "$profile" --split held --name "$prefix-wjd"
for spec in guitar/clean guitar/mix guitar/drums bass/clean bass/drums bass/handoff sync/weak; do
 out="$prefix-${spec/\//-}"
 $p scripts/evaluate.py "$profile" --split held --manifest "data/$spec.csv" --name "$out"
 case "$spec" in *handoff|*weak) $p scripts/entrances.py "runs/$out" "data/$spec.csv";; esac
done
$p scripts/entrances.py "runs/$prefix-wjd" data/wjd/manifest.csv
$p scripts/review.py "runs/$prefix-wjd"
$p scripts/review.py "runs/$prefix-dev"
$p scripts/synthetic.py "$profile" "$prefix-gestures"
