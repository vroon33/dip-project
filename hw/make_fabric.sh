#!/bin/bash
# Make <kernel>_hls/builds_fabric/<cfg> from <kernel>_hls/builds/<cfg>: the same source, config
# headers and testbench (vectors are read from the same absolute VEC_DIR), plus the option-schema line
# "syn.op=op:mul impl:fabric" so every multiplier is bound to fabric (no DSP48).
# Usage (from hw/): bash make_fabric.sh <kernel>_hls
set -e
K="$1"; S="$K/builds"; D="$K/builds_fabric"
n=0
for b in "$S"/*/; do
  cfg=$(basename "$b")
  mkdir -p "$D/$cfg"
  find "$b" -maxdepth 1 -type f \( -name '*.h' -o -name '*.c' -o -name '*.cpp' -o -name 'hls_config.cfg' \) \
    -exec cp {} "$D/$cfg/" \;
  grep -q '^syn.op=' "$D/$cfg/hls_config.cfg" && { echo "$cfg: syn.op already set"; exit 1; }
  echo "syn.op=op:mul impl:fabric" >> "$D/$cfg/hls_config.cfg"
  n=$((n+1))
done
echo "$K: $n fabric build folders in $D"
