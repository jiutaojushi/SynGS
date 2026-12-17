#!/usr/bin/env bash
# Usage: SCENES="cone desk" bash scripts/run_clsplat.sh [--dry_run]
set -euo pipefail

scripts="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
root="${scripts%/*}"
data="$root/datasets/clsplat-realworld"
output_root="$root/output/clsplat-realworld"
timestamp="$(date +%Y%m%d_%H%M%S)"

scenes=(cone cupboard desk room shelf)
if [[ -n "${SCENES:-}" ]]; then
    read -r -a scenes <<< "$SCENES"
fi

for scene in "${scenes[@]}"; do
    source="$data/$scene"
    if [[ ! -d "$source/sparse/0" ]]; then
        printf 'Missing COLMAP model: %s\n' "$source/sparse/0" >&2
        exit 1
    fi
    output="$output_root/${scene}_${timestamp}"
    printf '=== clsplat-realworld %s -> %s ===\n' "$scene" "$output" >&2
    "${PYTHON:-python}" -u "$scripts/run_pipeline.py" \
        --preset clsplat -s "$source" -m "$output" --compact_output "$@"
done
