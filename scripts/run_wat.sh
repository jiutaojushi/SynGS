#!/usr/bin/env bash
# Usage: SCENES="kitchen breville" bash scripts/run_wat.sh [--dry_run]
set -euo pipefail

scripts="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
root="${scripts%/*}"
data="$root/datasets/WAT"
output_root="$root/output/wat"
timestamp="$(date +%Y%m%d_%H%M%S)"

scenes=(breville car_resized community dyson grill_resized kitchen living_room mac ninja spa street)
if [[ -n "${SCENES:-}" ]]; then
    read -r -a scenes <<< "$SCENES"
fi

for scene in "${scenes[@]}"; do
    source="$data/${scene}_undistorted"
    if [[ ! -d "$source/sparse/0" ]]; then
        printf 'Missing COLMAP model: %s\n' "$source/sparse/0" >&2
        exit 1
    fi
    output="$output_root/${scene}_${timestamp}"
    printf '=== WAT %s -> %s ===\n' "$scene" "$output" >&2
    "${PYTHON:-python}" -u "$scripts/run_pipeline.py" \
        --preset wat -s "$source" -m "$output" -r "${RESOLUTION:-1}" --compact_output "$@"
done
