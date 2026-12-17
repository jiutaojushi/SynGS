#!/usr/bin/env bash
# Train SynGS on PASLCD scenes, which have two timesteps (T0 and T1).
#
# Data layout: datasets/PASLCD/<scene>/<instance>/
#
# Usage:
#   bash scripts/run_paslcd.sh
#   INSTANCES="Instance_1 Instance_2" bash scripts/run_paslcd.sh
#   SCENES="Garden Lounge" bash scripts/run_paslcd.sh
#   bash scripts/run_paslcd.sh --dry_run
set -euo pipefail

scripts="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
root="${scripts%/*}"
data="$root/datasets/PASLCD"
output_root="$root/output/paslcd"
timestamp="$(date +%Y%m%d_%H%M%S)"
vote_ratio="${VOTE_RATIO:-0.3}"
scenes=(Cantina Garden Lounge Lunch_room Meeting_room Playground Porch Pots Printing_area Zen)
instances=(Instance_1)
if [[ -n "${SCENES:-}" ]]; then
    read -r -a scenes <<< "$SCENES"
fi
if [[ -n "${INSTANCES:-}" ]]; then
    read -r -a instances <<< "$INSTANCES"
fi

dry_run=0
extra_args=()
for arg in "$@"; do
    if [[ "$arg" == "--dry_run" || "$arg" == "--dry-run" ]]; then
        dry_run=1
    else
        extra_args+=("$arg")
    fi
done
run() {
    if (( dry_run )); then echo "[dry_run]" "$@"; else "$@"; fi
}

for scene in "${scenes[@]}"; do
    for instance in "${instances[@]}"; do
        source="$data/$scene/$instance"
        if [[ ! -d "$source/sparse/0" || ! -d "$source/images" || ! -d "$source/gt_mask" ]]; then
            printf 'Expected sparse/0, images and gt_mask under %s\n' "$source" >&2
            exit 1
        fi
        output="$output_root/${scene}_${instance}_${timestamp}"
        echo "=== PASLCD $scene/$instance (T0+T1) -> $output ===" >&2
        common_flags=(
            -s "$source" -m "$output" -i images --images_t1 images
            --split_mode paslcd --timestep 0 --num_timesteps 2 --time_idx 1 -r 4
            --iterations 30000 --change_detection_iter 15000 --cl_switch_iter 15000
            --densify_until_iter 27000 --change_loss_weight 0.2 --lambda_mask_t1 0.1
            --mask_lambda_warmup_iters 5000 --mask_refine_steps 1000 --mask_refine_lr 0.001
            --cd_cue intersection --vote_ratio "$vote_ratio" --mask_bin_thresh 0.5
            --use_light_mlp --save_initial_masks --compact_output
            "${extra_args[@]+"${extra_args[@]}"}"
        )
        run "${PYTHON:-python}" -u "$root/train_cl.py" "${common_flags[@]}" \
            --stop_at_iteration 15000 --test_iterations 15000
        run "${PYTHON:-python}" -u "$root/train_cl.py" "${common_flags[@]}" \
            --start_checkpoint "$output/chkpnt15000.pth" --checkpoint_iterations 30000 --test_iterations 30000
        run "${PYTHON:-python}" -u "$root/render_time_travel.py" -m "$output" --split train --metrics_only
        run "${PYTHON:-python}" -u "$root/eval_masks.py" --strict \
            --gt "$source/gt_mask" --pred_binary "$output/change_masks/t0_to_t1/t1_poses" \
            --output "$output/change_detection_metrics.json"
    done
done
