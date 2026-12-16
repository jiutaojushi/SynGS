import argparse
import json
import os
from statistics import fmean

import cv2
import torch
from tqdm import tqdm


def calculate_metrics_torch(ground_truth, predicted):
    """Per-view foreground scores. An empty denominator counts as a perfect match."""
    gt = torch.as_tensor(ground_truth, dtype=torch.bool)
    pred = torch.as_tensor(predicted, dtype=torch.bool)
    tp = torch.count_nonzero(pred & gt).item()
    positives = torch.count_nonzero(pred).item()
    targets = torch.count_nonzero(gt).item()
    union = positives + targets - tp
    miou = tp / union if union else 1.0
    f1 = 2 * tp / (positives + targets) if positives + targets else 1.0
    precision = tp / positives if positives else 1.0
    recall = tp / targets if targets else 1.0
    return miou, f1, precision, recall


# Function to find a matching predicted file by name, ignoring the extension
def find_matching_file(gt_file_name, predicted_dir):
    folder, name = os.path.split(gt_file_name)
    directory = os.path.join(predicted_dir, folder)
    if not os.path.isdir(directory):
        return None
    stem = os.path.splitext(name)[0]
    png = os.path.join(directory, stem + '.png')
    if os.path.isfile(png):
        return png
    for pred_file in sorted(os.listdir(directory)):
        if stem == os.path.splitext(pred_file)[0]:
            return os.path.join(directory, pred_file)
    return None


def evaluate_views(ground_truth_dir, predicted_binary_dir, *, strict=False):
    """Score masks by relative GT path so two predictions can be paired by name."""
    scores = {}

    gt_files = sorted(
        os.path.relpath(os.path.join(folder, name), ground_truth_dir)
        for folder, _, files in os.walk(ground_truth_dir)
        for name in files if not name.startswith('.')
    )

    n_missing_pred = 0
    n_bad_gt = 0
    n_bad_pred = 0

    for gt_file_name in tqdm(gt_files, desc="Evaluating segmentation masks", unit="mask"):
        ground_truth_path = os.path.join(ground_truth_dir, gt_file_name)
        ground_truth = cv2.imread(ground_truth_path, cv2.IMREAD_GRAYSCALE)

        if ground_truth is None:
            n_bad_gt += 1
            continue

        _, ground_truth = cv2.threshold(ground_truth, 127, 255, cv2.THRESH_BINARY)
        ground_truth = ground_truth // 255

        predicted_binary_path = find_matching_file(gt_file_name, predicted_binary_dir)

        if predicted_binary_path:
            predicted_binary = cv2.imread(predicted_binary_path, cv2.IMREAD_GRAYSCALE)

            if predicted_binary is None:
                n_bad_pred += 1
                continue

            if ground_truth.shape != predicted_binary.shape:
                predicted_binary = cv2.resize(
                    predicted_binary,
                    (ground_truth.shape[1], ground_truth.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )

            _, predicted_binary = cv2.threshold(predicted_binary, 127, 255, cv2.THRESH_BINARY)
            predicted_binary = predicted_binary // 255

            iou, f1, precision, recall = calculate_metrics_torch(ground_truth, predicted_binary)
            scores[gt_file_name] = dict(iou=iou, f1=f1, precision=precision, recall=recall)
        else:
            n_missing_pred += 1

    if strict and (not gt_files or len(scores) != len(gt_files)):
        raise ValueError(
            f"Incomplete mask evaluation for {predicted_binary_dir}: "
            f"matched={len(scores)}/{len(gt_files)}, missing_pred={n_missing_pred}, "
            f"bad_gt={n_bad_gt}, bad_pred={n_bad_pred}"
        )

    if not scores:
        print(
            f"No valid predicted masks matched ground-truth names. "
            f"gt_files={len(gt_files)}, missing_pred={n_missing_pred}, bad_gt={n_bad_gt}, bad_pred={n_bad_pred}"
        )
    return scores


def mean_scores(scores):
    """Average each metric over views, giving each camera the same weight."""
    def average(key):
        return fmean(row[key] for row in scores.values()) if scores else 0.0

    return dict(miou=average('iou'), f1=average('f1'), precision=average('precision'), recall=average('recall'))


def evaluate_segmentation(ground_truth_dir, predicted_binary_dir, *, strict=False):
    scores = evaluate_views(ground_truth_dir, predicted_binary_dir, strict=strict)
    means = mean_scores(scores)
    if scores:
        print(f"Mean IoU: {means['miou']:.6f}")
        print(f"Mean F1: {means['f1']:.6f}")
        print(f"Mean Precision: {means['precision']:.6f}")
        print(f"Mean Recall: {means['recall']:.6f}")

    return means['miou'], means['f1'], means['precision'], means['recall']


# Main function
def main():
    parser = argparse.ArgumentParser(description="Evaluate segmentation results using mIoU, F1, Precision, Recall")
    parser.add_argument("--gt", type=str, required=True, help="Path to the ground truth masks directory")
    parser.add_argument("--pred_binary", type=str, required=True, help="Path to the binary predicted masks directory")
    parser.add_argument("--output", type=str, default="", help="Optional JSON output path")
    parser.add_argument("--strict", action="store_true", help="Require every GT mask to have a readable prediction")

    args = parser.parse_args()

    try:
        miou, f1, precision, recall = evaluate_segmentation(args.gt, args.pred_binary, strict=args.strict)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output:
        output_parent = os.path.dirname(args.output)
        if output_parent:
            os.makedirs(output_parent, exist_ok=True)
        with open(args.output, "w") as output_file:
            json.dump({
                "miou": miou,
                "f1": f1,
                "precision": precision,
                "recall": recall,
            }, output_file, indent=2)


if __name__ == "__main__":
    main()