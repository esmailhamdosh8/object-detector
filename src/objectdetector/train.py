from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.base import clone

from .data import load_dataset, load_image, split_images
from .model import (
    HogParams,
    ScanConfig,
    build_candidates,
    crop_patch,
    find_boxes,
    iou_matrix,
    to_gray,
    window_features,
)

MAX_NEGATIVE_IOU = 0.1
EVAL_MIN_SCORE = -1.0
MAX_MINING_IMAGES = 200


def box_features(gray, boxes, p, mirror=False) -> np.ndarray:
    rows = []
    for box in boxes:
        patch = crop_patch(gray, box, p)
        if mirror:
            patch = patch.transpose(Image.FLIP_LEFT_RIGHT)
        rows.append(window_features(patch, p))
    return np.array(rows, dtype=np.float32).reshape(len(rows), p.n_features)


def random_negative_boxes(rng, image_size, car_boxes, width_pool, count, p) -> np.ndarray:
    width, height = image_size
    found = []
    for _ in range(count * 20):
        if len(found) == count:
            break
        w = float(rng.choice(width_pool)) * rng.uniform(0.8, 1.25)
        h = w * p.win_h / p.win_w
        if w >= width or h >= height:
            continue
        x1, y1 = rng.uniform(0, width - w), rng.uniform(0, height - h)
        box = np.array([x1, y1, x1 + w, y1 + h])
        if len(car_boxes) and iou_matrix(box[None], car_boxes).max() >= MAX_NEGATIVE_IOU:
            continue
        found.append(box)
    return np.array(found).reshape(len(found), 4)


def build_base_samples(names, boxes, images_dir, p, seed=42, negatives_per_image=12):
    rng = np.random.default_rng(seed)
    pool = np.concatenate([boxes[n][:, 2] - boxes[n][:, 0] for n in names])
    pos, neg = [], []
    for name in names:
        gray = to_gray(load_image(Path(images_dir) / name))
        cars = boxes[name]
        pos.append(box_features(gray, cars, p))
        pos.append(box_features(gray, cars, p, mirror=True))
        negs = random_negative_boxes(rng, gray.size, cars, pool, negatives_per_image, p)
        if len(negs):
            neg.append(box_features(gray, negs, p))
    X_pos = np.concatenate(pos)
    X_neg = np.concatenate(neg) if neg else np.zeros((0, p.n_features), dtype=np.float32)
    X = np.concatenate([X_pos, X_neg])
    y = np.concatenate([np.ones(len(X_pos), dtype=int), np.zeros(len(X_neg), dtype=int)])
    return X, y


def mine_hard_negatives(names, boxes, images_dir, coef, intercept, p, cfg, min_score=-0.5, per_image=15):
    rows = []
    for name in names:
        gray = to_gray(load_image(Path(images_dir) / name))
        found, _ = find_boxes(gray, coef, intercept, p, cfg, min_score, max_detections=per_image * 4)
        if len(found) == 0:
            continue
        far = iou_matrix(found, boxes[name]).max(axis=1) < MAX_NEGATIVE_IOU
        found = found[far][:per_image]
        if len(found):
            rows.append(box_features(gray, found, p))
    return np.concatenate(rows) if rows else np.zeros((0, p.n_features), dtype=np.float32)


def fit_with_hard_negatives(estimator, X, y, boxes, images_dir, p, cfg, mining_names):
    model = clone(estimator).fit(X, y)
    hard = mine_hard_negatives(mining_names, boxes, images_dir, model.coef_.ravel(),
                               float(np.ravel(model.intercept_)[0]), p, cfg)
    if len(hard):
        X = np.concatenate([X, hard])
        y = np.concatenate([y, np.zeros(len(hard), dtype=int)])
        model = clone(estimator).fit(X, y)
    return model


def match_image(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    order = np.argsort(-pred_scores, kind="stable")
    pred_boxes, pred_scores = pred_boxes[order], pred_scores[order]
    tp = np.zeros(len(pred_boxes), dtype=bool)
    matched_iou = np.zeros(len(pred_boxes))
    if len(pred_boxes) and len(gt_boxes):
        overlaps = iou_matrix(pred_boxes, gt_boxes)
        taken = np.zeros(len(gt_boxes), dtype=bool)
        for i in range(len(pred_boxes)):
            candidates = np.where(taken, -1.0, overlaps[i])
            j = int(np.argmax(candidates))
            if candidates[j] >= iou_threshold:
                tp[i], taken[j], matched_iou[i] = True, True, candidates[j]
    return pred_scores, tp, matched_iou


def average_precision(scores, tp, n_gt) -> float:
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = np.concatenate([[0.0], cum_tp / n_gt, [1.0]])
    precision = np.concatenate([[0.0], cum_tp / np.maximum(cum_tp + cum_fp, 1e-12), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.nonzero(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))


def summarize(per_image, iou_threshold=0.5, threshold=None) -> dict:
    scores = np.concatenate([r[0] for r in per_image]) if per_image else np.zeros(0)
    tp = np.concatenate([r[1] for r in per_image]) if per_image else np.zeros(0, dtype=bool)
    ious = np.concatenate([r[2] for r in per_image]) if per_image else np.zeros(0)
    n_gt = int(sum(r[3] for r in per_image))
    out = {
        "iou_threshold": iou_threshold,
        "images": len(per_image),
        "cars": n_gt,
        "average_precision": round(average_precision(scores, tp, n_gt), 4),
    }
    if threshold is not None:
        kept = scores >= threshold
        n_tp, n_shown = int(tp[kept].sum()), int(kept.sum())
        precision = n_tp / n_shown if n_shown else 0.0
        recall = n_tp / n_gt if n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.update({
            "threshold": round(float(threshold), 4),
            "boxes_shown": n_shown,
            "true_positives": n_tp,
            "false_positives": n_shown - n_tp,
            "missed_cars": n_gt - n_tp,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mean_iou_of_matches": round(float(ious[kept & tp].mean()), 4) if n_tp else 0.0,
        })
    return out


def best_f1_threshold(per_image, iou_threshold=0.5) -> float:
    scores = np.concatenate([r[0] for r in per_image]) if per_image else np.zeros(0)
    if len(scores) == 0:
        return 0.0
    best_t, best_f1 = float(scores.max()), -1.0
    for t in np.unique(scores):
        f1 = summarize(per_image, iou_threshold, float(t))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def detect_dataset(model, names, boxes, images_dir, p, cfg, min_score=EVAL_MIN_SCORE):
    coef, intercept = model.coef_.ravel(), float(np.ravel(model.intercept_)[0])
    results = []
    for name in names:
        gray = to_gray(load_image(Path(images_dir) / name))
        found, scores = find_boxes(gray, coef, intercept, p, cfg, min_score)
        s, tp, ious = match_image(found, scores, boxes[name])
        results.append((s, tp, ious, len(boxes[name])))
    return results


def _mining_subset(names, seed):
    if len(names) <= MAX_MINING_IMAGES:
        return names
    return sorted(np.random.default_rng(seed).permutation(names)[:MAX_MINING_IMAGES].tolist())


def train(csv_path, images_dir, out_dir, model_file_name, metrics_file_name, seed=42, quick=False, max_images=None):
    out_dir = Path(out_dir)
    p, cfg = HogParams(), ScanConfig()
    boxes = load_dataset(csv_path, images_dir)
    names = sorted(boxes)
    if max_images:
        names = sorted(np.random.default_rng(seed).permutation(names)[:max_images].tolist())

    train_names, val_names, test_names = split_images(names, seed)
    X, y = build_base_samples(train_names, boxes, images_dir, p, seed)

    candidates = build_candidates(seed)
    if quick:
        candidates = {"svm_C0.1": candidates["svm_C0.1"]}

    validation_results = {}
    fitted = {}
    for name, estimator in candidates.items():
        model = fit_with_hard_negatives(estimator, X, y, boxes, images_dir, p, cfg, _mining_subset(train_names, seed))
        per_image = detect_dataset(model, val_names, boxes, images_dir, p, cfg)
        validation_results[name] = summarize(per_image)["average_precision"]
        fitted[name] = (model, per_image)
    best_name = max(validation_results, key=validation_results.get)

    model, val_per_image = fitted[best_name]
    threshold = best_f1_threshold(val_per_image)
    test_results = summarize(detect_dataset(model, test_names, boxes, images_dir, p, cfg), threshold=threshold)

    X_all, y_all = build_base_samples(names, boxes, images_dir, p, seed)
    final = fit_with_hard_negatives(candidates[best_name], X_all, y_all, boxes, images_dir, p, cfg, _mining_subset(names, seed))

    metrics = {
        "model": best_name,
        "threshold": round(threshold, 4),
        "data": {
            "annotated_photos": len(names),
            "labelled_cars": int(sum(len(boxes[n]) for n in names)),
            "train_photos": len(train_names),
            "validation_photos": len(val_names),
            "test_photos": len(test_names),
        },
        "validation_average_precision": validation_results,
        "validation": summarize(val_per_image, threshold=threshold),
        "test": test_results,
        "note": "Test scores come from the model trained on the train photos only. "
                "The saved model was retrained on all annotated photos, so it has no held-out score. "
                "Photos were split randomly and frames of one video can be near-identical, so real-world accuracy may be lower.",
    }

    bundle = {
        "model": final,
        "hog": p.to_dict(),
        "scan": cfg.to_dict(),
        "threshold": float(threshold),
        "model_name": best_name,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / model_file_name)
    (out_dir / metrics_file_name).write_text(json.dumps(metrics, indent=2))


def main(argv) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-file-name", type=str, required=True)
    parser.add_argument("--metrics-file-name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args(argv)
    train(args.csv, args.images_dir, args.out_dir, args.model_file_name, args.metrics_file_name, args.seed, args.quick, args.max_images)
