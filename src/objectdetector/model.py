from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class HogParams:
    cell: int = 8
    orientations: int = 9
    win_cells_w: int = 12
    win_cells_h: int = 6

    @property
    def win_w(self) -> int:
        return self.win_cells_w * self.cell

    @property
    def win_h(self) -> int:
        return self.win_cells_h * self.cell

    @property
    def n_features(self) -> int:
        return (self.win_cells_w - 1) * (self.win_cells_h - 1) * 4 * self.orientations

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ScanConfig:
    min_width: float = 64.0
    scale_step: float = 1.2
    stride_cells: int = 1
    nms_iou: float = 0.3

    def to_dict(self) -> dict:
        return asdict(self)


def to_gray(image) -> Image.Image:
    return image.convert("L")


def resize(gray, size) -> Image.Image:
    return gray.resize(size, Image.BILINEAR)


def crop_patch(gray, box, p) -> Image.Image:
    x1, y1, x2, y2 = (float(v) for v in box)
    mw, mh = (x2 - x1) * p.cell / p.win_w, (y2 - y1) * p.cell / p.win_h
    region = (round(x1 - mw), round(y1 - mh), round(x2 + mw), round(y2 + mh))
    return resize(gray.crop(region), (p.win_w + 2 * p.cell, p.win_h + 2 * p.cell))


def dense_blocks(gray, p) -> np.ndarray:
    return hog(
        np.asarray(gray, dtype=np.float32) / 255.0,
        orientations=p.orientations,
        pixels_per_cell=(p.cell, p.cell),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=False,
    ).astype(np.float32, copy=False)


def window_features(patch, p) -> np.ndarray:
    expected = (p.win_w + 2 * p.cell, p.win_h + 2 * p.cell)
    if patch.size != expected:
        raise ValueError(f"patch must be {expected}, got {patch.size}; build it with crop_patch")
    bh, bw = p.win_cells_h - 1, p.win_cells_w - 1
    return dense_blocks(patch, p)[1:1 + bh, 1:1 + bw].reshape(-1)


def score_windows(blocks, coef, intercept, p, stride_cells=1) -> np.ndarray:
    bh, bw = p.win_cells_h - 1, p.win_cells_w - 1
    if blocks.shape[0] < bh or blocks.shape[1] < bw:
        return np.empty((0, 0), dtype=np.float32)
    weights = np.asarray(coef, dtype=np.float32).reshape(bh, bw, 2, 2, p.orientations)
    windows = sliding_window_view(blocks, (bh, bw, 2, 2, p.orientations))[::stride_cells, ::stride_cells]
    scores = np.tensordot(windows, weights, axes=([-5, -4, -3, -2, -1], [0, 1, 2, 3, 4]))
    return (scores.reshape(windows.shape[0], windows.shape[1]) + float(intercept)).astype(np.float32)


def iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes, scores, iou_threshold=0.3) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        best = order[0]
        keep.append(int(best))
        if len(order) == 1:
            break
        overlap = iou_matrix(boxes[best:best + 1], boxes[order[1:]])[0]
        order = order[1:][overlap <= iou_threshold]
    return np.array(keep, dtype=int)


def raw_windows(gray, coef, intercept, p, cfg, min_score):
    width, height = gray.size
    boxes, scores = [], []
    box_w = max(float(cfg.min_width), float(p.cell * 2))
    while box_w <= width and box_w * p.win_h / p.win_w <= height:
        factor = p.win_w / box_w
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        if size[0] >= p.win_w and size[1] >= p.win_h:
            level = gray if size == gray.size else resize(gray, size)
            grid = score_windows(dense_blocks(level, p), coef, intercept, p, cfg.stride_cells)
            if grid.size:
                rows, cols = np.nonzero(grid > min_score)
                x1 = cols * cfg.stride_cells * p.cell / factor
                y1 = rows * cfg.stride_cells * p.cell / factor
                boxes.append(np.stack([x1, y1, x1 + p.win_w / factor, y1 + p.win_h / factor], axis=1))
                scores.append(grid[rows, cols])
        box_w *= cfg.scale_step
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    return boxes, scores


def find_boxes(gray, coef, intercept, p, cfg, min_score, max_detections=100):
    boxes, scores = raw_windows(gray, coef, intercept, p, cfg, min_score)
    if len(boxes) == 0:
        return boxes, scores
    keep = nms(boxes, scores, cfg.nms_iou)[:max_detections]
    return boxes[keep], scores[keep]


def build_candidates(random_state=42) -> dict:
    return {
        "svm_C0.01": LinearSVC(C=0.01, max_iter=20000, random_state=random_state),
        "svm_C0.1": LinearSVC(C=0.1, max_iter=20000, random_state=random_state),
        "svm_C1": LinearSVC(C=1.0, max_iter=20000, random_state=random_state),
        "logistic_regression": LogisticRegression(C=1.0, max_iter=2000),
    }
