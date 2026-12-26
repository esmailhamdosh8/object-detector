
from __future__ import annotations

import io
import math
import os
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .model import HogParams, ScanConfig, find_boxes, resize, to_gray



class ObjectDetector:
    LABEL = "car"
    MAX_BYTES = 15 * 1024 * 1024
    MAX_PIXELS = 25_000_000
    MAX_SIDE = 1280
    MAX_DETECTIONS = 100
    def __init__(self, model, params, scan, threshold, info=None):
        self._model = model
        self.params = params
        self.scan = scan
        self.threshold = float(threshold)
        self.info = info or {}
        self._coef = np.asarray(model.coef_, dtype=np.float32).ravel()
        self._intercept = float(np.ravel(model.intercept_)[0])
        if self._coef.size != params.n_features:
            raise ValueError("model and HOG settings do not match")

    @classmethod
    def load(cls, path=None) -> "ObjectDetector":
        model_path = Path(path)
        if not model_path.is_file():
            raise FileNotFoundError(f"No trained model at {model_path}.\n Train one first: python -m objectdetector.train")

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError(f"{model_path} is not an objectdetector model file")

        info = {
            "model_name": bundle.get("model_name"),
            "metrics": bundle.get("metrics"),
        }
        return cls(bundle["model"], HogParams(**bundle["hog"]), ScanConfig(**bundle["scan"]),
                   threshold=bundle["threshold"], info=info)

    def detect(self, image, threshold=None, max_detections=100) -> dict:
        t = self.threshold if threshold is None else self._validate_threshold(threshold)
        if not isinstance(max_detections, int) or isinstance(max_detections, bool) \
                or not 1 <= max_detections <= self.MAX_DETECTIONS:
            raise ValueError(f"max_detections must be an integer from 1 to {self.MAX_DETECTIONS}")
        img = self._to_image(image)
        width, height = img.size
        scale = min(1.0, self.MAX_SIDE / max(width, height))
        work = img if scale == 1.0 else resize(img, (max(1, round(width * scale)), max(1, round(height * scale))))
        boxes, scores = find_boxes(to_gray(work), self._coef, self._intercept, self.params, self.scan,
                                   min_score=t, max_detections=max_detections)
        boxes = boxes / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
        detections = []
        for b, s in zip(boxes, scores):
            detections.append({
                "label": self.LABEL,
                "score": round(float(s), 4),
                "box": {"x1": round(float(b[0]), 1), "y1": round(float(b[1]), 1),
                        "x2": round(float(b[2]), 1), "y2": round(float(b[3]), 1)},
            })
        return {"image": {"width": width, "height": height}, "threshold": t, "detections": detections}

    def annotate(self, image, result=None, **detect_kwargs) -> bytes:
        img = self._to_image(image)
        result = result if result is not None else self.detect(img, **detect_kwargs)
        draw = ImageDraw.Draw(img)
        line = max(2, round(max(img.size) / 300))
        for d in result["detections"]:
            b = d["box"]
            draw.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=(255, 64, 0), width=line)
            draw.text((b["x1"] + line + 1, b["y1"] + line + 1), f"{d['label']} {d['score']:.1f}",
                      fill=(255, 255, 255))
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()

    def _to_image(self, image) -> Image.Image:
        try:
            if isinstance(image, Image.Image):
                img = image
            elif isinstance(image, np.ndarray):
                if image.dtype != np.uint8 or image.ndim not in (2, 3) or (
                        image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
                    raise ValueError("array input must be uint8 with shape HxW, HxWx3 or HxWx4")
                img = Image.fromarray(image[..., 0] if image.ndim == 3 and image.shape[2] == 1 else image)
            elif isinstance(image, (bytes, bytearray, memoryview)):
                if len(image) == 0:
                    raise ValueError("image is empty")
                if len(image) > self.MAX_BYTES:
                    raise ValueError(f"image file is larger than {self.MAX_BYTES // (1024 * 1024)} MB")
                img = Image.open(io.BytesIO(bytes(image)))
            elif isinstance(image, (str, os.PathLike)):
                path = Path(image)
                if not path.is_file():
                    raise ValueError(f"no such image file: {path}")
                if path.stat().st_size > self.MAX_BYTES:
                    raise ValueError(f"image file is larger than {self.MAX_BYTES // (1024 * 1024)} MB")
                img = Image.open(path)
            else:
                raise ValueError("image must be a path, bytes, a PIL image or a uint8 numpy array")
            if img.width * img.height > self.MAX_PIXELS:
                raise ValueError(f"image has more than {self.MAX_PIXELS:,} pixels")
            if img.width < 1 or img.height < 1:
                raise ValueError("image is empty")
            return ImageOps.exif_transpose(img).convert("RGB")
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"could not read the image ({type(error).__name__})") from error

    @staticmethod
    def _validate_threshold(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("threshold must be a finite number")
        return float(value)
