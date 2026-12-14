"""Chinese/English typography OCR reward scorer (1 - Normalized Edit Distance)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from ecom_render.data.schema import TextBoxSpec


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(pred: str, target: str) -> float:
    pred_clean = "".join(pred.split())
    target_clean = "".join(target.split())
    if not target_clean:
        return 1.0 if not pred_clean else 0.0
    dist = _levenshtein(pred_clean, target_clean)
    return max(0.0, 1.0 - dist / max(len(pred_clean), len(target_clean)))


class OCRRewardScorer:
    """Evaluates per-box Chinese/English typography accuracy for GRPO and self-healing QC."""

    def __init__(self, backend: str = "rapidocr") -> None:
        self.backend = backend
        self._engine = None
        if backend == "rapidocr":
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
            except ImportError:
                self._engine = None
        elif backend == "paddleocr":
            try:
                from paddleocr import PaddleOCR

                self._engine = PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)
            except ImportError:
                self._engine = None

    def recognize_crop(self, crop: Image.Image) -> str:
        if self._engine is None:
            return ""
        arr = np.array(crop.convert("RGB"))
        if self.backend == "rapidocr":
            res, _ = self._engine(arr)
            if not res:
                return ""
            return "".join(item[1] for item in res)
        if self.backend == "paddleocr":
            res = self._engine.ocr(arr, cls=False)
            if not res or not res[0]:
                return ""
            return "".join(line[1][0] for line in res[0])
        return ""

    def score(
        self,
        image: Image.Image,
        text_boxes: List[TextBoxSpec],
        override_preds: Dict[str, str] | None = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Return (mean_ned_similarity, per_box_scores)."""
        if not text_boxes:
            return 1.0, {}
        w, h = image.size
        per_box: Dict[str, float] = {}
        for tb in text_boxes:
            if override_preds is not None and tb.box_id in override_preds:
                pred_text = override_preds[tb.box_id]
            else:
                x1, y1 = int(tb.bbox[0] * w), int(tb.bbox[1] * h)
                x2, y2 = int(tb.bbox[2] * w), int(tb.bbox[3] * h)
                crop = image.crop((max(0, x1), max(0, y1), min(w, max(x1 + 2, x2)), min(h, max(y1 + 2, y2))))
                pred_text = self.recognize_crop(crop)
            per_box[tb.box_id] = normalized_edit_similarity(pred_text, tb.text)
        mean_score = float(np.mean(list(per_box.values())))
        return mean_score, per_box
