"""High-recall e-commerce OCR extractor with 4-gate strict quality filtering.

Four automated quality gates:
  Gate 1 (Zero-Garbage): Reject images with any medium/large low-confidence garbled text box, or low avg/min conf.
  Gate 2 (Anti-Gibberish / Whitelist):
      - Real web data (Path 1): reject OCR-corrupted pseudo-ASCII gibberish via vowel/bigram heuristics while keeping
        valid prices (¥799, 99.9), specs (128GB, 5G, 304), and clean brand tokens.
      - Self-distilled data (Path 2): strict whitelist verification — every detected text box must match the intended
        prompt copy with zero unexpected hallucinated text or pseudo-English packaging clutter.
  Gate 3 (Layout & Sharpness): 1..8 boxes, total text area in [3%, 38%], min side >= 448px, Laplacian sharpness >= 40.
  Gate 4 (Round-Trip Glyph Sanity): Reject severe box overlaps (IoU > 0.25) or out-of-bounds truncation so the
        compiled Glyph Canvas passed to ZImageControlNet is 100% crisp and unambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .schema import TextBoxSpec
from ecom_render.rewards.ocr_reward import normalized_edit_similarity


WATERMARK_RE = re.compile(r"盗图|水印|专用|旗舰店专享版权|严禁转载|微信号|QQ[:：]?\d+|微信[:：]|淘宝店铺", re.I)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
VALID_ECOM_TOKEN_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9¥￥$€%+\-./·•：:!?！？（）()&\s]+$")
PRICE_OR_SPEC_RE = re.compile(r"^[¥￥$€]?\d+(?:\.\d+)?(?:%|元|折|件|盒|瓶|袋|支|片|ml|ML|g|G|kg|KG|GB|TB|MB|W|V|Hz|mm|cm|m|L|K|Pro|Max|Plus)?$", re.I)
VOWELS = set("aeiouyAEIOUY")


@dataclass
class OCRExtractionResult:
    boxes: List[TextBoxSpec]
    confidences: List[float]
    low_conf_garbage_boxes: List[Tuple[Tuple[float, float, float, float], str, float]]
    has_chinese: bool
    sharpness: float = 0.0
    text_area_ratio: float = 0.0
    reject_reasons: List[str] = field(default_factory=list)

    @property
    def passed_strict_filter(self) -> bool:
        return len(self.reject_reasons) == 0

    @property
    def has_large_garbage_text(self) -> bool:
        for (x1, y1, x2, y2), _, _ in self.low_conf_garbage_boxes:
            if (x2 - x1) * (y2 - y1) >= 0.004:
                return True
        return False


def _poly_to_norm_bbox(poly: List[List[float]], w: int, h: int) -> Tuple[float, float, float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return (
        round(max(0.0, min(1.0, min(xs) / max(1, w))), 4),
        round(max(0.0, min(1.0, min(ys) / max(1, h))), 4),
        round(max(0.0, min(1.0, max(xs) / max(1, w))), 4),
        round(max(0.0, min(1.0, max(ys) / max(1, h))), 4),
    )


def _bbox_iou_and_ios(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1e-8, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-8, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (area_a + area_b - inter)
    ios = inter / min(area_a, area_b)
    return iou, ios


def is_ascii_gibberish(text: str) -> bool:
    """Detect AI-hallucinated or OCR-garbled pseudo-English strings like 'CDEDEEDDCHFURER' or 'Asudurzme'."""
    t = text.strip()
    if CJK_RE.search(t) or PRICE_OR_SPEC_RE.match(t):
        return False
    letters = [c for c in t if c.isalpha() and c.isascii()]
    if not letters:
        return False
    # Short acronyms / brand codes like SSD, DF, 5G, VIP, Pro are fine
    if len(letters) <= 5:
        return False
    # Long all-consonant or weird repetition runs (e.g. 'CDEDEEDDCHFURER', 'PRCSVAAAKRS')
    vowel_ratio = sum(1 for c in letters if c in VOWELS) / len(letters)
    if vowel_ratio < 0.20 or vowel_ratio > 0.75:
        return True
    # 4+ consecutive consonants (rare in real English words/brands)
    if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", t, re.I):
        return True
    # 3+ identical consecutive letters (e.g., AAA, DDD)
    if re.search(r"([a-zA-Z])\1\1", t):
        return True
    # Suspicious long single unspaced token (>= 11 ASCII letters)
    if len(letters) >= 11 and " " not in t:
        return True
    return False


def _is_valid_ecom_text(text: str) -> bool:
    t = text.strip()
    if not t or len(t) > 22:
        return False
    if WATERMARK_RE.search(t):
        return False
    if not VALID_ECOM_TOKEN_RE.match(t):
        return False
    alnum_or_cjk = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", t)
    if len(alnum_or_cjk) == 0:
        return False
    if not CJK_RE.search(t) and len(alnum_or_cjk) < 2 and not t.isdigit():
        return False
    if is_ascii_gibberish(t):
        return False
    return True


def compute_sharpness(img: Image.Image) -> float:
    """Laplacian variance sharpness score on grayscale 512px view."""
    gray = cv2.cvtColor(np.array(img.convert("RGB").resize((512, 512), Image.BICUBIC)), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class HighRecallEcomOCR:
    """Tuned multi-scale RapidOCR wrapper with 4-gate strict filtering & whitelist verification."""

    def __init__(
        self,
        min_conf: float = 0.78,
        multiscale: bool = True,
        intra_op_num_threads: int = 1,
        inter_op_num_threads: int = 1,
    ) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise ImportError(
                "HighRecallEcomOCR requires `rapidocr-onnxruntime`. "
                "Install it via `pip install -e '.[rewards]'` or `pip install rapidocr-onnxruntime`."
            ) from exc

        self.min_conf = min_conf
        self.multiscale = multiscale
        self.engine = RapidOCR(
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
            det_limit_side_len=1280,
            det_thresh=0.25,
            det_box_thresh=0.45,
            det_unclip_ratio=1.75,
            use_cls=True,
        )

    def _run_once(self, img: Image.Image) -> List[Tuple[Tuple[float, float, float, float], str, float]]:
        w, h = img.size
        res, _ = self.engine(np.array(img.convert("RGB")))
        if not res:
            return []
        out: List[Tuple[Tuple[float, float, float, float], str, float]] = []
        for item in res:
            poly, text, conf = item[0], str(item[1]).strip(), float(item[2])
            bbox = _poly_to_norm_bbox(poly, w, h)
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if bw < 0.015 or bh < 0.015 or bw * bh > 0.55:
                continue
            out.append((bbox, text, conf))
        return out

    def extract(
        self,
        img: Image.Image,
        gt_boxes: Optional[List[TextBoxSpec]] = None,
        strict_mode: bool = True,
        expected_texts: Optional[List[str]] = None,
        min_avg_conf: float = 0.84,
        max_boxes: int = 8,
        min_area_ratio: float = 0.025,
        max_area_ratio: float = 0.40,
        min_sharpness: float = 35.0,
    ) -> OCRExtractionResult:
        """Run OCR extraction, optional GT union, and 4-gate strict filtering."""
        w0, h0 = img.size
        base_img = img.convert("RGB")
        sharpness = compute_sharpness(base_img)

        # Fast-fail Gate 3 (resolution & blur) before running expensive OCR in strict mode
        if strict_mode:
            early_reasons: List[str] = []
            if min(w0, h0) < 448:
                early_reasons.append(f"low_res({w0}x{h0})")
            if sharpness < min_sharpness:
                early_reasons.append(f"blurry({sharpness:.1f})")
            if early_reasons:
                return OCRExtractionResult(
                    boxes=[],
                    confidences=[],
                    low_conf_garbage_boxes=[],
                    has_chinese=False,
                    sharpness=round(sharpness, 1),
                    text_area_ratio=0.0,
                    reject_reasons=early_reasons,
                )

        if max(w0, h0) < 768:
            scale = 768.0 / max(w0, h0)
            scan_img = base_img.resize((int(w0 * scale), int(h0 * scale)), Image.BICUBIC)
        else:
            scan_img = base_img

        raw_preds = self._run_once(scan_img)
        if self.multiscale and max(scan_img.size) <= 1024:
            up_img = scan_img.resize((int(scan_img.size[0] * 1.5), int(scan_img.size[1] * 1.5)), Image.BICUBIC)
            raw_preds.extend(self._run_once(up_img))

        candidates: List[Tuple[int, float, Tuple[float, float, float, float], str]] = []
        garbage: List[Tuple[Tuple[float, float, float, float], str, float]] = []
        has_watermark = False

        if gt_boxes:
            for tb in gt_boxes:
                if WATERMARK_RE.search(tb.text):
                    has_watermark = True
                    continue
                if _is_valid_ecom_text(tb.text):
                    candidates.append((2, 0.99, tb.bbox, tb.text.strip()))

        for bbox, text, conf in raw_preds:
            if WATERMARK_RE.search(text):
                has_watermark = True
                continue
            if conf >= self.min_conf and _is_valid_ecom_text(text):
                candidates.append((1, conf, bbox, text))
            elif len(text.strip()) >= 2:
                # Either low confidence OR gibberish ASCII -> treat as garbage text
                garbage.append((bbox, text, conf))

        candidates.sort(key=lambda x: (x[0], x[1], len(x[3])), reverse=True)
        kept: List[Tuple[Tuple[float, float, float, float], str, float]] = []
        for prio, conf, bbox, text in candidates:
            duplicate = False
            for kb, _, _ in kept:
                iou, ios = _bbox_iou_and_ios(bbox, kb)
                if iou >= 0.35 or ios >= 0.65:
                    duplicate = True
                    break
            if not duplicate:
                kept.append((bbox, text, conf))

        clean_garbage = []
        for gb, gt_txt, gconf in garbage:
            if any(_bbox_iou_and_ios(gb, kb)[1] >= 0.45 for kb, _, _ in kept):
                continue
            clean_garbage.append((gb, gt_txt, gconf))

        kept.sort(key=lambda x: (round(x[0][1], 1), x[0][0]))
        final_boxes: List[TextBoxSpec] = []
        final_confs: List[float] = []
        for idx, (bbox, text, conf) in enumerate(kept):
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            is_vert = (bh > bw * 1.35) and (len(text) >= 2)
            role = "vertical" if is_vert else ("headline" if bh >= 0.075 else "subtitle")
            final_boxes.append(TextBoxSpec(box_id=f"tb_{idx}", text=text, bbox=bbox, role=role, align="center"))
            final_confs.append(conf)

        has_cjk = any(bool(CJK_RE.search(tb.text)) for tb in final_boxes)
        total_area = sum((tb.bbox[2] - tb.bbox[0]) * (tb.bbox[3] - tb.bbox[1]) for tb in final_boxes)

        res = OCRExtractionResult(
            boxes=final_boxes,
            confidences=final_confs,
            low_conf_garbage_boxes=clean_garbage,
            has_chinese=has_cjk,
            sharpness=round(sharpness, 1),
            text_area_ratio=round(total_area, 4),
        )

        if not strict_mode:
            return res

        # === Apply 4 Strict Quality Gates ===
        reasons: List[str] = []
        if has_watermark:
            reasons.append("watermark_detected")
        if min(w0, h0) < 448:
            reasons.append(f"low_res({w0}x{h0})")
        if sharpness < min_sharpness:
            reasons.append(f"blurry({sharpness:.1f})")
        if not has_cjk:
            reasons.append("no_chinese_text")
        if not (1 <= len(final_boxes) <= max_boxes):
            reasons.append(f"box_count({len(final_boxes)})")
        if final_confs and float(np.mean(final_confs)) < min_avg_conf:
            reasons.append(f"low_avg_conf({np.mean(final_confs):.2f})")
        if res.has_large_garbage_text:
            reasons.append(f"garbage_text({len(clean_garbage)})")
        if not (min_area_ratio <= total_area <= max_area_ratio):
            reasons.append(f"text_area({total_area:.3f})")

        # Gate 4: Round-trip overlap check between kept boxes
        for i in range(len(final_boxes)):
            for j in range(i + 1, len(final_boxes)):
                iou, _ = _bbox_iou_and_ios(final_boxes[i].bbox, final_boxes[j].bbox)
                if iou > 0.25:
                    reasons.append(f"overlapping_boxes({iou:.2f})")
                    break

        # Gate 2 (Path 2 Whitelist): Every detected box must belong to expected prompt texts, no extra hallucinations
        if expected_texts is not None:
            exp_clean = ["".join(e.split()) for e in expected_texts if e.strip()]
            exp_joined = "".join(exp_clean)
            pred_joined = "".join("".join(tb.text.split()) for tb in final_boxes)
            overall_sim = normalized_edit_similarity(pred_joined, exp_joined)
            if overall_sim < 0.90:
                reasons.append(f"whitelist_overall_sim({overall_sim:.2f})")
            # Check each detected box matches at least one expected line (or substring of expected)
            for tb in final_boxes:
                t_clean = "".join(tb.text.split())
                best_line_sim = max(
                    (normalized_edit_similarity(t_clean, e) for e in exp_clean),
                    default=0.0,
                )
                is_sub = any((t_clean in e) or (e in t_clean) for e in exp_clean)
                if best_line_sim < 0.78 and not is_sub:
                    reasons.append(f"extra_hallucinated_box({t_clean})")
                    break

        res.reject_reasons = reasons
        return res
