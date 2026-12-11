"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    def _valid(b):
        if b is None or not isinstance(b, (list, tuple)) or len(b) != 4:
            return None
        try:
            x1, y1, x2, y2 = (float(v) for v in b)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    a, b = _valid(box_a), _valid(box_b)
    if a is None or b is None:
        return 0.0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if union <= 0:
        return 0.0
    return max(0.0, min(1.0, inter / union))


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["Box phải có đúng 4 toạ độ."]
    if any(not isinstance(coord, (int, float)) or isinstance(coord, bool)
           or (isinstance(coord, float) and not math.isfinite(coord)) for coord in box):
        return ["Toạ độ phải là số hữu hạn."]

    xmin, ymin, xmax, ymax = box
    errors = []
    if not 0 <= xmin < xmax <= 1000:
        errors.append("Cần 0 <= xmin < xmax <= 1000.")
    if not 0 <= ymin < ymax <= 1000:
        errors.append("Cần 0 <= ymin < ymax <= 1000.")
    if not errors and not BOX_AREA_MIN < box_area_ratio(box) < BOX_AREA_MAX:
        errors.append(f"Tỉ lệ diện tích phải nằm trong ({BOX_AREA_MIN}, {BOX_AREA_MAX}).")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["Prediction phải là dict."]
    errors = []
    for key in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(key), str) or not pred.get(key):
            errors.append(f"Thiếu hoặc sai kiểu trường {key} (cần str).")
    lat = pred.get("latency_ms")
    if (not isinstance(lat, (int, float)) or isinstance(lat, bool)
            or (isinstance(lat, float) and not math.isfinite(lat)) or lat <= 0):
        errors.append("latency_ms phải là số > 0.")

    abstain = pred.get("abstain")
    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")
    if not isinstance(abstain, bool):
        errors.append("abstain phải là bool.")
        return errors
    if abstain:
        if decision != "ABSTAIN":
            errors.append("abstain=true thì decision phải là ABSTAIN.")
        if reason not in ABSTAIN_REASONS:
            errors.append(f"abstain_reason phải thuộc {ABSTAIN_REASONS}.")
        if box is not None and box != []:
            errors.append("abstain=true thì box_norm1000 phải là null hoặc [].")
    else:
        if decision not in ("APPROVE", "REJECT"):
            errors.append("abstain=false thì decision phải là APPROVE hoặc REJECT.")
        if reason is not None:
            errors.append("abstain=false thì abstain_reason phải là null.")
        if box is None:
            errors.append("abstain=false thì phải có box_norm1000.")
        else:
            errors.extend(box_errors(box))
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
