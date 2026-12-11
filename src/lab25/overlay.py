"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = box
    return [round(xmin * img_w / 1000), round(ymin * img_h / 1000),
            round(xmax * img_w / 1000), round(ymax * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    width, height = image.size
    stroke = max(3, round(min(width, height) / 160))
    font = ImageFont.load_default(size=max(12, stroke * 3))
    draw = ImageDraw.Draw(image)
    labels = []
    for box, color, label, line_width in (
        (gold_box, GOLD_COLOR, "GOLD", 2 * stroke),
        (pred_box, PRED_COLOR, "PRED", stroke),
    ):
        if box is None or len(box) == 0:
            continue
        xmin, ymin, xmax, ymax = norm1000_to_pixels(box, width, height)
        # The normalized upper edges can land one pixel beyond Pillow's drawable area.
        bounds = (min(xmin, width - 1), min(ymin, height - 1),
                  min(xmax, width - 1), min(ymax, height - 1))
        # Keep a strip of green visible when the two outlines coincide.
        draw.rectangle(bounds, outline=color, width=line_width)
        label_y = ymin - font.size - 2 if label == "GOLD" else ymax + 2
        labels.append((xmin, label_y, label, color))

    caption_bottom = 0
    if caption:
        _, _, right, bottom = draw.textbbox((4, 4), caption, font=font, anchor="lt")
        caption_bottom = bottom + 4
        draw.rectangle((0, 0, right + 4, caption_bottom), fill="black")
        draw.text((4, 4), caption, fill="white", font=font, anchor="lt")

    for x, y, label, color in labels:
        _, _, label_width, label_height = draw.textbbox((0, 0), label, font=font, anchor="lt")
        x = max(1, min(x, width - label_width - 2))
        y = min(max(caption_bottom + 2, y), max(1, height - label_height - 2))
        draw.text((x, y), label, fill=color, font=font, anchor="lt", stroke_width=2, stroke_fill="black")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path
