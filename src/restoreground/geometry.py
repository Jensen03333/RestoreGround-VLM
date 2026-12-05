"""Boxes use continuous XYXY edges. The model contract uses integer per-mille units."""
import json
import math


def box_ok(box, width, height):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def normalize(box, w, h):
    if not box_ok(box, w, h):
        raise ValueError("Invalid source box or dimensions")
    result = [round(v * 1000 / dim) for v, dim in zip(box, (w, h, w, h))]
    if not box_ok(result, 1000, 1000):
        raise ValueError("Box collapses at 1000-unit precision")
    return result


def denormalize(box, w, h):
    if w <= 0 or h <= 0 or not box_ok(box, 1000, 1000):
        raise ValueError("Invalid normalized box or dimensions")
    return [v * dim / 1000 for v, dim in zip(box, (w, h, w, h))]


def unique_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON key")
        obj[k] = v
    return obj


def parse(text):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")
    obj = json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)
    if not isinstance(obj, dict) or set(obj) - {"target", "bbox_1000", "status", "evidence"}:
        raise ValueError("Expected a single grounding JSON object")
    if not {"target", "bbox_1000", "status"} <= set(obj):
        raise ValueError("Missing grounding fields")
    if not isinstance(obj["target"], str) or not obj["target"].strip():
        raise ValueError("Target must be nonempty text")
    if "evidence" in obj and not isinstance(obj["evidence"], str):
        raise ValueError("Evidence must be text")
    status, box = obj["status"], obj["bbox_1000"]
    if status == "located":
        if not box_ok(box, 1000, 1000) or any(type(v) is not int for v in box):
            raise ValueError("Invalid 0–1000 integer XYXY box")
    elif status not in ("not_found", "uncertain") or box is not None:
        raise ValueError("Abstention requires a null box")
    return obj


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    if a is None or b is None:
        return 0.0
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / (area(a) + area(b) - inter)


def center_error(a, b, w, h):
    x = (a[0] + a[2] - b[0] - b[2]) * w / 2000
    y = (a[1] + a[3] - b[1] - b[3]) * h / 2000
    return math.hypot(x, y) / math.hypot(w, h)
