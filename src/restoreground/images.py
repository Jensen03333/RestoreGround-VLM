"""Make paired variants once per original image. All comparisons use the same clean grid."""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .io import Guard, canon, event, now, rank, readj, rows, sha, write_rows, writej

KINDS = ("gaussian", "motion", "downsample", "jpeg")
RESTORED = {"gaussian": "nlm", "downsample": "bicubic"}
ALGORITHM = "images-v1"


def load_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def save_rgb(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    Image.fromarray(array).save(part, format="PNG", compress_level=2)
    part.replace(path)


def clean_view(array, max_side):
    h, w = array.shape[:2]
    ratio = min(1, max_side / max(w, h))
    dims = max(1, round(w * ratio)), max(1, round(h * ratio))
    return cv2.resize(array, dims, interpolation=cv2.INTER_AREA) if dims != (w, h) else array


def degrade(array, kind, value, seed):
    rng = np.random.default_rng(seed)
    h, w = array.shape[:2]
    if kind == "gaussian":
        noise = rng.normal(0, value, size=array.shape).astype(np.float32)
        return np.clip(np.rint(array.astype(np.float32) + noise), 0, 255).astype(np.uint8), {"sigma": value}, None
    if kind == "motion":
        angle = int(rng.choice([0, 45, 90, 135]))
        kernel = np.zeros((value, value), np.float32)
        c = (value - 1) // 2
        dx, dy = round(c * np.cos(np.deg2rad(angle))), round(c * np.sin(np.deg2rad(angle)))
        cv2.line(kernel, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
        kernel /= kernel.sum()
        output = cv2.filter2D(array, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        return output, {"kernel": value, "angle_degrees": angle}, None
    if kind == "downsample":
        low = cv2.resize(array, (max(1, round(w/value)), max(1, round(h/value))), interpolation=cv2.INTER_AREA)
        result = cv2.resize(low, (w, h), interpolation=cv2.INTER_NEAREST)
        return result, {"factor": value, "display_interpolation": "nearest", "lr_size": list(low.shape[1::-1])}, low
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(array, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, value])
        if not ok:
            raise RuntimeError("OpenCV JPEG encoder failed")
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), {"quality": value}, None
    raise ValueError(f"Unknown degradation {kind}")


def restore(array, kind, params, cfg, size):
    if kind == "gaussian":
        h = cfg["nlm_h_per_sigma"] * params["sigma"]
        result = cv2.fastNlMeansDenoisingColored(cv2.cvtColor(array, cv2.COLOR_RGB2BGR), None,
                   h, h, cfg["nlm_template"], cfg["nlm_search"])
        return cv2.cvtColor(result, cv2.COLOR_BGR2RGB), {"h": h, "hColor": h, "template": cfg["nlm_template"], "search": cfg["nlm_search"]}
    if kind == "downsample":
        return cv2.resize(array, size, interpolation=cv2.INTER_CUBIC), {"interpolation": "INTER_CUBIC"}
    raise ValueError(f"No paired restoration for {kind}")


def quality(ref, other):
    """Full-range RGB PSNR and mean RGB local SSIM; 11x11 Gaussian, sigma 1.5, valid border."""
    if ref.shape != other.shape or min(ref.shape[:2]) < 11:
        raise ValueError("Quality metrics require equal sizes and at least 11 pixels per side")
    a, b = ref.astype(np.float32), other.astype(np.float32)
    mse = float(np.mean((a - b) ** 2, dtype=np.float64))
    def window(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    ma, mb = window(a), window(b)
    va, vb, cov = window(a*a) - ma*ma, window(b*b) - mb*mb, window(a*b) - ma*mb
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    smap = ((2*ma*mb+c1)*(2*cov+c2)) / ((ma*ma+mb*mb+c1)*(va+vb+c2))
    return {"psnr_db": float(10*np.log10(255**2/mse)) if mse else None,
            "perfect_match": mse == 0, "ssim": float(np.mean(smap, dtype=np.float64))}


def process(row, cfg, config_hash):
    im = row["image_id"]
    folder = Path("data/views") / row["split"] / str(im)
    receipt = folder / "receipt.json"
    key = rank(ALGORITHM, config_hash, row["image_sha256"], row["split"])
    if receipt.exists():
        old = readj(receipt)
        if old["key"] == key and all(Path(a["path"]).is_file() and sha(a["path"]) == a["sha256"] for a in old["assets"]):
            return old["variants"], False
    if sha(row["original"]) != row["image_sha256"]:
        raise ValueError(f"Original image hash mismatch {im}")
    ref = clean_view(load_rgb(row["original"]), cfg["max_side"])
    size = ref.shape[1::-1]
    assets, variants = [], []
    def save(name, value):
        path = (folder / f"{name}.png").as_posix()
        save_rgb(path, value)
        assets.append({"path": path, "sha256": sha(path)})
        return path
    def record(kind, source, level, path, settings, secs, input_size, scores, seed):
        variants.append(dict(image_id=im, split=row["split"], variant=kind, source_kind=source,
             strength=level, path=path, params=settings, seed=seed, generated_utc=now(),
             input_size=list(input_size), output_size=list(size), operation_ms=secs*1000, **scores))
    clean_path = save("clean", ref)
    record("clean", "clean", "clean", clean_path, {"max_side": cfg["max_side"]}, 0,
           [row["width"], row["height"]], {}, None)
    for kind in KINDS:
        seed = int(rank(cfg["seed"], im, kind)[:16], 16)
        level = int(rank(cfg["seed"], "strength", im, kind)[:8], 16) % len(cfg["levels"])
        strength = cfg["levels"][level]
        start = time.perf_counter()
        out, params, low = degrade(ref, kind, cfg[kind][level], seed)
        secs = time.perf_counter() - start
        if low is not None:
            params["lr_path"] = save("native_lr", low)
        record(kind, kind, strength, save(kind, out), params, secs, size, quality(ref, out), seed)
        if kind in RESTORED:
            source = low if low is not None else out
            start = time.perf_counter()
            restored, settings = restore(source, kind, params, cfg, size)
            elapsed = time.perf_counter() - start
            record(RESTORED[kind], kind, strength, save(RESTORED[kind], restored), settings,
                   elapsed, source.shape[1::-1], quality(ref, restored), seed)
    writej(receipt, {"key": key, "assets": assets, "variants": variants})
    return variants, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Process one real image; reusable by the full run")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    guard = Guard("paired_images")
    config = Path("configs/images.json")
    cfg = readj(config)
    config_hash = sha(config)
    seen, counts = set(), Counter()
    manifest = Path("data/manifests/samples.jsonl")
    def output():
        for row in rows(manifest):
            if row["image_id"] in seen:
                continue
            seen.add(row["image_id"])
            guard.check()
            variants, new = process(row, cfg, config_hash)
            counts["processed" if new else "reused"] += 1
            yield from variants
            if len(seen) % 75 == 0:
                print(f"paired views ready for {len(seen)} images", flush=True)
            if args.smoke:
                break
    name = "smoke_views" if args.smoke else "views"
    write_rows(f"data/manifests/{name}.jsonl", output())
    event("runs/logs/progress.jsonl", stage=name, status="COMPLETED", **counts)
    print(canon(dict(counts)))


if __name__ == "__main__":
    main()
