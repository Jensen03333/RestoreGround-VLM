"""Stream pinned annotations, sample by original image, then validate the selected JPEGs."""
import argparse
import json
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image

from .download import fetch
from .geometry import normalize
from .io import Guard, canon, event, rank, readj, rows, sha, write_rows, writej

MANIFEST = Path("data/manifests")
CONFIG = Path("configs/data.json")
COLUMNS = ["split", "image_id", "ref_id", "ann_id", "raw_image_info", "raw_anns", "sentences"]


def unpack(source, split, allowed):
    meta = json.loads(source["raw_image_info"])
    ann = json.loads(source["raw_anns"])
    image_id = source["image_id"]
    if meta["id"] != image_id or ann["image_id"] != image_id or ann["id"] != source["ann_id"]:
        raise ValueError("id_mismatch")
    if source["split"] != split:
        raise ValueError("official_split_mismatch")
    if meta["license"] not in allowed:
        raise ValueError("photo_license_filter")
    if ann.get("iscrowd", 0):
        raise ValueError("crowd")
    w, h = int(meta["width"]), int(meta["height"])
    x, y, bw, bh = ann["bbox"]
    box = [x, y, x + bw, y + bh]
    normalized = normalize(box, w, h)
    name = f"COCO_train2014_{image_id:012d}.jpg"
    if meta["file_name"] != name:
        raise ValueError("filename_mismatch")
    match = re.search(r"/(\d+)_", meta.get("flickr_url", ""))
    return dict(image_id=image_id, split=split, ref_id=source["ref_id"], ann_id=ann["id"],
                width=w, height=h, bbox_xyxy=box, bbox_1000=normalized,
                original=f"data/originals/{name}", image_license_id=meta["license"],
                license_url="https://creativecommons.org/licenses/by/2.0/",
                source_url=f"https://s3.amazonaws.com/images.cocodataset.org/train2014/{name}",
                flickr_url=f"https://www.flickr.com/photo.gne?id={match[1]}" if match else meta["flickr_url"])


def select(cfg, guard):
    db_path = Path("data/cache/candidates.sqlite")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    # The scratch index is rebuilt only when the frozen selection is absent or its inputs change.
    db.executescript("""
        DROP TABLE IF EXISTS samples;
        DROP TABLE IF EXISTS groups_seen;
        CREATE TABLE samples (split TEXT, im INTEGER, sentence TEXT, sid INTEGER PRIMARY KEY,
            box TEXT, image_order TEXT, sent_order TEXT, payload TEXT);
        CREATE TABLE groups_seen (im INTEGER PRIMARY KEY, split TEXT);
    """)
    counts = Counter()
    for split, (name, digest) in cfg["shards"].items():
        guard.check()
        url = f"https://huggingface.co/datasets/{cfg['repository']}/resolve/{cfg['revision']}/data/{name}"
        file = fetch(url, Path("data/cache") / name, digest=digest, max_bytes=60_000_000)
        parquet = pq.ParquetFile(file)
        counts[f"{split}_source_references"] = parquet.metadata.num_rows
        for batch in parquet.iter_batches(batch_size=128, columns=COLUMNS, use_threads=False):
            guard.check()
            for r in batch.to_pylist():
                try:
                    base = unpack(r, split, cfg["image_license_ids"])
                except (ValueError, KeyError, TypeError) as exc:
                    reason = str(exc)
                    counts[reason] += 1
                    if reason != "photo_license_filter":
                        event("runs/logs/data_rejections.jsonl", ref_id=r["ref_id"], reason=reason, split=split)
                    continue
                im = base["image_id"]
                found = db.execute("SELECT split FROM groups_seen WHERE im=?", (im,)).fetchone()
                if found and found[0] != split:
                    raise ValueError(f"Source image {im} appears in two official splits")
                db.execute("INSERT OR IGNORE INTO groups_seen VALUES (?,?)", (im, split))
                key = rank(cfg["seed"], "image", im)
                for sent in r["sentences"]:
                    expr = " ".join(str(sent["raw"] or "").split())
                    if not expr:
                        counts["empty_expression"] += 1
                        event("runs/logs/data_rejections.jsonl", ref_id=r["ref_id"], reason="empty_expression")
                        continue
                    sid = int(sent["sent_id"])
                    sample = dict(base, sample_id=f"g{sid}", expression=expr)
                    cursor = db.execute("INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?,?,?,?)",
                                        (split, im, expr.casefold(), sid, canon(base["bbox_1000"]),
                                         key, rank(cfg["seed"], "sentence", sid), canon(sample)))
                    counts["duplicate_sentence_id"] += int(cursor.rowcount == 0)
        db.commit()
        print(f"indexed {split}: {parquet.metadata.num_rows} source references", flush=True)
    db.execute("CREATE INDEX textkey ON samples(split,im,sentence)")
    export_dedup_audit(db)
    chosen = []
    for split, target in cfg["targets"].items():
        # Identical image/text with incompatible targets is ambiguous. Exact duplicates keep one ID.
        query = """SELECT payload, im FROM samples WHERE split=? AND sid IN (
          SELECT MIN(sid) FROM samples WHERE split=? GROUP BY im,sentence HAVING COUNT(DISTINCT box)=1)
          ORDER BY image_order,sent_order"""
        counts[f"{split}_redundant_or_ambiguous"] = db.execute("""
          SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT 1 FROM samples WHERE split=?
            GROUP BY im,sentence HAVING COUNT(DISTINCT box)=1)) FROM samples WHERE split=?""", (split, split)).fetchone()[0]
        per_image, n = Counter(), 0
        for payload, im in db.execute(query, (split, split)):
            if per_image[im] >= cfg["max_expressions_per_image"]:
                continue
            chosen.append(json.loads(payload))
            per_image[im] += 1
            n += 1
            if n == target:
                break
        counts[f"{split}_selected"] = n
    db.close()
    write_rows(MANIFEST / "selection.jsonl", chosen)
    writej(MANIFEST / "selection_stats.json", dict(config_sha256=sha(CONFIG), counts=dict(counts)))


def export_dedup_audit(db):
    query = """WITH groups AS (
        SELECT split,im,sentence,MIN(sid) AS keep,COUNT(DISTINCT box) AS boxes
        FROM samples GROUP BY split,im,sentence HAVING COUNT(*)>1
    ) SELECT s.split,s.im,s.sid,g.keep,g.boxes FROM samples s JOIN groups g
      ON (s.split=g.split AND s.im=g.im AND s.sentence=g.sentence)
      WHERE g.boxes>1 OR s.sid<>g.keep ORDER BY s.split,s.im,s.sid"""
    write_rows("runs/logs/data_dedup.jsonl",(
        dict(split=split,image_id=im,sentence_id=sid,kept_sentence_id=keep if boxes==1 else None,
             reason="duplicate_expression" if boxes==1 else "ambiguous_expression")
        for split,im,sid,keep,boxes in db.execute(query)))


def validate_image(path, w, h):
    with Image.open(path) as img:
        if img.format != "JPEG" or img.size != (w, h):
            raise ValueError(f"JPEG dimensions mismatch for {Path(path).name}")
        img.verify()
    with Image.open(path) as img:
        img.load()


def audit(items):
    images, hashes, sample_ids, texts = {}, {}, set(), set()
    for row in items:
        im, split, sid = row["image_id"], row["split"], row["sample_id"]
        if images.setdefault(im, split) != split:
            raise ValueError(f"Split leakage for image {im}")
        digest = row.get("image_sha256")
        if digest and hashes.setdefault(digest, split) != split:
            raise ValueError("Identical original bytes across splits")
        if sid in sample_ids:
            raise ValueError(f"Duplicate sample ID {sid}")
        key = (im, row["expression"].casefold())
        if key in texts:
            raise ValueError(f"Duplicate image and expression {sid}")
        sample_ids.add(sid)
        texts.add(key)
    return len(images)


def materialize(guard):
    selection = MANIFEST / "selection.jsonl"
    audit(rows(selection))
    unique = {r["image_id"]: r for r in rows(selection)}
    receipts_dir = Path("data/cache/verified")
    receipts_dir.mkdir(parents=True, exist_ok=True)

    def get(row):
        path = Path(row["original"])
        receipt = receipts_dir / f"{row['image_id']}.json"
        if receipt.exists() and path.exists():
            saved = readj(receipt)
            if sha(path) == saved["sha256"]:
                return saved["sha256"]
        with requests.Session() as session:
            fetch(row["source_url"], path, max_bytes=10_000_000, session=session)
            try:
                validate_image(path, row["width"], row["height"])
            except (OSError, ValueError) as exc:
                event("runs/logs/data_rejections.jsonl", image_id=row["image_id"], reason=type(exc).__name__)
                # Quarantine only our failed download, and retry from the canonical source once.
                path.replace(receipts_dir / (path.name + ".invalid"))
                fetch(row["source_url"], path, max_bytes=10_000_000, session=session)
                validate_image(path, row["width"], row["height"])
        digest = sha(path)
        writej(receipt, {"sha256": digest})
        return digest

    values, hashes = list(unique.values()), {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(values), 8):
            guard.check()
            batch = values[start:start + 8]
            for r, digest in zip(batch, pool.map(get, batch)):
                hashes[r["image_id"]] = digest
            if start % 80 == 0:
                print(f"verified {min(start + 8, len(values))}/{len(values)} original images", flush=True)
    def verified_rows():
        for r in rows(selection):
            yield dict(r,image_sha256=hashes[r["image_id"]])
    audit(verified_rows())
    write_rows(MANIFEST / "samples.jsonl", verified_rows())
    sample_counts=Counter(r["split"] for r in rows(selection))
    splits = {s: {"expressions": sample_counts[s],
                  "images": sum(r["split"] == s for r in values)} for s in ("train", "val", "test")}
    summary = dict(source="RefCOCOg / UMD", splits=splits, unique_images=len(values),
                   repeated_image_references=sum(sample_counts.values())-len(values),
                   unique_image_hashes=len(set(hashes.values())), cross_split_images=0, cross_split_hashes=0,
                   samples_sha256=sha(MANIFEST / "samples.jsonl"), selection=readj(MANIFEST / "selection_stats.json"))
    writej("reports/local/data.json", summary)
    event("runs/logs/progress.jsonl", stage="data", status="COMPLETED", splits=splits)
    print(canon(splits), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--audit-dedup", action="store_true", help="Export the exclusion log from the saved candidate index")
    args = parser.parse_args()
    guard = Guard("data")
    guard.check()
    if args.audit_dedup:
        db=sqlite3.connect("file:data/cache/candidates.sqlite?mode=ro",uri=True)
        try:
            export_dedup_audit(db)
        finally:
            db.close()
        return
    cfg = readj(CONFIG)
    stats = MANIFEST / "selection_stats.json"
    if not stats.exists() or not (MANIFEST / "selection.jsonl").exists() or readj(stats)["config_sha256"] != sha(CONFIG):
        select(cfg, guard)
    if not args.select_only:
        materialize(guard)


if __name__ == "__main__":
    main()
