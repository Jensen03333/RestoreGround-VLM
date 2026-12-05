"""Score the frozen test grid with all positive targets in the denominator."""
import csv
import io
import json
import math
import sqlite3
import statistics as stat
from collections import Counter, defaultdict
from pathlib import Path

from .geometry import area, center_error, iou, parse
from .inference import experiment_tasks, run_signature
from .io import Guard, readj, rows, write, writej
from .recipes import ROOT, view_index


def csv_file(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for r in records for k in r))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    write(path,stream.getvalue())


def score(raw, gt):
    try:
        obj = parse(raw)
        status, box = obj["status"], obj["bbox_1000"]
    except (ValueError, TypeError, RecursionError):
        status, box = "invalid", None
    overlap = iou(box,gt["bbox_1000"])
    return {"status":status,"valid":int(status!="invalid"),"iou":overlap,"hit50":int(overlap>=0.5),
            "center_error":center_error(box,gt["bbox_1000"],gt["width"],gt["height"]) if box else None,
            "predicted_box":box}


def summarize(items):
    statuses = Counter(r["status"] for r in items)
    centers = [r["center_error"] for r in items if r["center_error"] is not None]
    delays = sorted(r["latency_s"] for r in items)
    return dict(n=len(items),miou=stat.mean(r["iou"] for r in items),iou_at_50=stat.mean(r["hit50"] for r in items),
                format_validity=stat.mean(r["valid"] for r in items),
                mean_center_error=stat.mean(centers) if centers else None,center_n=len(centers),
                invalid=statuses["invalid"],not_found=statuses["not_found"],uncertain=statuses["uncertain"],
                mean_latency_s=stat.mean(delays),median_latency_s=stat.median(delays),
                p95_latency_s=delays[math.ceil(.95*len(delays))-1])


def experiment_result(items, expected):
    if not items:
        return dict(status="NOT_RUN",predictions=0,expected=expected,miou=None)
    if len(items)!=expected:
        return dict(status="BLOCKED",reason="incomplete fixed test grid",predictions=len(items),expected=expected,miou=None)
    return dict(status="COMPLETED",predictions=len(items),expected=expected,**summarize(items))


def committed(folder):
    dbfile = folder/"predictions.sqlite"
    if dbfile.exists():
        db = sqlite3.connect(dbfile.resolve().as_uri()+"?mode=ro",uri=True)
        try:
            for record, in db.execute("SELECT payload FROM predictions"):
                yield json.loads(record)
        finally:
            db.close()
    elif (folder/"predictions.jsonl").exists():
        yield from rows(folder/"predictions.jsonl")


def area_bins(r,view):
    frac = area(r["bbox_xyxy"])/(r["width"]*r["height"])
    pixels = frac*math.prod(view["output_size"])
    return ("<1%" if frac<.01 else "1-10%" if frac<.1 else ">=10%",
            "<32px" if pixels<32**2 else "32-96px" if pixels<96**2 else ">=96px")


def evaluate():
    Guard("fixed_test_evaluation").check()
    matrix = readj("configs/experiments.json")
    samples = list(rows(ROOT/"test.jsonl"))
    index = view_index()
    scored, expected = defaultdict(list),Counter()
    dest = Path("reports/cloud")
    dest.mkdir(parents=True, exist_ok=True)
    for arm in ("base","clean","mixed"):
        wanted = {}
        for exp,r,v in experiment_tasks(arm,"test",samples,index,matrix):
            wanted[exp,r["sample_id"],v["variant"]] = r,v
            expected[exp] += 1
        signature = None
        for p in committed(Path("runs/inference")/arm/"test"):
            key = p["experiment"],p["sample_id"],p["variant"]
            if key not in wanted or p["split"]!="test" or p["model_arm"]!=arm:
                raise ValueError(f"Duplicate or unexpected prediction {key}")
            if signature is None:
                signature=run_signature(arm,"test",p["adapter_sha256"])
            if p["signature"]!=signature:
                raise ValueError("Prediction provenance differs from the current code, manifests or arm")
            gt,v = wanted.pop(key)
            if gt["image_id"]!=p["image_id"] or p["strength"]!=v["strength"]:
                raise ValueError("Prediction/image metadata mismatch")
            size,px = area_bins(gt,v)
            scored[p["experiment"]].append(dict(p,**score(p["raw"],gt),area_bin=size,pixel_bin=px,
                path=v["path"],expression=gt["expression"],gt=gt["bbox_1000"],psnr_db=v.get("psnr_db"),ssim=v.get("ssim")))
    table = {k:experiment_result(scored[k],expected[k]) for k in matrix}
    writej(dest/"experiments.json",table)
    csv_file(dest/"experiments.csv",[dict(experiment=k,**v) for k,v in table.items()])
    groups = defaultdict(list)
    complete = []
    for exp,items in scored.items():
        if table[exp]["status"]!="COMPLETED":
            continue
        for r in items:
            complete.append(r)
            for field in ("variant","strength","area_bin","pixel_bin"):
                groups[exp,field,r[field]].append(r)
            groups[exp,"variant/strength",r["variant"]+"/"+r["strength"]].append(r)
    if complete:
        csv_file(dest/"breakdowns.csv",[dict(experiment=k[0],group=k[1],value=k[2],**summarize(v)) for k,v in sorted(groups.items())])
        from .figures import grounding_figures
        grounding_figures(dest,complete,table)
    lines=["# 固定测试集实验","", "|实验|模型|输入|状态|预测 / 应有|mIoU|IoU@0.5|格式合法率|",
           "|---|---|---|---|---:|---:|---:|---:|"]
    for k,(arm,vs) in matrix.items():
        row=table[k]
        scores=[f"{row[t]:.4f}" if row.get(t) is not None else "—" for t in ("miou","iou_at_50","format_validity")]
        lines.append("|"+"|".join([k,arm,", ".join(vs),row["status"],f"{row['predictions']} / {row['expected']}",*scores])+"|")
    write(dest/"experiment_table.md","\n".join(lines)+"\n")
    print({k:v["status"] for k,v in table.items()})
    return table


if __name__=="__main__":
    evaluate()
