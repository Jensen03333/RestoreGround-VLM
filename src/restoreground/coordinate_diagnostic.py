"""A post-hoc, fixed pixel-unit interpretation of unchanged generations, scored apart from E1–E9."""
from collections import defaultdict
import csv
import json
import statistics

from .evaluation import csv_file
from .geometry import box_ok, iou
from .io import readj, sha, writej


def pixel_score(record, gt, size):
    width,height=size
    if width<=0 or height<=0:
        raise ValueError("Invalid measured processor grid")
    box=record["alt_box"]
    if box is None:
        return record["alt_status"], None, 0.0
    if not box_ok(box,width,height):
        return "out_of_grid", None, 0.0
    normalized=[edge*1000/dim for edge,dim in zip(box,(width,height,width,height))]
    return "located", normalized, iou(normalized,gt)


def apply_diagnostic(results,samples,views,records):
    source=results/"provenance/processor-grids.json"
    if not source.is_file():
        return []
    grid=readj(source)
    cfg=readj(results/"provenance/configs/model.json")
    signature=grid["inputs"]
    if (signature["test_sha256"]!=sha("data/manifests/test.jsonl") or signature["views_sha256"]!=sha("data/manifests/views.jsonl")
            or signature["revision"]!=cfg["revision"] or signature["min_pixels"]!=cfg["min_pixels"]
            or signature["max_pixels"]!=cfg["max_pixels"]):
        raise ValueError("Processor grid measurements do not match the frozen study")
    groups=defaultdict(list)
    per=results/"metrics/coordinate_per_prediction.csv"
    temp=per.with_suffix(".updating")
    with temp.open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(("sample_id","experiment","arm","variant","grid_width","grid_height","raw_box_after_fence",
                         "normalized_if_pixel","status_if_pixel","iou_if_pixel","strict_iou","fence_only_iou"))
        for r in records:
            s=samples[r["id"]]
            g=grid["images"][str(s["image_id"])]
            if r["v"] not in g["variants"] or g["source_pixels"]!=views[s["image_id"],r["v"]]["output_size"]:
                raise ValueError("A prediction does not match its measured input shape")
            size=g["processed_pixels"]
            status,box,overlap=pixel_score(r,s["bbox_1000"],size)
            r.update(pixel_status=status,pixel_box=box,pixel_iou=overlap,grid=size)
            writer.writerow((r["id"],r["e"],r["arm"],r["v"],*size,json.dumps(r["alt_box"]),json.dumps(box),
                             status,overlap,r["iou"],r["alt_iou"]))
            for variant in ("all",r["v"]):
                groups[r["e"],variant].append(r)
    temp.replace(per)
    summary=[]
    for (exp,variant),rs in sorted(groups.items()):
        summary.append(dict(experiment=exp,variant=variant,n=len(rs),in_bounds=sum(r["pixel_box"] is not None for r in rs),
                            out_of_grid=sum(r["pixel_status"]=="out_of_grid" for r in rs),strict_miou=statistics.mean(r["iou"] for r in rs),
                            fence_only_miou=statistics.mean(r["alt_iou"] for r in rs),pixel_miou=statistics.mean(r["pixel_iou"] for r in rs),
                            pixel_iou_at_50=sum(r["pixel_iou"]>=.5 for r in rs)/len(rs)))
    csv_file(results/"metrics/coordinate_sensitivity.csv",summary)
    writej(results/"metrics/coordinate_sensitivity.json",summary)
    return summary
