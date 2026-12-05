"""Measure the real Qwen image processor grid for each frozen test input without loading the VLM."""
import argparse
import importlib.metadata
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))
from restoreground.io import readj,rows,sha,writej


def measure(model_dir, destination):
    from PIL import Image
    from transformers import AutoProcessor
    cfg=readj("configs/model.json")
    views_file=Path("data/manifests/views.jsonl")
    manifest=Path("data/manifests/test.jsonl")
    stamp=dict(revision=cfg["revision"],preprocessor_sha256=sha(model_dir/"preprocessor_config.json"),
               views_sha256=sha(views_file),test_sha256=sha(manifest),transformers=importlib.metadata.version("transformers"),
               min_pixels=cfg["min_pixels"],max_pixels=cfg["max_pixels"])
    if destination.is_file():
        saved=readj(destination)
        if saved["inputs"]!=stamp:
            raise ValueError("Existing measured processor grid belongs to different inputs")
        print(f"Reusing {saved['view_count']} verified input grids")
        return
    processor=AutoProcessor.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False,use_fast=False,
                                            min_pixels=cfg["min_pixels"],max_pixels=cfg["max_pixels"]).image_processor
    patch_size=int(processor.patch_size)
    ids={r["image_id"] for r in rows(manifest)}
    grids={}
    count=0
    for v in rows(views_file):
        if v["split"]!="test" or v["image_id"] not in ids:
            continue
        with Image.open(v["path"]) as original:
            if list(original.size)!=v["output_size"]:
                raise ValueError(f"Unexpected test input dimensions: {v['path']}")
            rgb=original.convert("RGB")
            try:
                prepared=processor(images=[rgb],return_tensors="np")
            finally:
                rgb.close()
        time_axis,h,w=map(int,prepared["image_grid_thw"][0])
        if time_axis!=1 or h<=0 or w<=0:
            raise ValueError("Expected one spatial image grid")
        key=str(v["image_id"])
        record=grids.setdefault(key,{"source_pixels":v["output_size"],"processed_pixels":[w*patch_size,h*patch_size],"variants":[]})
        if (record["source_pixels"]!=v["output_size"] or record["processed_pixels"]!=[w*patch_size,h*patch_size]
                or v["variant"] in record["variants"]):
            raise ValueError("The per-photo inputs do not share the same processor grid")
        record["variants"].append(v["variant"])
        count+=1
    variants={"clean","gaussian","motion","jpeg","downsample","nlm","bicubic"}
    if set(map(int,grids))!=ids or any(set(v["variants"])!=variants for v in grids.values()):
        raise ValueError("Incomplete measurements for frozen test inputs")
    writej(destination,dict(inputs=stamp,processor=type(processor).__name__,spatial_patch_size=patch_size,
                            view_count=count,images=grids))
    print(f"Measured {count} genuine model-input grids across {len(grids)} test photographs")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir",type=Path,default=Path("weights/qwen"))
    ap.add_argument("--output",type=Path,default=Path("runs/cloud/processor-grids.json"))
    args=ap.parse_args()
    measure(args.model_dir,args.output)
