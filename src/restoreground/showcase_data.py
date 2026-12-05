"""Join genuine exported generations to frozen images and ground truth. No model is loaded."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import statistics

from .evaluation import area_bins, csv_file, score
from .inference import run_signature
from .io import readj, rows, sha, writej
from .recipes import view_index

ARMS=("base","clean","mixed")
VIEWS=("clean","gaussian","motion","downsample","jpeg","nlm","bicubic")
DEGRADATIONS=("gaussian","motion","downsample","jpeg")
RESTORES={"gaussian":"nlm","downsample":"bicubic"}
LABEL={"clean":"干净输入","gaussian":"高斯噪声","motion":"运动模糊","downsample":"降采样","jpeg":"JPEG 压缩",
       "nlm":"NLM 去噪","bicubic":"双三次超分"}


def remove_single_json_fence(text):
    lines=text.strip().splitlines()
    fence=chr(96)*3
    if (len(lines)>=3 and lines[0].casefold() in {fence,fence+"json"} and lines[-1]==fence
            and not any(line.lstrip().startswith(fence) for line in lines[1:-1])):
        return "\n".join(lines[1:-1]),True
    return text,False


def score_record(p, gt, view):
    strict=score(p["raw"],gt)
    inner,wrapped=remove_single_json_fence(p["raw"])
    relaxed=score(inner,gt) if wrapped else strict
    return dict(id=p["sample_id"],arm=p["model_arm"],e=p["experiment"],v=p["variant"],strength=p["strength"],
                latency=p["latency_s"],raw=p["raw"],iou=strict["iou"],box=strict["predicted_box"],status=strict["status"],
                center=strict["center_error"],wrapped=wrapped,alt_iou=relaxed["iou"],alt_box=relaxed["predicted_box"],
                alt_status=relaxed["status"],alt_center=relaxed["center_error"],area_bin=area_bins(gt,view)[0])


def summarize_policy(records):
    n=len(records)
    return dict(n=n,strict_miou=statistics.mean(r["iou"] for r in records),
                strict_iou_at_50=sum(r["iou"]>=.5 for r in records)/n,
                strict_validity=sum(r["status"]!="invalid" for r in records)/n,
                single_fenced=sum(r["wrapped"] for r in records),
                valid_after_unwrap=sum(r["status"]=="invalid" and r["alt_status"]!="invalid" for r in records),
                fence_miou=statistics.mean(r["alt_iou"] for r in records),
                fence_iou_at_50=sum(r["alt_iou"]>=.5 for r in records)/n,
                fence_validity=sum(r["alt_status"]!="invalid" for r in records)/n)


def analyze(results):
    gt={r["sample_id"]:r for r in rows("data/manifests/test.jsonl")}
    views=view_index()
    matrix=readj("configs/experiments.json")
    measured=readj(results/"metrics/experiments.json")
    collected=[]
    grouped=defaultdict(list)
    metric_file=results/"metrics/per_prediction.csv"
    fields="sample_id image_id experiment arm variant strength group_area gt_bbox strict_bbox strict_status iou hit_50 center_error single_json_fence diagnostic_bbox diagnostic_status diagnostic_iou diagnostic_hit_50 diagnostic_center_error psnr_db ssim latency_s".split()
    temp=metric_file.with_suffix(".csv.updating")
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for arm in ARMS:
            digest="base" if arm=="base" else readj(results/f"models/{arm}/versions.json")["versions"]["final"]["sha256"]
            signature=run_signature(arm,"test",digest)
            wanted={(e,sid,v) for e,(owner,variants) in matrix.items() if owner==arm for sid in gt for v in variants}
            for p in rows(results/f"predictions/{arm}.jsonl"):
                key=(p["experiment"],p["sample_id"],p["variant"])
                if key not in wanted or p["split"]!="test" or p["model_arm"]!=arm or p["signature"]!=signature or p["adapter_sha256"]!=digest:
                    raise ValueError(f"Prediction provenance or frozen grid mismatch: {key}")
                wanted.remove(key)
                sample=gt[p["sample_id"]]
                view=views[sample["image_id"],p["variant"]]
                if view["split"]!="test" or p["image_id"]!=sample["image_id"] or p["strength"]!=view["strength"]:
                    raise ValueError(f"Image/view mismatch: {key}")
                d=score_record(p,sample,view)
                collected.append(d)
                for group in ("all",d["v"]):
                    grouped[d["e"],group].append(d)
                writer.writerow(dict(zip(fields,[d["id"],p["image_id"],d["e"],arm,d["v"],d["strength"],d["area_bin"],
                    json.dumps(sample["bbox_1000"]),json.dumps(d["box"]),d["status"],d["iou"],int(d["iou"]>=.5),d["center"],
                    int(d["wrapped"]),json.dumps(d["alt_box"]),d["alt_status"],d["alt_iou"],int(d["alt_iou"]>=.5),
                    d["alt_center"],view.get("psnr_db"),view.get("ssim"),d["latency"]])))
            if wanted:
                raise ValueError(f"{arm} is missing {len(wanted)} genuine predictions")
    diagnostic=[dict(experiment=e,variant=v,**summarize_policy(group)) for (e,v),group in sorted(grouped.items())]
    for row in diagnostic:
        if row["variant"]=="all":
            actual=measured[row["experiment"]]
            checks=(("miou","strict_miou"),("iou_at_50","strict_iou_at_50"),("format_validity","strict_validity"))
            if actual["status"]!="COMPLETED" or actual["n"]!=row["n"] or any(
                not math.isclose(actual[a],row[b],abs_tol=1e-12) for a,b in checks):
                raise ValueError(f"Independent local scoring differs from cloud: {row['experiment']}")
    temp.replace(metric_file)
    csv_file(results/"metrics/format_sensitivity.csv",diagnostic)
    writej(results/"metrics/format_sensitivity.json",diagnostic)
    return gt,views,collected,measured,diagnostic


def choose_cases(records, samples, maximum=12):
    lookup={(r["id"],r["arm"],r["v"]):r for r in records}
    cases,seen=[],set()
    def select(label,category,candidates,count=1,policy="strict"):
        used=0
        for value,r in sorted(candidates,key=lambda x:(-x[0],x[1]["id"],x[1]["v"])):
            image=samples[r["id"]]["image_id"]
            if image in seen: continue
            focus=r["v"]
            variant={"clean":"gaussian","nlm":"gaussian","bicubic":"downsample"}.get(focus,focus)
            cases.append(dict(id=r["id"],image=image,arm=r["arm"],variant=variant,focus=focus,why=label,
                              category=category,policy=policy))
            seen.add(image)
            used+=1
            if used>=count or len(cases)>=maximum: break
        return len(cases)>=maximum

    def pairs(a,b,arm,sign):
        result=[]
        for sid in samples:
            old,new=lookup.get((sid,arm,a)),lookup.get((sid,arm,b))
            if old and new:
                change=sign*(new["iou"]-old["iou"])
                if change>0: result.append((change,new))
        return result

    select("复原输入上的高重叠定位","对照",[(r["iou"],r) for r in records if r["arm"]=="mixed" and r["v"] in ("nlm","bicubic") and r["iou"]>=.5])
    select("底座输出的坐标单位差异","坐标",[(r["pixel_iou"]-r["alt_iou"],r) for r in records if
           r["arm"]=="base" and r["v"]=="clean" and r.get("pixel_iou",0)>=.5 and r["pixel_iou"]-r["alt_iou"]>.25],policy="pixels")
    for first,second,title in (("gaussian","nlm","NLM"),("downsample","bicubic","Bicubic")):
        select(title+" 后配对 IoU 下降","配对变化",pairs(first,second,"mixed",-1))
        select(title+" 后配对 IoU 提高","配对变化",pairs(first,second,"mixed",1))
    low=[(1-r["iou"],r) for r in records if r["v"] in DEGRADATIONS and r["status"]=="located" and r["iou"]<.5]
    select("退化输入上的低 IoU 预测框","失败",low,2)
    select("小目标定位失败","失败",[(v,r) for v,r in low if r["area_bin"]=="<1%"])
    select("完整 JSON 被代码围栏包裹","格式",[(r["alt_iou"],r) for r in records if r["wrapped"] and r["alt_status"]=="located"],policy="fence")
    diffs=[]
    for r in records:
        other=lookup.get((r["id"],"clean",r["v"]))
        if r["arm"]=="mixed" and other and abs(r["iou"]-other["iou"])>.01:
            diffs.append((abs(r["iou"]-other["iou"]),r))
    select("两组 LoRA 的定位差异","对照",diffs)
    select("干净输入上的低 IoU","失败",[(1-r["iou"],r) for r in records if r["v"]=="clean" and r["box"] and r["iou"]<.5])
    if len(cases)<maximum:
        select("固定测试集对照","对照",[(r["iou"],r) for r in records if r["arm"]=="mixed" and r["v"]=="gaussian"],maximum-len(cases))
    return cases[:maximum]


def copy_checked(src,dest,digest=None):
    src,dest=Path(src),Path(dest)
    actual=sha(src)
    if digest is not None and actual!=digest:
        raise ValueError(f"Image or metric checksum mismatch: {src.name}")
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha(dest)!=actual: raise ValueError(f"Existing demonstration file differs: {dest}")
        return
    temp=dest.with_suffix(dest.suffix+".copying")
    shutil.copyfile(src,temp)
    if sha(temp)!=actual: raise ValueError(f"Copy verification failed: {dest}")
    temp.rename(dest)


def materialize_gallery(results,cases,samples,views):
    photos={}
    for case in cases:
        sample=samples[case["id"]]
        image=sample["image_id"]
        prefix=f"gallery/photos/{image}"
        original=f"{prefix}/original.jpg"
        copy_checked(sample["original"],results/original,sample["image_sha256"])
        receipt=readj(Path(views[image,"clean"]["path"]).parent/"receipt.json")
        verified={a["path"]:a["sha256"] for a in receipt["assets"]}
        info={}
        for v in VIEWS:
            view=views[image,v]
            out=f"{prefix}/{v}.png"
            copy_checked(view["path"],results/out,verified[view["path"]])
            info[v]=dict(path=out,size=view["output_size"],strength=view["strength"],params=view["params"],
                         psnr=view.get("psnr_db"),ssim=view.get("ssim"))
        photos[str(image)]=dict(original=original,width=sample["width"],height=sample["height"],views=info,
                                source=sample["flickr_url"],license=sample["license_url"],original_sha256=sample["image_sha256"])
    writej(results/"gallery/cases.json",cases)
    writej(results/"gallery/photo-sources.json",photos)
    return photos
