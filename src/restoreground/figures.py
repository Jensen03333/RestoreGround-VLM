"""Figures are derived from measured per-image or per-expression rows."""
import math
import os
import statistics as st
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .evaluation import csv_file
from .geometry import denormalize
from .io import readj, rows, write, writej

NAMES = {"gaussian":"Gaussian noise","nlm":"OpenCV NLM","motion":"Motion blur","jpeg":"JPEG",
         "downsample":"Low resolution (nearest)","bicubic":"Bicubic","clean":"Clean"}
COLORS = ["#586e82","#148275","#a85428","#586e82","#148275","#a85428","#375f9c"]


def plotting():
    os.environ.setdefault("MPLCONFIGDIR",str(Path("runs/cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white","axes.facecolor":"white"})
    return plt


def strip(paths, labels, dest, boxes=None, caption=None):
    tiles=[]
    for i,p in enumerate(paths):
        with Image.open(p) as src:
            im=src.convert("RGB")
        if boxes:
            d=ImageDraw.Draw(im)
            for box,color in boxes[i]:
                if box:
                    d.rectangle(denormalize(box,*im.size),outline=color,width=3)
        im.thumbnail((310,260))
        tiles.append(im)
    extra = textwrap.wrap(caption or "",100)
    canvas=Image.new("RGB",(320*len(tiles),300+18*len(extra)),"white")
    draw=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(tiles,labels)):
        canvas.paste(im,(320*i+(320-im.width)//2,8+(260-im.height)//2))
        draw.text((320*i+12,275),label,fill="#172b3e")
    for i,line in enumerate(extra):
        draw.text((12,300+16*i),line,fill="#172b3e")
    dest=Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(dest)


def quality_stats(items):
    db=[r["psnr_db"] for r in items if r["psnr_db"] is not None]
    return dict(images=len(items),mean_psnr_db=st.mean(db) if db else None,perfect_matches=len(items)-len(db),
                mean_ssim=st.mean(r["ssim"] for r in items),mean_operation_ms=st.mean(r["operation_ms"] for r in items))


def local_figures():
    paths=Path("reports/local")
    vs=list(rows("data/manifests/views.jsonl"))
    groups=defaultdict(list)
    for v in vs:
        if v["variant"]=="clean":
            continue
        for level in ("all",v["strength"]):
            groups[v["split"],v["variant"],level].append(v)
    table=[dict(split=k[0],variant=k[1],strength=k[2],**quality_stats(lst)) for k,lst in sorted(groups.items())]
    csv_file(paths/"quality_by_split.csv",table)
    csv_file(paths/"per_image_quality.csv",[{k:r.get(k) for k in ("split","image_id","variant","strength","psnr_db","perfect_match","ssim","operation_ms")} for r in vs if r["variant"]!="clean"])
    test={r["variant"]:r for r in table if r["strength"]=="all" and r["split"]=="test"}
    order=["gaussian","nlm","downsample","bicubic","motion","jpeg"]
    plt=plotting()
    fig,axes=plt.subplots(1,2,figsize=(10,4.0),sharey=True,constrained_layout=True)
    colors=["#97a9ba","#137b70","#97a9ba","#137b70","#97a9ba","#97a9ba"]
    for ax,k,label in zip(axes,["mean_psnr_db","mean_ssim"],["PSNR (dB)","SSIM"]):
        values=[test[v][k] for v in order]
        bars=ax.barh([NAMES[v] for v in order],values,color=colors,height=.64)
        ax.bar_label(bars,fmt="%.2f" if k=="mean_psnr_db" else "%.3f",padding=4,fontsize=9)
        ax.set_xlim(0,max(values)*1.21)
        ax.set_xlabel(label)
    axes[0].invert_yaxis()
    fig.suptitle(f"Paired restoration on {test['nlm']['images']} held-out photographs",fontsize=14,x=.02,ha="left")
    fig.savefig(paths/"quality_comparison.png",dpi=145)
    plt.close(fig)
    by={(v["image_id"],v["variant"]):v for v in vs if v["split"]=="test"}
    sample=next(rows("data/manifests/test.jsonl"))
    im=sample["image_id"]
    for pair in (("gaussian","nlm"),("downsample","bicubic")):
        names=["clean",*pair]
        strip([by[im,n]["path"] for n in names],[NAMES[n] for n in names],paths/("triplet_"+pair[1]+".png"))
    # Choose the least favorable paired PSNR change, irrespective of its sign.
    worst=min((r for r in vs if r["variant"]=="nlm" and r["split"]=="test" and r["psnr_db"] is not None
               and by[r["image_id"],"gaussian"]["psnr_db"] is not None),
              key=lambda r:r["psnr_db"]-by[r["image_id"],"gaussian"]["psnr_db"])
    wid=worst["image_id"]
    strip([by[wid,n]["path"] for n in ("clean","gaussian","nlm")],["Clean","Gaussian noise","OpenCV NLM"],
          paths/"least_favorable_nlm.png")
    references={r["image_id"]:r for r in rows("data/manifests/test.jsonl") if r["image_id"] in (im,wid)}
    writej(paths/"figure_sources.json",{str(k):{"flickr":v["flickr_url"],"license":v["license_url"],
                          "attribution":"Original photographer at the linked Flickr record; COCO 2014 subset.",
                          "changes":"Resized, algorithmic degradations, restoration and layout."} for k,v in references.items()})
    results={"unit":"unique original test image","variants":test,"views":len(vs),"triplet_image_id":im,
             "least_favorable_nlm":{"image_id":wid,"strength":worst["strength"],
                 "delta_psnr_db":worst["psnr_db"]-by[wid,"gaussian"]["psnr_db"],
                 "delta_ssim":worst["ssim"]-by[wid,"gaussian"]["ssim"]}}
    writej(paths/"quality.json",results)
    return results


def grounding_figures(dest,items,table):
    plt=plotting()
    complete=[(k,r) for k,r in table.items() if r["status"]=="COMPLETED"]
    fig,ax=plt.subplots(figsize=(8,3.3),constrained_layout=True)
    ax.bar([k for k,_ in complete],[r["miou"] for _,r in complete],color="#17796f")
    ax.set(ylabel="mIoU, all expressions",ylim=(0,1),title="Completed fixed-test experiments")
    fig.savefig(dest/"grounding_iou.png",dpi=140)
    plt.close(fig)
    by=defaultdict(list)
    for r in items: by[r["model_arm"],r["variant"]].append(r)
    variants=list(NAMES)
    arms=[a for a in ("base","clean","mixed") if any(k[0]==a for k in by)]
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    for i,arm in enumerate(arms):
        ax.plot(range(len(variants)),[st.mean(r["iou"] for r in by[arm,v]) if by[arm,v] else np.nan for v in variants],
                marker="o",color=COLORS[i],label=arm)
    ax.set_xticks(range(len(variants)),[NAMES[v] for v in variants],rotation=17,ha="right")
    ax.set(ylim=(0,1),ylabel="mIoU",title="Grounding by input condition")
    ax.legend()
    fig.savefig(dest/"degradation_iou.png",dpi=140)
    plt.close(fig)
    if all(table[k]["status"]=="COMPLETED" for k in ("E5","E6","E7","E8")) and all(
        Path(f"runs/training/{a}/full/finished.json").exists() for a in ("clean","mixed")):
        fig,ax=plt.subplots(figsize=(9,3.6),constrained_layout=True)
        variants=["clean","gaussian","motion","downsample","jpeg"]
        for i,arm in enumerate(("clean","mixed")):
            ax.bar(np.arange(len(variants))+(i-.5)*.33,[st.mean(r["iou"] for r in by[arm,v]) for v in variants],.33,label=arm,color=COLORS[i])
        ax.set_xticks(np.arange(len(variants)),[NAMES[v] for v in variants],rotation=12)
        ax.set(ylim=(0,1),ylabel="mIoU",title="Equal-budget LoRA strategies")
        ax.legend()
        fig.savefig(dest/"clean_vs_mixed.png",dpi=140)
        plt.close(fig)
    paired={(r["model_arm"],r["variant"],r["sample_id"]):r for r in items}
    pairs=[]
    for r in items:
        prior=paired.get((r["model_arm"],{"nlm":"gaussian","bicubic":"downsample"}.get(r["variant"]),r["sample_id"]))
        if prior is not None:
            pairs.append(dict(arm=r["model_arm"],variant=r["variant"],sample_id=r["sample_id"],image_id=r["image_id"],
                d_iou=r["iou"]-prior["iou"],d_ssim=r["ssim"]-prior["ssim"],
                d_psnr=(r["psnr_db"]-prior["psnr_db"]) if r["psnr_db"] is not None and prior["psnr_db"] is not None else None))
    if pairs:
        csv_file(dest/"paired_changes.csv",pairs)
        corr=[]
        for arm,variant in sorted({(r["arm"],r["variant"]) for r in pairs}):
            bucket=[r for r in pairs if (r["arm"],r["variant"])==(arm,variant)]
            # Each photograph contributes one point, averaging IoU changes across its expressions.
            photos=defaultdict(list)
            for r in bucket: photos[r["image_id"]].append(r)
            for metric in ("d_psnr","d_ssim"):
                values=[(ls[0][metric],st.mean(x["d_iou"] for x in ls)) for ls in photos.values() if ls[0][metric] is not None]
                a,b=zip(*values) if values else ([],[])
                coef=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None
                corr.append(dict(arm=arm,variant=variant,metric=metric,images=len(a),pearson_vs_mean_delta_iou=coef))
        csv_file(dest/"quality_iou_correlation.csv",corr)
    cases=sorted(items,key=lambda r:(r["iou"],r["status"]=="located",r["sample_id"]))
    picked,seen=[],set()
    for r in cases:
        if r["image_id"] in seen or r["iou"]>=.5: continue
        seen.add(r["image_id"])
        f=dest/"bad_cases"/(r["experiment"]+"_"+r["sample_id"]+"_"+r["variant"]+".png")
        strip([r["path"]],["Green: ground truth   Red: prediction"],f,boxes=[[(r["gt"],"#1ab439"),(r["predicted_box"],"#ed332c")]])
        picked.append(dict(file=f.as_posix(),**{k:r[k] for k in ("experiment","sample_id","expression","status","raw","iou")}))
        if len(picked)==12: break
    writej(dest/"bad_cases.json",picked)
    if items:
        r=items[0]
        strip([r["path"]],["Green: ground truth   Red: prediction"],dest/"grounding_overlay.png",
              boxes=[[(r["gt"],"#1ab439"),(r["predicted_box"],"#ed332c")]])


if __name__=="__main__":
    from .io import Guard
    Guard("local_quality_figures").check()
    local_figures()
