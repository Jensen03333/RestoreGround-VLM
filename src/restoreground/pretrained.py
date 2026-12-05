"""Single-image CPU smoke test of official pretrained restoration weights."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .download import fetch
from .images import load_rgb, quality, save_rgb
from .io import Guard, event, readj, rows, sha, writej

SOURCES = {
    "nafnet": ("NAFNet-SIDD-width32", "https://drive.usercontent.google.com/download?id=1lsByk21Xw-6aW7epCwOQxvm6HYCQZPHZ&export=download&confirm=t",
               "89c70e808d1783b6c07911306e106aaf0d4f7f3da8c61078b99ff7f8929a26f4", 130000000),
    "realesr": ("realesr-general-x4v3", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
                "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292", 6000000),
}


def weights_for(name, download):
    label, url, digest, limit = SOURCES[name]
    path = Path("weights")/(label+".pth")
    if download:
        fetch(url,path,digest=digest,max_bytes=limit)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} weights. Re-run with --download.")
    if sha(path) != digest:
        raise ValueError(f"Unexpected checksum for {label}")
    return path


def run(name, download):
    guard = Guard("pretrained_"+name)
    guard.check()
    path = weights_for(name,download)
    import torch
    from spandrel import ModelLoader
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    views = {v["variant"]:v for v in rows("data/manifests/smoke_views.jsonl")}
    ref = load_rgb(views["clean"]["path"])
    source = views["gaussian"]["path"] if name=="nafnet" else views["downsample"]["params"]["lr_path"]
    root = Path("reports/local/pretrained")/name
    if (root/"result.json").exists():
        old = readj(root/"result.json")
        if (root/"restored.png").exists() and old["source_sha256"]==sha(source) and old["weights_sha256"]==SOURCES[name][2]:
            print("Reusing validated pretrained smoke",name)
            return
    inp = load_rgb(source)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    net = ModelLoader(device="cpu").load_from_state_dict(state).eval()
    del state
    guard.check()
    t = torch.from_numpy(inp.copy()).permute(2,0,1).float().unsqueeze(0)/255
    start = time.perf_counter()
    with torch.inference_mode():
        out = net(t).squeeze(0).permute(1,2,0).clamp(0,1).mul(255).round().byte().numpy()
    elapsed = time.perf_counter() - start
    native = list(out.shape[1::-1])
    if out.shape != ref.shape:
        out = cv2.resize(out,ref.shape[1::-1],interpolation=cv2.INTER_AREA if out.shape[1]>=ref.shape[1] else cv2.INTER_CUBIC)
    save_rgb(root/"restored.png",out)
    baseline = load_rgb(views["gaussian" if name=="nafnet" else "downsample"]["path"])
    summary=dict(status="COMPLETED",usage="pretrained inference",model=SOURCES[name][0],device="cpu",
                 image_id=views["clean"]["image_id"],split=views["clean"]["split"],source_sha256=sha(source),
                 weights_sha256=sha(path),source_size=list(inp.shape[1::-1]),native_output_size=native,
                 comparison_size=list(out.shape[1::-1]),forward_seconds=elapsed,
                 degraded=quality(ref,baseline),restored=quality(ref,out))
    writej(root/"result.json",summary)
    event("runs/logs/progress.jsonl",stage="pretrained_"+name,status="COMPLETED",image_id=summary["image_id"])
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=SOURCES)
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    run(a.name,a.download)
