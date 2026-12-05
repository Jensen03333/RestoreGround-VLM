"""Cloud-only preflight and pinned public checkpoint download."""
import argparse
import importlib.metadata as md
import shutil
from pathlib import Path

from .io import gpu_info, readj, sha, writej


def doctor():
    import torch
    root=Path(".").resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check the rented image and driver before downloading Qwen")
    device=torch.cuda.get_device_properties(0)
    free,total=torch.cuda.mem_get_info()
    free_disk=shutil.disk_usage(root).free
    result=dict(device=device.name,total_vram_bytes=total,free_vram_bytes=free,driver=gpu_info(),
                torch=torch.__version__,cuda=torch.version.cuda,bf16=torch.cuda.is_bf16_supported(),
                transformers=md.version("transformers"),peft=md.version("peft"),disk_free_bytes=free_disk)
    writej("runs/cloud/doctor.json",result)
    print(result)
    if free_disk<15*2**30 or free<12*2**30:
        raise RuntimeError("Insufficient headroom to start this configuration; inspect disk and other GPU processes")
    return result


def download():
    doctor()
    from huggingface_hub import snapshot_download
    cfg=readj("configs/model.json")
    root=Path("weights/qwen")
    snapshot_download(cfg["id"],revision=cfg["revision"],local_dir=str(root),token=False,max_workers=2,
                      allow_patterns=["*.json","*.txt","*.safetensors","LICENSE","README.md"])
    shards=sorted(set(readj(root/"model.safetensors.index.json")["weight_map"].values()))
    files={s:sha(root/s) for s in shards}
    if files != readj("configs/qwen-shards.json"):
        raise ValueError("Downloaded Qwen shard hashes differ from the pinned public LFS objects")
    writej(root/"RG_SOURCE.json",dict(repository=cfg["id"],revision=cfg["revision"],weights=files))
    print("Pinned model verified",cfg["revision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["doctor","download"])
    a=p.parse_args()
    (doctor if a.action=="doctor" else download)()
