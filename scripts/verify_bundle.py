"""Verify the packaged inventory before installing anything, using only Python's standard library."""
import hashlib
import json
from itertools import zip_longest
from pathlib import Path


def verify_inputs(root, inventory):
    def records(name):
        with (root/"data/manifests"/name).open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    samples={r["sample_id"]:(r["image_id"],r["split"],r["bbox_1000"]) for r in records("samples.jsonl")}
    variants={}
    receipts=set()
    for v in records("views.jsonl"):
        image=v["image_id"]
        name=v["path"]
        if name not in inventory:
            raise ValueError(f"Referenced model input missing: {name}")
        variants[image,v["variant"]]=(name,v["split"])
        receipts.add(str(Path(name).parent.as_posix())+"/receipt.json")
    for receipt in receipts:
        for asset in json.loads((root/receipt).read_text(encoding="utf-8"))["assets"]:
            if inventory.get(asset["path"])!=asset["sha256"]:
                raise ValueError(f"Prepared pixels differ from the original processing receipt: {asset['path']}")
    seen=set()
    for clean,mixed in zip_longest(records("sft_clean.jsonl"),records("sft_mixed.jsonl")):
        if not clean or not mixed or clean["sample_id"]!=mixed["sample_id"] or clean["sample_id"] in seen:
            raise ValueError("Training arms have different or duplicated expression IDs")
        seen.add(clean["sample_id"])
        for row in (clean,mixed):
            image,split,gt=samples[row["sample_id"]]
            dialog=row["messages"]
            source=variants[image,row["variant"]]
            if source!=(dialog[1]["content"][0]["image"],"train") or split!="train" or json.loads(dialog[-1]["content"])["bbox_1000"]!=gt:
                raise ValueError("Training sample mapping differs from its fixed source")
    if len(seen)!=sum(split=="train" for _,split,_ in samples.values()):
        raise ValueError("Incomplete training arms")
    for split in ("val","test"):
        split_rows=list(records(split+".jsonl"))
        expected={sid for sid,(_,s,_) in samples.items() if s==split}
        if len(split_rows)!=len(expected) or {r["sample_id"] for r in split_rows}!=expected:
            raise ValueError(f"Frozen {split} IDs differ from the source")
        for row in split_rows:
            for variant in ("clean","gaussian","motion","downsample","jpeg","bicubic","nlm"):
                if variants[row["image_id"],variant][1]!=split:
                    raise ValueError(f"Cross-split {variant} input")
    print(f"Verified {len(samples)} expressions, {len(variants)} prepared views and both training arms")


def verify(root):
    root=Path(root).resolve()
    manifest=root/"bundle-manifest.json"
    data=json.loads(manifest.read_text(encoding="utf-8"))
    size=0
    for entry in data["files"]:
        path=(root/entry["path"]).resolve()
        if root not in path.parents or not path.is_file() or path.stat().st_size!=entry["bytes"]:
            raise ValueError(f"Missing, changed or invalid bundle entry: {entry['path']}")
        with path.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest!=entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {entry['path']}")
        size+=entry["bytes"]
    inventory={entry["path"]:entry["sha256"] for entry in data["files"]}
    if "data/manifests/samples.jsonl" in inventory:
        verify_inputs(root,inventory)
    print(f"Verified {len(data['files'])} files, {size} uncompressed bytes")
    return len(data["files"])


if __name__=="__main__":
    verify(Path(__file__).resolve().parents[1])
