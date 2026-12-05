"""Create the private, data-ready handoff from an allowlist and a screened local Git index."""
import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

from restoreground.io import Guard, now, readj, rows, sha, write, writej

ROOT=Path.cwd().resolve()
PREFIX="RestoreGround-VLM/"
SOURCE_ROOTS={"src","scripts","tests","configs",".github"}
PUBLIC_REPORTS={"reports/LOCAL_RESULTS.md", "reports/CLOUD_RESULTS.md", "reports/figures/cloud-results.svg"}
TOP={"README.md","DATASETS_AND_LICENSES.md","CLOUD_RUNBOOK.md","pyproject.toml",".gitignore",".gitattributes",
     "requirements.txt","requirements-model.txt","requirements-restoration.txt","requirements-cloud.in",
     "requirements-cloud.lock","requirements-local.lock"}
PHOTO_NAMES={"clean.png","gaussian.png","motion.png","downsample.png","native_lr.png","jpeg.png","nlm.png","bicubic.png"}
SECRET=re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{28,}|github_pat_[A-Za-z0-9_]{35,}|"
                  r"hf_[A-Za-z0-9]{24,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|"
                  r"(?:https?|ssh)://[^/\s:@]{1,60}:[^/\s@]{2,100}@|(?i:[a-z]:[\\/]Users[\\/][^\\/\s]+[\\/])")
BAD_PARTS={".git",".ssh",".cache","__pycache__","node_modules","weights","originals",".venv"}


def clean_path(name):
    p=PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name or any(t in BAD_PARTS or t.startswith(".env") for t in p.parts):
        raise ValueError(f"Rejected bundle path {name}")
    src=ROOT.joinpath(*p.parts)
    if src.is_symlink() or ROOT not in src.resolve().parents or not src.is_file():
        raise ValueError(f"Invalid file {name}")
    return src


def scan(path):
    with path.open("r",encoding="utf-8-sig") as f:
        for i,line in enumerate(f,1):
            if SECRET.search(line):
                raise ValueError(f"Possible secret or private local path in {path.name} at line {i}")


def public_files():
    if subprocess.run(["git","diff","--quiet","--"]).returncode:
        raise ValueError("Working source differs from its index; review and stage the intended source before packaging")
    indexed=subprocess.check_output(["git","ls-files","-z"]).decode().strip("\0").split("\0")
    if "README.md" not in indexed:
        raise ValueError("Project source must be staged in its own Git index first")
    for name in indexed:
        path=clean_path(name)
        if not (name in TOP or name=="data/README.md" or name in PUBLIC_REPORTS or name.split("/")[0] in SOURCE_ROOTS):
            raise ValueError(f"Unexpected public file {name}")
        if path.stat().st_size>5*2**20 or path.suffix.lower() in {".png",".jpg",".pt",".pth",".safetensors",".pem",".key",".zip"}:
            raise ValueError(f"Unexpected public binary/large file {name}")
        scan(path)
    return set(indexed)


def private_inputs():
    items={"data/manifests/"+n for n in ("selection.jsonl","selection_stats.json","samples.jsonl","views.jsonl","smoke_views.jsonl",
                                           "sft_clean.jsonl","sft_mixed.jsonl","val.jsonl","test.jsonl")}
    for v in rows("data/manifests/views.jsonl"):
        folder=PurePosixPath("data/views",v["split"],str(int(v["image_id"])))
        target=folder/(v["variant"]+".png")
        if v["split"] not in {"train","val","test"} or target.name not in PHOTO_NAMES or v["path"]!=target.as_posix():
            raise ValueError("Unexpected view name in frozen manifest")
        items.add(v["path"])
        items.add((folder/"receipt.json").as_posix())
        if v["variant"]=="downsample":
            if v["params"]["lr_path"]!=(folder/"native_lr.png").as_posix():
                raise ValueError("Unexpected LR input path")
            items.add(v["params"]["lr_path"])
    reports=["data.json","quality.json","quality_by_split.csv","per_image_quality.csv","collator_audit.json","recipes.json",
             "tiny_interface.json","quality_comparison.png","triplet_nlm.png","triplet_bicubic.png","least_favorable_nlm.png",
             "figure_sources.json","pretrained/nafnet/result.json","pretrained/realesr/result.json"]
    items.update("reports/local/"+n for n in reports)
    items.update("reports/cloud/"+n for n in ("experiments.json","experiment_table.md","experiments.csv"))
    return items


def build(out, git_only):
    guard=Guard("package_audit")
    guard.check()
    public=public_files()
    write("runs/logs/git-public-manifest.txt","\n".join(sorted(public))+"\n")
    if git_only:
        print(f"Screened {len(public)} indexed source files")
        return
    all_names=sorted(public|private_inputs())
    out=out.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        checksum=out.with_suffix(".zip.sha256")
        if checksum.is_file() and sha(out)==checksum.read_text(encoding="utf-8").split()[0]:
            with zipfile.ZipFile(out) as previous:
                entries=json.loads(previous.read(PREFIX+"bundle-manifest.json"))["files"]
            if sorted(e["path"] for e in entries)==all_names and all(
                sha(clean_path(e["path"]))==e["sha256"] for e in entries
            ):
                print(f"Reusing verified archive {out.name}")
                return
        raise FileExistsError(f"Choose a new archive filename; an earlier {out.name} already exists")
    temp=out.with_suffix(".zip.part")
    inventory=[]
    with zipfile.ZipFile(temp,"w",allowZip64=True) as z:
        for i,name in enumerate(all_names):
            if i%100==0: guard.check()
            f=clean_path(name)
            image=f.suffix.lower()==".png"
            if name not in public and not image: scan(f)
            if f.stat().st_size>16*2**20: raise ValueError(f"Single file exceeds bundle threshold {name}")
            inventory.append(dict(path=name,bytes=f.stat().st_size,sha256=sha(f)))
            z.write(f,PREFIX+name,compress_type=zipfile.ZIP_STORED if image else zipfile.ZIP_DEFLATED,compresslevel=3)
        manifest=json.dumps({"format":1,"purpose":"private prepared cloud inputs","files":inventory},indent=1)
        z.writestr(PREFIX+"bundle-manifest.json",manifest,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        if len(z.namelist())!=len(set(z.namelist())) or z.testzip() is not None:
            raise IOError("ZIP failed CRC or member uniqueness verification")
        for i,e in enumerate(inventory):
            if i%100==0:guard.check()
            with z.open(PREFIX+e["path"]) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=e["sha256"]:
                    raise IOError(f"Archive SHA-256 mismatch for {e['path']}")
    if out.exists():
        raise FileExistsError(f"Archive appeared during packaging: {out.name}")
    temp.replace(out)
    digest=sha(out)
    write(out.with_suffix(".zip.sha256"),f"{digest}  {out.name}\n")
    result=dict(time=now(),public_files=len(public),entries=len(inventory)+1,zip_bytes=out.stat().st_size,sha256=digest,
                scanned_text_and_allowed_paths=True,all_entry_digests_verified=True,contains_model_weights=False,
                contains_original_jpegs=False,contains_prepared_dataset_views=True)
    writej("runs/logs/bundle_audit.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=Path("../RestoreGround-VLM-cloud.zip"))
    ap.add_argument("--git-only",action="store_true")
    a=ap.parse_args()
    build(a.output,a.git_only)
