"""Export compact, verified cloud stages or seal an offline Results folder. Python 3.11+."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import stat
import tempfile
import zipfile

LIMIT = 2_000_000_000
RESERVE = 512 * 1024**2
INDEX = "MANIFEST.json"
STAGES = ("validation", "base-test", "clean-train", "clean-test", "mixed-train", "mixed-test", "results")
TOP = {"models", "training", "predictions", "metrics", "figures", "gallery", "static", "provenance"}
ROOT_FILES = {"index.html", "report.html", "EXPERIMENT_REPORT.md", "README.md"}
EXTENSIONS = {".json", ".jsonl", ".csv", ".txt", ".md", ".log", ".html", ".css", ".js", ".png", ".jpg", ".svg", ".yaml", ".lock"}
ADAPTER = re.compile(r"models/(clean|mixed)/(final|best)/adapter_model\.safetensors\Z")
IMAGE = re.compile(r"gallery/photos/[0-9]+/(original\.jpg|(clean|gaussian|motion|downsample|jpeg|nlm|bicubic)\.png)\Z")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_lora_weights(path):
    """Inspect only the header; a file named adapter_model can otherwise include base tensors."""
    config=read(path.parent/"adapter_config.json")
    rank=config.get("r")
    if config.get("peft_type")!="LORA" or type(rank) is not int or rank<=0:
        raise ValueError("Expected the saved PEFT LoRA configuration")
    with path.open("rb") as stream:
        header_bytes=int.from_bytes(stream.read(8),"little")
        if not 0<header_bytes<=8_000_000:
            raise ValueError("Invalid LoRA safetensors header size")
        header=json.loads(stream.read(header_bytes))
    header.pop("__metadata__",None)
    pairs={}
    ranges=[]
    elements=0
    for name,tensor in header.items():
        match=re.fullmatch(r"(.+)\.lora_([AB])\.weight",name)
        if not match:
            raise ValueError(f"Non-LoRA tensor in compact adapter: {name}")
        layer,side=match.groups()
        shape=tensor["shape"]
        if len(shape)!=2 or any(type(n) is not int or n<=0 for n in shape) or shape[0 if side=="A" else 1]!=rank:
            raise ValueError("LoRA rank disagrees with saved tensors")
        pairs.setdefault(layer,set()).add(side)
        start,end=tensor["data_offsets"]
        width={"F32":4,"F16":2,"BF16":2}.get(tensor["dtype"])
        if not width or start<0 or end-start!=math.prod(shape)*width:
            raise ValueError("Adapter tensor payload length differs from its shape")
        ranges.append((start,end))
        elements+=math.prod(shape)
    offset=0
    for start,end in sorted(ranges):
        if start!=offset:
            raise ValueError("Noncontiguous LoRA payload")
        offset=end
    if not pairs or any(sides!={"A","B"} for sides in pairs.values()) or path.stat().st_size!=8+header_bytes+offset:
        raise ValueError("Incomplete LoRA pairs or unexpected trailing weights")
    return {"tensors":len(header),"parameters":elements,"bytes":path.stat().st_size}


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as tmp:
        tmp.write(data)
        prepared = Path(tmp.name)
    os.replace(prepared, path)


def controlled_name(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or p.as_posix() != name or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe Results path: {name}")
    if any(c in name for c in "\r\n\0") or any(part.startswith(".") for part in p.parts):
        raise ValueError(f"Unexpected Results path: {name}")
    if name in ROOT_FILES:
        return name
    if p.parts[0] not in TOP or len(p.parts) < 2:
        raise ValueError(f"Path outside Results inventory: {name}")
    if p.suffix == ".safetensors":
        if not ADAPTER.fullmatch(name):
            raise ValueError(f"Only final and validation-best adapter weights may be exported: {name}")
    elif p.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unapproved file type: {name}")
    if p.parts[0] == "gallery" and p.suffix in {".png", ".jpg"} and not IMAGE.fullmatch(name):
        raise ValueError(f"Image outside the representative gallery: {name}")
    return name


def check_limit(entries, cap):
    if not 0 < cap <= LIMIT:
        raise ValueError(f"Choose a positive byte limit at or below {LIMIT}")
    names = [controlled_name(name) for name in entries]
    if len({s.casefold() for s in names}) != len(names):
        raise ValueError("Duplicate destinations on a case-insensitive file system")
    size = sum(v["bytes"] for v in entries.values())
    if any(not isinstance(v["bytes"], int) or v["bytes"] < 0 for v in entries.values()) or size > cap:
        raise ValueError(f"Results inventory exceeds the byte limit: {size} / {cap}")
    images = {PurePosixPath(n).parts[2] for n in names if IMAGE.fullmatch(n)}
    if len(images) > 12:
        raise ValueError("The offline gallery allows up to 12 representative photographs")
    return size


def allowed_source(path, root):
    if path.is_symlink() or not path.is_file() or root not in path.resolve().parents:
        raise ValueError(f"Missing or unsafe result source: {path}")
    return path


def require_space(path, required):
    location = Path(path).resolve()
    while not location.is_dir():
        location = location.parent
    free = shutil.disk_usage(location).free
    if free < required + RESERVE:
        raise OSError(f"Insufficient free disk: {free} bytes available; need {required} plus {RESERVE} reserve")
    return free


def inventory(sources, cap):
    result = {}
    for name, source in sources.items():
        result[name] = {"bytes": len(source) if isinstance(source, bytes) else source.stat().st_size}
    check_limit(result, cap)
    for name, source in sources.items():
        result[name]["sha256"] = hashlib.sha256(source).hexdigest() if isinstance(source, bytes) else checksum(source)
    return result


def read_index(archive, cap=LIMIT):
    if archive.stat().st_size > cap:
        raise ValueError("Compressed archive exceeds the size limit")
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if len(members) > 4000 or sum(m.file_size for m in members) > cap:
            raise ValueError("Uncompressed archive exceeds the size or member limit")
        if any(m.is_dir() or stat.S_ISLNK(m.external_attr >> 16) for m in members):
            raise ValueError("Unexpected directory or symlink in result ZIP")
        if len({m.filename.casefold() for m in members}) != len(members) or z.getinfo(INDEX).file_size > 8_000_000:
            raise ValueError("Duplicate member or oversized manifest")
        manifest = json.loads(z.read(INDEX))
        entries = manifest["files"]
        if manifest.get("version") != 1 or set(z.namelist()) != set(entries) | {INDEX}:
            raise ValueError("Archive and manifest differ")
        check_limit(entries, cap)
        for n, entry in entries.items():
            if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) or z.getinfo(n).file_size != entry["bytes"]:
                raise ValueError(f"Invalid manifest entry: {n}")
    return manifest


def verify_zip(archive, cap=LIMIT):
    manifest = read_index(archive, cap)
    with zipfile.ZipFile(archive) as z:
        for name, entry in manifest["files"].items():
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"Archive checksum mismatch: {name}")
    return manifest


def publish_new(temp, dest):
    if os.name == "nt":
        # Windows rename refuses an existing destination and works on removable exFAT media.
        temp.rename(dest)
    else:
        os.link(temp, dest)


def make_zip(sources, out, stage, cap=LIMIT):
    entries = inventory(sources, cap)
    manifest = {"version": 1, "stage": stage, "files": entries}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if verify_zip(out, cap) != manifest:
            raise FileExistsError(f"Existing archive has different contents: {out}")
    else:
        require_space(out.parent, sum(e["bytes"] for e in entries.values()) + len(json_bytes(manifest)) + 1_000_000)
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".export-", suffix=".partial", delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with zipfile.ZipFile(partial, "w", allowZip64=True) as z:
                for name, source in sorted(sources.items()):
                    compression = zipfile.ZIP_STORED if Path(name).suffix in {".png", ".jpg", ".safetensors"} else zipfile.ZIP_DEFLATED
                    if isinstance(source, bytes):
                        z.writestr(name, source, compress_type=compression, compresslevel=3)
                    else:
                        z.write(source, name, compress_type=compression, compresslevel=3)
                z.writestr(INDEX, json_bytes(manifest), compress_type=zipfile.ZIP_DEFLATED)
            verify_zip(partial, cap)
            if out.exists():
                raise FileExistsError(out)
            publish_new(partial, out)
        finally:
            partial.unlink(missing_ok=True)
    return {"stage": stage, "archive": out.name, "archive_bytes": out.stat().st_size,
            "content_bytes": sum(e["bytes"] for e in entries.values()), "files": len(entries), "sha256": checksum(out)}


def stage_sources(root, stage):
    root = root.resolve()
    files = {}

    def add(source, destination):
        if destination in files:
            raise ValueError(f"Duplicate mapped result: {destination}")
        files[destination] = allowed_source(root/source, root)

    if stage == "validation":
        for mode in ("dry", "overfit"):
            folder = f"runs/training/clean/{mode}"
            receipt = read(root/folder/"finished.json")
            if receipt["global_step"] != {"dry": 1, "overfit": 32}[mode] or (mode == "overfit" and not receipt["loss_decreased"]):
                raise ValueError("Incomplete training validation")
            for filename in ("finished.json", "run.json", "loss.jsonl", "events.jsonl"):
                add(f"{folder}/{filename}", f"training/validation/{mode}/{filename}")
        add("runs/inference/base/val/predictions.jsonl", "predictions/validation.jsonl")
        if (root/"runs/cloud/validation-events.jsonl").is_file():
            add("runs/cloud/validation-events.jsonl", "provenance/validation-events.jsonl")
    elif stage.endswith("-test"):
        arm = stage.split("-")[0]
        matrix = read(root/"configs/experiments.json")
        with (root/"data/manifests/test.jsonl").open(encoding="utf-8") as f:
            frozen = {r["sample_id"]:r["image_id"] for r in map(json.loads, f)}
        expected = {(exp, sid, v) for exp,(owner,vs) in matrix.items() if owner == arm for sid in frozen for v in vs}
        folder = root/"runs/inference"/arm/"test"
        with (folder/"predictions.jsonl").open(encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                key = (p["experiment"], p["sample_id"], p["variant"])
                if key not in expected or p["model_arm"] != arm or p["split"] != "test" or frozen[p["sample_id"]] != p["image_id"]:
                    raise ValueError(f"Duplicate or unexpected prediction in {arm}: {key}")
                expected.remove(key)
        if expected:
            raise ValueError(f"Incomplete {arm} predictions, {len(expected)} missing")
        add(f"runs/inference/{arm}/test/predictions.jsonl", f"predictions/{arm}.jsonl")
        add(f"runs/inference/{arm}/test/progress.jsonl", f"training/inference/{arm}-progress.jsonl")
    elif stage.endswith("-train"):
        arm = stage.split("-")[0]
        folder = root/"runs/training"/arm/"full"
        final, best = read(folder/"finished.json"), read(folder/"best-checkpoint.json")
        if best["split"] != "val" or best["final_step"] != final["global_step"]:
            raise ValueError("Invalid selection receipt")
        winner = min(best["candidates"], key=lambda row: (row["eval_loss"], row["step"]))
        if winner["step"] != best["best_step"]:
            raise ValueError("Best checkpoint disagrees with its held-out validation history")
        best_dir = best["adapter_directory"]
        if best_dir != ("adapter" if best["best_step"] == final["global_step"] else f"checkpoint-{best['best_step']}"):
            raise ValueError("Unexpected best adapter directory")
        versions = {}
        for label, source, step, digest in (("final","adapter",final["global_step"],final["adapter_sha256"]),
                                            ("best",best_dir,best["best_step"],best["adapter_sha256"])):
            weights = allowed_source(folder/source/"adapter_model.safetensors",root)
            verify_lora_weights(weights)
            if checksum(weights) != digest:
                raise ValueError(f"Trained {arm} {label} adapter checksum differs")
            location = "final" if label == "best" and digest == final["adapter_sha256"] else label
            versions[label] = dict(directory=location, step=step, sha256=digest)
            if location == label:
                for filename in ("adapter_config.json","adapter_model.safetensors"):
                    add((folder/source/filename).relative_to(root), f"models/{arm}/{location}/{filename}")
        files[f"models/{arm}/versions.json"] = json_bytes(dict(arm=arm, versions=versions, selected_on="val",
                metric="eval_loss", best_validation_loss=winner["eval_loss"], fixed_test_version="final"))
        for filename in ("run.json","finished.json","loss.jsonl","events.jsonl","trainer_state.json",
                         "training-arguments.json","validation-selection.json","best-checkpoint.json"):
            add((folder/filename).relative_to(root), f"training/{arm}/{filename}")
        checkpoints = []
        for cp in sorted(folder.glob("checkpoint-[0-9]*"), key=lambda p:int(p.name.split("-")[-1])):
            checkpoints.append(dict(step=int(cp.name.split("-")[-1]), adapter_sha256=checksum(cp/"adapter_model.safetensors"),
                                    resumable=all((cp/f).is_file() for f in ("optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json"))))
        files[f"training/{arm}/checkpoint-index.json"] = json_bytes(checkpoints)
    elif stage == "results":
        summary = read(root/"reports/cloud/experiments.json")
        if set(summary) != set(read(root/"configs/experiments.json")) or any(x["status"]!="COMPLETED" for x in summary.values()):
            raise ValueError("Final evaluation is incomplete")
        for filename in ("experiments.json","experiments.csv","breakdowns.csv","paired_changes.csv",
                         "quality_iou_correlation.csv","experiment_table.md","bad_cases.json"):
            add("reports/cloud/"+filename,"metrics/"+filename)
        for filename in ("grounding_iou.png","degradation_iou.png","clean_vs_mixed.png"):
            add("reports/cloud/"+filename,"figures/"+filename)
        for cfg in sorted((root/"configs").glob("*.json")):
            add(cfg.relative_to(root),"provenance/configs/"+cfg.name)
        add("weights/qwen/LICENSE","provenance/licenses/Qwen-Research-License.txt")
        add("DATASETS_AND_LICENSES.md","provenance/licenses/data-and-model-sources.md")
        add("requirements-cloud.lock","provenance/requirements-cloud.lock")
        for filename in ("doctor.json","budget.json","environment.txt","provider-guard.json","container-limits.json",
                         "upstream-qwen-inventory.json","download_verified.json","runtime-smoke.json","full-training-code.json",
                         "format-sensitivity-protocol.json","coordinate-diagnostic-protocol.json","processor-grids.json",
                         "estimated-runtime.json","study-events.jsonl"):
            if (root/"runs/cloud"/filename).is_file():
                add("runs/cloud/"+filename,"provenance/"+filename)
        for name in ("cloud-study.log","cloud-train.log","cloud-infer.log","cloud-test.log","cloud-evaluate.log","cloud-download.log"):
            if (root/"runs/logs"/name).is_file():
                add("runs/logs/"+name,"training/logs/"+name)
    else:
        raise ValueError(f"Unrecognized result stage: {stage}")
    return files


def study_status(root):
    root=root.resolve()
    ready=[]
    flags={}
    val=root/"runs/training/clean/overfit/finished.json"
    if val.is_file() and read(val).get("loss_decreased") and (root/"runs/inference/base/val/predictions.jsonl").is_file():
        ready.append("validation")
    matrix=read(root/"configs/experiments.json")
    with (root/"data/manifests/test.jsonl").open(encoding="utf-8") as file:
        ntest=sum(bool(line.strip()) for line in file)
    for arm in ("base","clean","mixed"):
        train=root/f"runs/training/{arm}/full"
        if arm!="base" and (train/"finished.json").is_file() and (train/"best-checkpoint.json").is_file():
            ready.append(arm+"-train")
        folder=root/f"runs/inference/{arm}/test"
        dbfile=folder/"predictions.sqlite"
        count=0
        if dbfile.is_file():
            with sqlite3.connect(dbfile.as_uri()+"?mode=ro",uri=True,timeout=5) as db:
                if db.execute("SELECT name FROM sqlite_master WHERE name='predictions'").fetchone():
                    count=db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        expected=ntest*sum(len(vs) for owner,vs in matrix.values() if owner==arm)
        flags[arm]={"actual":count,"expected":expected}
        if count==expected and (folder/"predictions.jsonl").is_file():
            # The database can reach its final count just before the atomic JSONL export.
            with (folder/"predictions.jsonl").open(encoding="utf-8") as file:
                if sum(1 for ln in file if ln.strip())==expected:
                    ready.append(arm+"-test")
    report=root/"reports/cloud/experiments.json"
    final_table=root/"reports/cloud/experiment_table.md"
    if len(ready)==6 and report.is_file() and final_table.is_file() and final_table.stat().st_mtime_ns>=report.stat().st_mtime_ns:
        measured=read(report)
        complete=set(measured)==set(matrix) and all(r["status"]=="COMPLETED" for r in measured.values())
        journal=root/"runs/cloud/study-events.jsonl"
        if journal.is_file():
            with journal.open(encoding="utf-8") as stream:
                last=next(reversed([json.loads(line) for line in stream if line.strip()]),{})
            complete=complete and last.get("stage")=="study_completed"
        if complete:
            ready.append("results")
    return {"ready":ready,"predictions":flags}


def verify_files(root, entries):
    root = root.resolve()
    for name, entry in entries.items():
        path = allowed_source(root/controlled_name(name), root)
        if path.stat().st_size != entry["bytes"] or checksum(path) != entry["sha256"]:
            raise ValueError(f"Local checksum mismatch: {name}")


def archive_checksum(path):
    digest=checksum(path)
    sidecar=path.with_suffix(path.suffix+".sha256")
    if sidecar.is_file():
        fields=sidecar.read_text(encoding="utf-8").strip().split(maxsplit=1)
        if len(fields)!=2 or fields[1]!=path.name or fields[0]!=digest:
            raise ValueError("ZIP SHA-256 differs from the adjacent checksum file")
    return digest


def unpack(archive, root, cap=LIMIT):
    manifest = verify_zip(archive, cap)
    entries = manifest["files"]
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    missing = []
    for n, entry in entries.items():
        target = root/n
        if root not in target.resolve().parents or target.is_symlink():
            raise ValueError(f"Unsafe local target: {n}")
        if target.exists():
            verify_files(root, {n:entry})
        else:
            missing.append(n)
    require_space(root, sum(entries[n]["bytes"] for n in missing))
    with zipfile.ZipFile(archive) as z:
        for n in missing:
            target = root/n
            target.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".receiving-", delete=False) as tmp:
                temp = Path(tmp.name)
                with z.open(n) as src:
                    shutil.copyfileobj(src, tmp, 1024*1024)
            try:
                if checksum(temp) != entries[n]["sha256"]:
                    raise ValueError(f"Incomplete transfer: {n}")
                try:
                    publish_new(temp, target)
                except FileExistsError:
                    verify_files(root, {n:entries[n]})
            finally:
                temp.unlink(missing_ok=True)
    verify_files(root, entries)
    return manifest


def folder_sources(root):
    root = root.resolve()
    return {p.relative_to(root).as_posix():allowed_source(p,root) for p in root.rglob("*")
            if p.is_file() and p != root/INDEX}


def delivery_inventory(root):
    allowed = ROOT_FILES | {
        "static/app.js", "static/site.css", "static/results-data.js", "gallery/cases.json", "predictions/test_targets.jsonl",
        "gallery/photo-sources.json", "gallery/bad_cases.json", "metrics/per_prediction.csv",
        "metrics/format_sensitivity.csv", "metrics/format_sensitivity.json", "metrics/paired_contrasts.csv",
        "metrics/paired_contrasts.json", "metrics/restoration_summary.json", "metrics/restoration_per_image.csv",
        "metrics/restoration_by_split.csv", "metrics/training_loss.csv", "metrics/training_summary.json",
        "figures/quality_comparison.png", "figures/training_loss.png", "provenance/data-selection-stats.json",
        "provenance/training-recipes.json", "provenance/data-audit.json",
    }
    for stage in STAGES:
        receipt_path = "provenance/transfers/" + stage + ".json"
        recorded = read(root/receipt_path)
        if recorded["receipt"]["stage"] != stage:
            raise ValueError(f"Missing verified stage {stage}")
        verify_files(root,recorded["files"])
        allowed.add(receipt_path)
        allowed.update(recorded["files"])
    cases = read(root/"gallery/cases.json")
    images = {int(c["image"]) for c in cases}
    ids = {c["id"] for c in cases}
    if not 1 <= len(cases) == len(images) == len(ids) <= 12:
        raise ValueError("Representative photograph inventory is invalid")
    for image in images:
        for filename in ("original.jpg","clean.png","gaussian.png","motion.png","downsample.png","jpeg.png","nlm.png","bicubic.png"):
            allowed.add(f"gallery/photos/{image}/{filename}")
    bad = read(root/"gallery/bad_cases.json")
    if len(bad) > 6:
        raise ValueError("Too many bad-case visualizations")
    for case in bad:
        name = "figures/bad_cases/" + case["id"] + "-" + case["arm"] + "-" + case["variant"] + ".png"
        if case["id"] not in ids or not re.fullmatch(r"figures/bad_cases/[A-Za-z0-9_-]+-(base|mixed|clean)-(clean|gaussian|motion|downsample|jpeg|nlm|bicubic)\.png", name) or case["file"] != name:
            raise ValueError("Bad-case figure is outside the representative selection")
        allowed.add(name)
    for optional in ("provenance/billing.json", "provenance/offline-check.json", "provenance/local-preparation.json"):
        if (root/optional).is_file():
            allowed.add(optional)
    if "provenance/processor-grids.json" in allowed:
        allowed.update({"metrics/coordinate_sensitivity.json","metrics/coordinate_sensitivity.csv","metrics/coordinate_per_prediction.csv"})
    if (root/"metrics/expression_alignment.json").exists() or (root/"metrics/expression_alignment.csv").exists():
        allowed.update({"metrics/expression_alignment.json","metrics/expression_alignment.csv"})
    return allowed


def seal(root, out, cap=LIMIT):
    root = root.resolve()
    if root in out.resolve().parents:
        raise ValueError("Place the archive beside the Results directory")
    sources = folder_sources(root)
    expected = delivery_inventory(root)
    if set(sources) != expected:
        raise ValueError(f"Unexpected files: {sorted(set(sources)-expected)}; missing: {sorted(expected-set(sources))}")
    receipt = make_zip(sources, out, "complete-results", cap)
    manifest = read_index(out, cap)
    atomic_bytes(root/INDEX,json_bytes(manifest))
    verify_files(root,manifest["files"])
    atomic_bytes(out.with_suffix(out.suffix+".sha256"),f"{receipt['sha256']}  {out.name}\n".encode())
    return receipt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    commands=ap.add_subparsers(dest="action",required=True)
    build=commands.add_parser("stage")
    build.add_argument("stage",choices=STAGES)
    build.add_argument("--project",type=Path,default=Path("."))
    build.add_argument("--archives",type=Path,required=True)
    status=commands.add_parser("status")
    status.add_argument("--project",type=Path,default=Path("."))
    pack=commands.add_parser("pack")
    pack.add_argument("--results",type=Path,default=Path("Results"))
    pack.add_argument("--output",type=Path,required=True)
    check=commands.add_parser("verify")
    check.add_argument("path",type=Path)
    for sub in (build,pack,check):
        sub.add_argument("--limit-bytes",type=int,default=LIMIT)
    a=ap.parse_args()
    if a.action=="status":
        print(json.dumps(study_status(a.project)))
    elif a.action=="stage":
        receipt=make_zip(stage_sources(a.project,a.stage),a.archives/(a.stage+".zip"),a.stage,a.limit_bytes)
        atomic_bytes(a.archives/(a.stage+".receipt.json"), json_bytes(receipt))
        print(json.dumps(receipt))
    elif a.action=="pack":
        print(json.dumps(seal(a.results,a.output,a.limit_bytes)))
    elif a.path.is_dir():
        m=read(a.path/INDEX)
        actual=set(folder_sources(a.path))
        if actual!=set(m["files"]): raise ValueError("Unlisted or missing files in Results")
        check_limit(m["files"],a.limit_bytes)
        verify_files(a.path,m["files"])
        print(f"Verified {len(actual)} local result files")
    else:
        counts=len(verify_zip(a.path,a.limit_bytes)["files"])
        archive_checksum(a.path)
        print(f"Verified {counts} archived result files")


if __name__=="__main__":
    main()
