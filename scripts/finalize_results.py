"""Build the local exhibit, open it offline, and seal evidence that it is safe to stop the rental."""
import argparse
import json
import os
from pathlib import Path

from build_results import PROJECT, build, update_report
from check_showcase import check as browser_check
from package_cloud import scan
from result_bundle import INDEX, STAGES, checksum, delivery_inventory, folder_sources, read, require_space, seal, verify_files, verify_lora_weights, verify_zip
from restoreground.io import Guard, now, rows, writej


def finalize(project, results, output, evidence, report_only=False, browser_channel="msedge"):
    project,results,output,evidence = (p.resolve() for p in (project,results,output,evidence))
    os.chdir(project)
    Guard("verify_local_cloud_results").check()
    free_before = require_space(results,0)
    if report_only:
        update_report(project,results)
        offline = read(results/"provenance/offline-check.json")
        if offline["split"]!="test" or offline["predictions"]!=5700 or not offline["network_disabled"]:
            raise ValueError("The full offline exhibit needs a successful browser check")
    else:
        build(project,results)
        browser_check(results,browser_channel,evidence)
        offline = read(evidence/"offline-check.json")
        writej(results/"provenance/offline-check.json",offline)
    # Count verified raw JSONL again independently of the UI and tabular summaries.
    counts = {a:sum(1 for _ in rows(results/f"predictions/{a}.jsonl")) for a in ("base","clean","mixed")}
    if counts!={"base":2100,"clean":1500,"mixed":2100}:
        raise ValueError(f"The fixed test grid is incomplete: {counts}")
    versions={}
    adapters={}
    for arm in ("clean","mixed"):
        rec=read(results/f"models/{arm}/versions.json")
        versions[arm]=rec["versions"]
        for v in versions[arm].values():
            d=results/f"models/{arm}"/v["directory"]
            if checksum(d/"adapter_model.safetensors")!=v["sha256"] or not (d/"adapter_config.json").is_file():
                raise ValueError(f"Incomplete {arm} adapter version")
            adapters[d.relative_to(results).as_posix()]=verify_lora_weights(d/"adapter_model.safetensors")
    text_files=0
    for file in folder_sources(results).values():
        if file.suffix.lower() not in {".png",".jpg",".safetensors"}:
            scan(file)
            text_files+=1
    receipt=seal(results,output)
    archive_index=verify_zip(output)
    file_index=read(results/INDEX)
    if archive_index!=file_index or set(file_index["files"])!=set(folder_sources(results)) or set(file_index["files"])!=delivery_inventory(results):
        raise ValueError("ZIP and extracted Results inventories differ")
    verify_files(results,file_index["files"])
    phases = [read(results/f"provenance/transfers/{s}.json")["receipt"] for s in STAGES]
    disk_total = sum(f.stat().st_size for f in results.rglob("*") if f.is_file())
    summary=dict(verified_utc=now(),verified_on="local",archive=receipt,folder_bytes_including_manifest=disk_total,
                 local_folder_plus_zip_bytes=disk_total+receipt["archive_bytes"],
                 transferred_archive_bytes=sum(p["archive_bytes"] for p in phases),stage_count=len(phases),
                 free_before_finalization_bytes=free_before,verified_predictions=counts,versions=versions,
                 adapter_tensor_inventories=adapters,screened_text_files=text_files,offline_browser_check=offline)
    evidence.mkdir(parents=True,exist_ok=True)
    writej(evidence/"delivery-verified.json",summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=PROJECT)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,default=Path("runs/offline-check"))
    parser.add_argument("--browser-channel",default="msedge")
    parser.add_argument("--report-only",action="store_true",help="Reuse verified exhibit after adding final billing evidence; use a fresh output name")
    args=parser.parse_args()
    finalize(args.project,args.results or args.project/"Results",args.output,args.evidence,args.report_only,args.browser_channel)
