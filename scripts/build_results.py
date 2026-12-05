"""Build the offline interview exhibit from verified cloud outputs and representative local images."""
import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))

from result_bundle import LIMIT, STAGES, require_space, verify_files
from restoreground.comparisons import comparisons, expression_alignment
from restoreground.coordinate_diagnostic import apply_diagnostic
from restoreground.evaluation import csv_file
from restoreground.io import Guard, readj, rows, sha, write, write_rows, writej
from restoreground.selection import validation_recipe
from restoreground.showcase_data import analyze, choose_cases, copy_checked, materialize_gallery
from restoreground.showcase_report import failure_gallery, make_report, render_html_report, training_figures


def install_assets(results):
    templates=Path(__file__).resolve().parent/"showcase_assets"
    for name,target in (("index.html","index.html"),("site.css","static/site.css"),("app.js","static/app.js")):
        write(results/target,(templates/name).read_text(encoding="utf-8"))


def write_display_data(results,data):
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    for a,b in (("<",r"\u003c"),(">",r"\u003e"),("&",r"\u0026"),("\u2028",r"\u2028"),("\u2029",r"\u2029")):
        encoded=encoded.replace(a,b)
    write(results/"static/results-data.js","window.RESTOREGROUND = "+encoded+";\n")


def verify_training_inputs(results,views):
    recipe=readj("reports/local/recipes.json")
    for name,digest in recipe["manifest_sha256"].items():
        if sha(Path("data/manifests")/name)!=digest:
            raise ValueError(f"Frozen local training/evaluation manifest differs: {name}")
    seed=readj(results/"provenance/configs/model.json")["seed"]
    heldout=validation_recipe(rows("data/manifests/val.jsonl"),views,seed)
    selected=[{"sample_id":r["sample_id"],"variant":r["variant"]} for r in heldout]
    for arm in ("clean","mixed"):
        run=readj(results/f"training/{arm}/run.json")
        if run["source_sha256"]!=recipe["manifest_sha256"][f"sft_{arm}.jsonl"]:
            raise ValueError(f"Cloud training inputs disagree with the local recipe for {arm}")
        if readj(results/f"training/{arm}/validation-selection.json")["recipe"]!=selected:
            raise ValueError(f"Unmatched held-out validation recipe for {arm}")
    copy_checked("reports/local/recipes.json",results/"provenance/training-recipes.json")
    copy_checked("reports/local/data.json",results/"provenance/data-audit.json")


def local_preparation(results):
    """Keep small measured hardware and single-image records without exporting host paths or model weights."""
    environment=Path("runs/logs/environment.json")
    resources=Path("runs/logs/resources.jsonl")
    if not environment.is_file() or not resources.is_file():
        return
    env=readj(environment)
    memory=[r["available_ram"] for r in rows(resources) if r["task"] in {"data","paired_images","real_image_smoke"}]
    gpu=env.get("gpu","")
    hardware=dict(cpu=env["cpu"]["Name"].strip(), ram_bytes=env["os"]["TotalVisibleMemorySize"]*1024,
                  image_pipeline_min_available_bytes=min(memory) if memory else None)
    if isinstance(gpu,str):
        hardware["gpu"]=", ".join(col.strip() for col in gpu.split(",")[:2])
    lock=Path("requirements-local.lock")
    versions=dict(line.strip().split("==",1) for line in lock.read_text(encoding="utf-8").splitlines() if "==" in line)
    smoke=[]
    for arm in ("nafnet","realesr"):
        source=Path("reports/local/pretrained")/arm/"result.json"
        if source.is_file():
            obs=readj(source)
            smoke.append({k:obs[k] for k in ("model","usage","split","image_id","source_size","native_output_size",
                                              "device","forward_seconds","degraded","restored","weights_sha256")})
    prep=dict(hardware=hardware,local_torch=versions.get("torch"),pretrained_smoke=smoke)
    junit=Path("runs/logs/showcase-tests.xml")
    if junit.is_file():
        suite=ET.parse(junit).find("testsuite")
        if suite is not None:
            prep["unit_tests"]={k:int(suite.get(k,"0")) for k in ("tests","errors","failures","skipped")}
    writej(results/"provenance/local-preparation.json",prep)


def build(project,results):
    os.chdir(project)
    resources=Guard("build_offline_results")
    resources.check()
    for stage in STAGES:
        r=readj(results/"provenance/transfers"/(stage+".json"))
        if r["receipt"]["stage"]!=stage: raise ValueError(f"Invalid cloud receipt: {stage}")
        verify_files(results,r["files"])
    samples,views,records,experiments,diagnostic=analyze(results)
    fields=("sample_id","image_id","expression","width","height","bbox_1000")
    write_rows(results/"predictions/test_targets.jsonl",({k:s[k] for k in fields} for s in samples.values()))
    verify_training_inputs(results,views)
    local_preparation(results)
    coordinates=apply_diagnostic(results,samples,views,records)
    alignment=expression_alignment(samples,records)
    csv_file(results/"metrics/expression_alignment.csv",alignment)
    writej(results/"metrics/expression_alignment.json",alignment)
    contrasts=comparisons(results,samples,records)
    cases=choose_cases(records,samples)
    sources=[]
    for case in cases:
        row=samples[case["id"]]
        sources.append(Path(row["original"]))
        sources.extend(Path(view["path"]) for (img,v),view in views.items() if img==row["image_id"])
    extra=sum(p.stat().st_size for p in set(sources))
    have=sum(p.stat().st_size for p in results.rglob("*") if p.is_file())
    require_space(results,extra+48_000_000)
    if have+extra+48_000_000>LIMIT and not (results/"static/results-data.js").exists():
        raise ValueError("Not enough space in the 2 GB result package for the representative assets")
    resources.check()
    photos=materialize_gallery(results,cases,samples,views)
    for src,dst in (("quality.json","metrics/restoration_summary.json"),
                    ("per_image_quality.csv","metrics/restoration_per_image.csv"),
                    ("quality_by_split.csv","metrics/restoration_by_split.csv"),
                    ("quality_comparison.png","figures/quality_comparison.png")):
        copy_checked(Path("reports/local")/src,results/dst)
    copy_checked("data/manifests/selection_stats.json",results/"provenance/data-selection-stats.json")
    resources.check()
    training=training_figures(results)
    bad=failure_gallery(results,cases,samples,photos,records)
    quality=readj(results/"metrics/restoration_summary.json")
    make_report(results,experiments,diagnostic,training,bad,cases,quality,samples,contrasts)
    render_html_report(results)
    cfg=readj(results/"provenance/configs/model.json")
    data=dict(project="RestoreGround-VLM",dataset="RefCOCOg / UMD",split="test",preview=False,
              model=cfg["id"],revision=cfg["revision"],experiments=experiments,diagnostic=diagnostic,
              training=training,quality=quality["variants"],contrasts=contrasts,coordinates=coordinates,
              cases=cases,photos=photos,bad=bad,records=records,
              samples={k:dict(image=v["image_id"],expression=v["expression"],width=v["width"],height=v["height"],
                              gt=v["bbox_1000"]) for k,v in samples.items()})
    install_assets(results)
    write_display_data(results,data)
    text=f"""# RestoreGround-VLM 离线成果

双击 index.html 打开展示。样本对照包含 {len(cases)} 张代表照片及其已校验的原图和各模型输入，预测列表可搜索全部 {len(records):,} 条固定测试集生成。页面可离线打开，图片、样式和交互脚本随包保存。运行展示只需现代浏览器。

- models/ 保存两组最后一步与验证集最优的 LoRA Adapter。每组 versions.json 指明步骤、权重 SHA-256、目录和固定测试采用的版本。相同权重共用一个目录。
- training/ 保存完整训练参数、日志、候选 checkpoint 索引和推理进度。可续训的 optimizer 与中间 checkpoint 保存在云端数据盘。
- predictions/ 保存原始模型回复及其样本身份、实际输入、时延和版本。validation.jsonl 属于试跑，base、clean、mixed 三份 JSONL 属于正式测试集。test_targets.jsonl 提供 300 条测试表达、GT 和原图尺寸，按 sample_id 与预测连接即可独立复算。
- metrics/ 保存逐条 IoU、汇总 mIoU、PSNR、SSIM、分桶、相关性、损失和输出格式诊断。metrics/bad_cases.json 保留云端初选记录，其中的图片路径相对于云端工程。离线展示使用的失败样例和本地路径见 gallery/bad_cases.json。
- gallery/ 保存代表照片、退化与复原输入及其来源。同一照片的其他测试表达复用这些图片。figures/ 保存可直接展示的图表和代表性失败样例。
- provenance/transfers/ 保存从云端接收的原始归档与各文件哈希。MANIFEST.json 列出最终包内文件大小与 SHA-256。

在项目根目录使用 Python 3.11 运行 python scripts/result_bundle.py verify Results 检查本机文件。使用 python scripts/result_bundle.py verify ../RestoreGround-VLM-Results.zip 检查 ZIP。原始 Flickr 照片链接与 CC BY 2.0 许可逐图记录在 gallery/photo-sources.json。Qwen 底座版本记录在 provenance/configs/model.json。

[实验报告网页](report.html) · [报告 Markdown](EXPERIMENT_REPORT.md)
"""
    write(results/"README.md",text)
    size=sum(p.stat().st_size for p in results.rglob("*") if p.is_file())
    if size>LIMIT: raise ValueError("Final Results folder exceeds 2 GB")
    print(json.dumps(dict(records=len(records),cases=len(cases),bad_cases=len(bad),folder_bytes=size)))


def update_report(project,results):
    os.chdir(project)
    samples={r["sample_id"]:r for r in rows("data/manifests/test.jsonl")}
    make_report(results,readj(results/"metrics/experiments.json"),readj(results/"metrics/format_sensitivity.json"),
                readj(results/"metrics/training_summary.json"),readj(results/"gallery/bad_cases.json"),
                readj(results/"gallery/cases.json"),readj(results/"metrics/restoration_summary.json"),
                samples,readj(results/"metrics/paired_contrasts.json")["contrasts"])
    render_html_report(results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=PROJECT)
    parser.add_argument("--results",type=Path,default=None)
    parser.add_argument("--report-only",action="store_true",help="Update report from measured outputs, e.g. after final billing")
    args=parser.parse_args()
    project=args.project.resolve()
    (update_report if args.report_only else build)(project,(args.results or project/"Results").resolve())
