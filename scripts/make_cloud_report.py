"""Write the Git-friendly research summary using only verified aggregate metrics."""
import argparse
import csv
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))
from restoreground.figures import plotting
from restoreground.io import readj, write
from restoreground.showcase_data import LABEL
from restoreground.showcase_report import alignment_section


def make_public(results, out):
    from result_bundle import INDEX, verify_files
    index=readj(results/INDEX)
    inputs=["metrics/experiments.json","metrics/format_sensitivity.json","metrics/paired_contrasts.json",
            "metrics/restoration_summary.json","metrics/training_summary.json","metrics/training_loss.csv",
            "provenance/configs/experiments.json","provenance/offline-check.json","figures/training_loss.png",
            "metrics/quality_iou_correlation.csv","gallery/bad_cases.json","provenance/doctor.json"]
    alignment_path="metrics/expression_alignment.json"
    if (results/alignment_path).is_file():
        inputs.append(alignment_path)
    if (results/"provenance/billing.json").is_file():
        inputs.append("provenance/billing.json")
    coordinate_path="metrics/coordinate_sensitivity.json"
    if (results/coordinate_path).is_file():
        inputs.append(coordinate_path)
    verify_files(results,{path:index["files"][path] for path in inputs})
    metrics,diag,comparisons,quality,training=[readj(results/name) for name in inputs[:5]]
    matrix=readj(results/"provenance/configs/experiments.json")
    if any(m["status"]!="COMPLETED" for m in metrics.values()) or sum(m["n"] for m in metrics.values())!=5700:
        raise ValueError("The fixed matrix must be complete before creating the repository report")
    out.mkdir(parents=True,exist_ok=True)
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    with (results/"metrics/training_loss.csv").open(encoding="utf-8",newline="") as file:
        loss=list(csv.DictReader(file))
    pyplot=plotting()
    with pyplot.rc_context({"svg.fonttype":"none","svg.hashsalt":"RestoreGround-VLM"}):
        chart,axes=pyplot.subplots(1,2,figsize=(10,3.4),constrained_layout=True)
        d={r["experiment"]:r for r in diag if r["variant"]=="all"}
        keys=list(metrics)
        positions=list(range(len(keys)))
        axes[0].bar([x-.19 for x in positions],[metrics[k]["miou"] for k in keys],width=.36,color="#00796b",label="Strict JSON (primary)")
        axes[0].bar([x+.19 for x in positions],[d[k]["fence_miou"] for k in keys],width=.36,color="#ad8550",label="Single-fence diagnostic")
        axes[0].set(xticks=positions,xticklabels=keys,ylabel="mIoU",ylim=(0,1),title="Fixed test matrix")
        for arm,color in (("clean","#a45a33"),("mixed","#007c73")):
            valid=[r for r in loss if r["arm"]==arm and r["kind"]=="eval_loss"]
            axes[1].plot([int(r["step"]) for r in valid],[float(r["value"]) for r in valid],
                         marker="o",markersize=3,color=color,label=arm)
        axes[1].set(xlabel="Optimizer step",ylabel="Loss",title="Held-out validation")
        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(axis="y",alpha=.18)
        svg=figures/"cloud-results.svg"
        chart.savefig(svg,metadata={"Date":None})
        pyplot.close(chart)
        write(svg,"\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n")
    lines=["# 云端实验报告","","状态为 **COMPLETED**。在单张 RTX 4090 上，固定版本的 Qwen2.5-VL-3B-Instruct 完成 Base、Clean-only LoRA、Mixed LoRA 三组实验。测试共 300 条指代表达、86 张照片、5,700 条原始生成。两组正式训练各用相同 1,500 条表达并训练一轮。","",
           "![固定测试集 mIoU 与独立验证集 loss](figures/cloud-results.svg)","","## 固定测试集","",
           "主结果按单个严格 JSON 对象评分，所有测试表达均入分母。验证阶段提前记录了仅去除一对完整外围栏的格式诊断。两列 mIoU 都由相同原始回复重算。","",
           "|实验|模型与图像输入|条数|严格 mIoU|IoU@0.5|格式合法率|围栏诊断 mIoU|","|---|---|---:|---:|---:|---:|---:|"]
    for key,row in metrics.items():
        arm,variants=matrix[key]
        name=arm+" · "+"、".join(LABEL[v] for v in variants)
        lines.append(f"|{key}|{name}|{row['n']}|{row['miou']:.4f}|{row['iou_at_50']:.4f}|{row['format_validity']:.4f}|{d[key]['fence_miou']:.4f}|")
    if coordinate_path in inputs:
        lines.extend(["","## 输出坐标单位","","检查 Base 回复后提出一项探索性分析，将同一批原始整数统一解释为处理后画布像素。每张图的尺寸都通过实际 Qwen 图像处理器测量。所有实验沿用相同分母，每条回复只使用一种预定换算，越界或无效均计零。官方模型说明采用实际图像尺度定位。[Qwen2.5-VL 官方说明](https://qwenlm.github.io/blog/qwen2.5-vl/)","",
                      "|实验|严格 mIoU|仅去围栏 mIoU|按处理后像素 mIoU|画布内合法框 / 预测数|","|---|---:|---:|---:|---:|"])
        coords=readj(results/coordinate_path)
        for row in coords:
            if row["variant"]=="all":
                lines.append(f"|{row['experiment']}|{row['strict_miou']:.4f}|{row['fence_only_miou']:.4f}|{row['pixel_miou']:.4f}|{row['in_bounds']} / {row['n']}|")
        raw=next(row for row in coords if row["experiment"]=="E1" and row["variant"]=="all")
        lines.extend(["",f"对同一批底座干净图回复，仅去外围栏得到 mIoU {raw['fence_only_miou']:.4f}，按处理后像素解释得到 {raw['pixel_miou']:.4f}。微调相对底座的严格分数变化同时包含格式与单位遵从度，无法完全归因于视觉定位能力改善。像素解读属于事后诊断。"])
    if alignment_path in inputs:
        lines.extend(alignment_section(readj(results/alignment_path)))
    lines.extend(["","## 配对效应","","ΔIoU 按同一表达与输入配对。95% 区间从照片级聚类自助法的 2,000 次重采样计算，保留同照片各表达的相关性。","",
                  "|条件变化|配对条数|平均 ΔIoU|95% 区间|提高 / 持平 / 降低|","|---|---:|---:|---:|---:|"])
    labels={"mixed_vs_clean_clean":"Clean-only → Mixed，干净","mixed_vs_clean_degraded":"Clean-only → Mixed，四种退化",
            "base_nlm":"Base，高斯 → NLM","base_bicubic":"Base，低分 → Bicubic",
            "mixed_nlm":"Mixed，高斯 → NLM","mixed_bicubic":"Mixed，低分 → Bicubic"}
    for c in comparisons["contrasts"]:
        lines.append(f"|{labels[c['contrast']]}|{c['n']}|{c['mean_delta_iou']:+.4f}|[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]|{c['higher']} / {c['equal']} / {c['lower']}|")
    lines.extend(["","## 复原质量与定位","","以下均针对同一组 86 张测试照片。","",
                  "|图像条件|平均 PSNR / dB|平均 SSIM|","|---|---:|---:|"])
    for name in ("gaussian","nlm","downsample","bicubic","motion","jpeg"):
        row=quality["variants"][name]
        lines.append(f"|{LABEL[name]}|{row['mean_psnr_db']:.3f}|{row['mean_ssim']:.4f}|")
    with (results/"metrics/quality_iou_correlation.csv").open(encoding="utf-8",newline="") as file:
        corr=list(csv.DictReader(file))
    for arm in ("base","mixed"):
        parts=[]
        for v in ("nlm","bicubic"):
            rows={r["metric"]:r["pearson_vs_mean_delta_iou"] for r in corr if r["arm"]==arm and r["variant"]==v}
            coefs=[f"{float(rows[k]):+.3f}" if rows[k] else "未定义" for k in ("d_psnr","d_ssim")]
            parts.append(LABEL[v]+" 为 "+" / ".join(coefs))
        lines.append("\n"+arm+" 组中，按照片聚合的 ΔPSNR、ΔSSIM 与 ΔIoU 的 Pearson r 分别为以下值。"+"，".join(parts)+"。")
    lines.extend(["","## 训练与模型选择","","同一验证集有 300 条表达，干净与四种退化各 60 条。每 25 个优化步及最后一步评估验证 loss。表中显存为 PyTorch 实测分配峰值，固定测试使用最后一步版本。","",
                  "|训练组|步数|Adapter 参数量|训练时长 / 分|显存峰值 / GiB|最佳步|最佳验证 loss|","|---|---:|---:|---:|---:|---:|---:|"])
    for arm,t in training.items():
        lines.append(f"|{arm}|{t['steps']}|{t['adapter_elements']:,}|{t['seconds']/60:.1f}|{t['peak_bytes']/2**30:.2f}|{t['best_step']}|{t['best_loss']:.4f}|")
    if "provenance/billing.json" in inputs:
        lines.append("\n"+readj(results/"provenance/billing.json")["report_text"])
    bad=readj(results/"gallery/bad_cases.json")
    lines.extend(["","## 失败样本与适用范围","",
                  f"私有离线展示含 {len(bad)} 张失败对照图。下面的样本 ID 可在展示页中直接搜索。公开报告保留样本编号和实测指标，原始照片与逐条生成在独立成果包内。","",
                  "|样本|模型|输入|主状态|IoU|","|---|---|---|---|---:|"])
    for r in bad:
        lines.append(f"|{r['id']}|{r['arm']}|{LABEL[r['variant']]}|{r['status']}|{r['iou']:.4f}|")
    lines.extend(["","结论仅覆盖官方 UMD 子集、单次训练种子和本配置的图像尺寸。带围栏的合法坐标可能在严格主指标中计零。测试只含正例，无法估计无目标输入的误报率。Bicubic 属于插值超分，生成式超分的纹理误导效应未经过固定测试矩阵评测。","",
                  "完整实验报告、原始回复、训练日志、Adapter 和离线可交互示例随私有 Results 包交付。可按手册在本地核验归档和逐文件 SHA-256。[运行与回传手册](../CLOUD_RUNBOOK.md) · [数据与模型来源](../DATASETS_AND_LICENSES.md)",""])
    write(out/"CLOUD_RESULTS.md","\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=PROJECT/"Results")
    p.add_argument("--output",type=Path,default=PROJECT/"reports")
    args=p.parse_args()
    make_public(args.results,args.output)
