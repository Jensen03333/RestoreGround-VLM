"""Generate interview figures and an experiment report from transferred records."""
import csv
import json
import math
from pathlib import Path
import statistics

from .evaluation import csv_file
from .figures import plotting, strip
from .io import readj, rows, write, writej
from .showcase_data import LABEL, RESTORES


def stored_adapter_elements(path):
    with path.open("rb") as f:
        n=int.from_bytes(f.read(8),"little")
        if not 0<n<=8_000_000: raise ValueError("Invalid adapter safetensors header")
        header=json.loads(f.read(n))
    return sum(math.prod(v["shape"]) for k,v in header.items() if k!="__metadata__")


def training_figures(results):
    logs=[]
    summaries={}
    for arm in ("clean","mixed"):
        d=results/"training"/arm
        fin=readj(d/"finished.json")
        versions=readj(results/f"models/{arm}/versions.json")
        best=readj(d/"best-checkpoint.json")
        actual=readj(d/"trainer_state.json")
        if actual["global_step"]!=fin["global_step"] or best["final_step"]!=fin["global_step"]:
            raise ValueError(f"Finished training step mismatch for {arm}")
        for row in actual["log_history"]:
            for key in ("loss","eval_loss"):
                if key in row:
                    value=float(row[key])
                    if not math.isfinite(value): raise ValueError("Nonfinite loss in finished run")
                    logs.append(dict(arm=arm,step=int(row["step"]),kind=key,value=value))
        summaries[arm]=dict(arm=arm,examples=fin["examples"],steps=fin["global_step"],train_loss=fin["metrics"]["train_loss"],
            seconds=fin["metrics"]["train_runtime"],peak_bytes=fin["peak_allocated_bytes"],
            reserved_bytes=fin["peak_reserved_bytes"],best_step=best["best_step"],best_loss=versions["best_validation_loss"],
            versions=versions["versions"],validation_n=len(readj(d/"validation-selection.json")["recipe"]),
            adapter_elements=stored_adapter_elements(results/f"models/{arm}/final/adapter_model.safetensors"))
    csv_file(results/"metrics/training_loss.csv",logs)
    writej(results/"metrics/training_summary.json",summaries)
    plt=plotting()
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),constrained_layout=True)
    for arm,color,label in (("clean","#a45a33","Clean-only LoRA"),("mixed","#007c73","Mixed LoRA")):
        for ax,kind in zip(axes,("loss","eval_loss")):
            values=[r for r in logs if r["arm"]==arm and r["kind"]==kind]
            if not values: raise ValueError(f"Missing measured {kind} for {arm}")
            ax.plot([r["step"] for r in values],[r["value"] for r in values],color=color,lw=1.25,
                    marker="o" if kind=="eval_loss" else None,ms=3.5,label=label)
        best=summaries[arm]
        axes[1].scatter([best["best_step"]],[best["best_loss"]],color=color,marker="*",s=95,zorder=5)
    for ax,title in zip(axes,("Training loss","Held-out validation loss")):
        ax.set(title=title,xlabel="Optimizer step",ylabel="Loss")
        ax.grid(axis="y",alpha=.18)
        ax.legend(fontsize=8)
    fig.savefig(results/"figures/training_loss.png",dpi=165)
    plt.close(fig)
    return summaries


def failure_gallery(results,cases,samples,photos,records):
    lookup={(r["id"],r["arm"],r["v"]):r for r in records}
    chosen=[]
    for case in cases:
        sid=case["id"]
        candidates=[r for r in records if r["id"]==sid and r["iou"]<.5]
        if not candidates: continue
        focused=lookup.get((sid,case["arm"],case["focus"]))
        if focused and focused["iou"]<.5 and (focused["box"] or case["category"] in {"格式","坐标"}):
            sample=focused
        else:
            sample=min(candidates,key=lambda r:(r["box"] is None,r["iou"],r["arm"],r["v"]))
        chosen.append((case,sample))
    chosen.sort(key=lambda x:(x[0]["category"] not in {"失败","格式","配对变化"},x[1]["iou"],x[1]["id"]))
    data=[]
    for case,r in chosen[:6]:
        sid=r["id"]
        ref=samples[sid]
        images=photos[str(ref["image_id"])]["views"]
        variant={"nlm":"gaussian","bicubic":"downsample"}.get(r["v"],r["v"])
        order=list(dict.fromkeys(["clean",variant]+([RESTORES[variant]] if variant in RESTORES else [])))
        labels,boxes=[],[]
        for v in order:
            pred=lookup.get((sid,r["arm"],v))
            labels.append(v+(f" | IoU {pred['iou']:.3f}" if pred else " | not evaluated"))
            boxes.append([(ref["bbox_1000"],"#20a974"),(pred["box"] if pred else None,"#ea7528")])
        rel=f"figures/bad_cases/{sid}-{r['arm']}-{r['v']}.png"
        strip([results/images[v]["path"] for v in order],labels,results/rel,boxes=boxes,
              caption=f"{sid} | {r['arm']} | Green: ground truth, orange: strictly valid prediction. {ref['expression']}")
        gt=ref["bbox_1000"]
        if r["box"]:
            bx=r["box"]
            dx=(bx[0]+bx[2]-gt[0]-gt[2])/20
            dy=(bx[1]+bx[3]-gt[1]-gt[3])/20
            ratio=(bx[2]-bx[0])*(bx[3]-bx[1])/((gt[2]-gt[0])*(gt[3]-gt[1]))
            finding=f"预测中心相对 GT 的水平和垂直偏移为图宽的 {dx:+.1f}% 与图高的 {dy:+.1f}%，预测框面积为 GT 的 {ratio:.2f} 倍。"
        elif r["wrapped"] and r["alt_box"]:
            finding=f"原回答有完整 JSON 围栏。主解析器未取得框，单层去围栏后的 IoU 为 {r['alt_iou']:.3f}。"
        else:
            finding=f"主解析状态为 {r['status']}，没有可评分的预测框。"
        if case["category"]=="坐标" and r.get("pixel_box"):
            finding+=f" 把同一组原始整数按实际处理画布 {r['grid'][0]}×{r['grid'][1]} 的像素解释时，IoU 为 {r['pixel_iou']:.3f}。"
        if variant in RESTORES:
            restored=RESTORES[variant]
            a,b=lookup.get((sid,r["arm"],variant)),lookup.get((sid,r["arm"],restored))
            if a and b:
                finding+=f" 同图 {LABEL[variant]} 与 {LABEL[restored]} 的严格 IoU 分别为 {a['iou']:.3f} 和 {b['iou']:.3f}。"
        data.append(dict(file=rel,id=sid,arm=r["arm"],variant=r["v"],status=r["status"],iou=r["iou"],
                         diagnostic_iou=r["alt_iou"],gt=gt,predicted=r["box"],expression=ref["expression"],finding=finding))
    writej(results/"gallery/bad_cases.json",data)
    return data


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))


def fmt(x,digits=4):
    return "—" if x is None or x=="" else f"{float(x):.{digits}f}"


def alignment_section(rows):
    lines=["","## 同图更换指代表达","",
           "这项探索性核对使用已有的干净图回复，选取包含至少两个不同标注框的测试照片。每个预测分别与所指目标、同图其余各目标计算 IoU。无效回复在两侧均计零。同一目标的多条表达先取均值，再依次对目标和照片等权平均。因此，在每张照片上始终给出同一个框的模型，两列得分相等。","",
           "|模型|坐标解析|照片|目标框|表达 / 有效框|所指目标 IoU|同图其余目标 IoU|差值|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        label="严格主口径" if row["policy"]=="strict" else "处理后像素（事后）"
        lines.append(f"|{row['arm']}|{label}|{row['photos']}|{row['targets']}|{row['expressions']} / {row['located']}|"
                     f"{fmt(row['matched_iou'])}|{fmt(row['other_iou'])}|{fmt(row['mean_gap'])}|")
    lines.extend(["","正差值表示预测更贴近该表达标注的目标。这项核对使用已标注目标，单靠它无法判断模型利用了哪些词、视觉区域或数据先验。"])
    return lines


def make_report(results,table,diagnostic,training,bad_cases,cases,quality,samples,contrasts):
    breakrows=csv_rows(results/"metrics/breakdowns.csv")
    corr=csv_rows(results/"metrics/quality_iou_correlation.csv")
    paired=csv_rows(results/"metrics/paired_changes.csv")
    matrix=readj(results/"provenance/configs/experiments.json")
    cfg=readj(results/"provenance/configs/model.json")
    recipes=readj(results/"provenance/training-recipes.json")
    doctor=readj(results/"provenance/doctor.json")
    guard=readj(results/"provenance/budget.json")
    warm=readj(results/"training/validation/overfit/finished.json")
    protocol=readj(results/"provenance/format-sensitivity-protocol.json") if (results/"provenance/format-sensitivity-protocol.json").is_file() else {}
    variants={r["variant"]:r for r in quality["variants"].values()}
    reg=[r for r in diagnostic if r["variant"]=="all"]
    n=sum(r["n"] for r in table.values())
    original_count=len({r["image_id"] for r in samples.values()})
    lines=["# RestoreGround-VLM 实验报告","",
           f"在 {original_count} 张测试照片的 {len(samples)} 条指代表达上，三个模型在冻结的 E1–E9 矩阵中共产生 {n:,} 条真实预测。以下主结果使用正式训练的最后一步 Adapter。","",
           "## 数据与实验口径","",
           "使用 RefCOCOg 的 UMD 图像级划分。训练、验证、测试各 1,500、300、300 条表达，对应 407、77、86 张唯一照片。照片来自 COCO 2014 中许可标识为 4 的子集，图像 ID 和原图 SHA-256 均无跨划分交集。边框按 XYXY 归一化为 0–1000 整数。干净输入最长边 320 像素。每种退化按原图固定一种强度，三个档位用于跨图分桶。","",
           "推理采用 batch 1、greedy 解码、最多 96 个新 token。主指标要求完整回复符合 JSON 契约。无效格式、未找到和不确定均在 mIoU 与 IoU@0.5 的分母中保留并计零。中心误差使用原图对角线归一化，仅统计合法定位框。延迟包括图片读取、处理、生成、解码与 GPU 同步。","",
           "## 固定测试集主结果","",
           "|实验|模型与输入|预测数|mIoU|IoU@0.5|格式合法率|中心误差 / 有效框数|延迟中位 / P95（秒）|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for e,row in table.items():
        arm,vs=matrix[e]
        desc=arm+" · "+"、".join(LABEL[v] for v in vs)
        lines.append(f"|{e}|{desc}|{row['n']:,}|{fmt(row['miou'])}|{fmt(row['iou_at_50'])}|{fmt(row['format_validity'])}|{fmt(row['mean_center_error'])} / {row['center_n']}|{fmt(row['median_latency_s'],2)} / {fmt(row['p95_latency_s'],2)}|")
    lines.extend(["","![九项实测定位结果](figures/grounding_iou.png)","","## 退化、复原和微调对照","",
                  "|模型|干净|高斯噪声|运动模糊|降采样|JPEG|NLM|Bicubic|","|---|---:|---:|---:|---:|---:|---:|---:|"])
    degradation_notes=[]
    for arm in ("base","clean","mixed"):
        by={r["value"]:float(r["miou"]) for r in breakrows if r["group"]=="variant" and matrix[r["experiment"]][0]==arm}
        order=("clean","gaussian","motion","downsample","jpeg","nlm","bicubic")
        lines.append("|"+arm+"|"+"|".join(fmt(by.get(v)) for v in order)+"|")
        low=min(by[v] for v in ("gaussian","motion","downsample","jpeg"))
        tied=[LABEL[v] for v in ("gaussian","motion","downsample","jpeg") if math.isclose(by[v],low,abs_tol=1e-12)]
        degradation_notes.append(f"{arm} 组在四种退化中最低的是{'、'.join(tied)}，其严格 mIoU 为 {low:.4f}，与该组干净输入相差 {low-by['clean']:+.4f}。")
    lines.extend(["",*degradation_notes,"",
                  f"Mixed 相对 Clean-only 的严格 mIoU 差值在干净域为 {table['E7']['miou']-table['E5']['miou']:+.4f}，在四种退化合并后为 {table['E8']['miou']-table['E6']['miou']:+.4f}。空格对应矩阵外的组合。","",
        "![两种等样本预算 LoRA 的对照](figures/clean_vs_mixed.png)","",
        "|模型 / 复原|配对表达数|均值 ΔIoU|相关照片数|ΔPSNR 与 ΔIoU 的 Pearson r|ΔSSIM 与 ΔIoU 的 Pearson r|",
        "|---|---:|---:|---:|---:|---:|"])
    for arm in ("base","mixed"):
        for v in ("nlm","bicubic"):
            pp=[float(r["d_iou"]) for r in paired if r["arm"]==arm and r["variant"]==v]
            cr={r["metric"]:r for r in corr if r["arm"]==arm and r["variant"]==v}
            if pp and cr:
                lines.append(f"|{arm} / {LABEL[v]}|{len(pp)}|{statistics.mean(pp):+.4f}|{cr['d_ssim']['images']}|{fmt(cr['d_psnr']['pearson_vs_mean_delta_iou'])}|{fmt(cr['d_ssim']['pearson_vs_mean_delta_iou'])}|")
    lines.extend(["","NLM 对应同图的高斯噪声输入，Bicubic 对应同一低分辨率图的最近邻展示。相关计算先在同张照片内平均各表达的 ΔIoU，再跨照片求相关。常量序列的相关系数无法定义。","",
        "|测试图像条件|唯一照片|平均 PSNR（dB）|平均 SSIM|","|---|---:|---:|---:|"])
    for v in ("gaussian","nlm","downsample","bicubic","motion","jpeg"):
        q=variants[v]
        lines.append(f"|{LABEL[v]}|{q['images']}|{fmt(q['mean_psnr_db'],3)}|{fmt(q['mean_ssim'])}|")
    lines.extend(["","![配对图像质量](figures/quality_comparison.png)","",
           "## 同图配对差值与不确定性","",
           "每条指令只与自身在另一条件下的评分配对。区间以照片为簇进行 2,000 次有放回重采样，取表达级平均差值的 2.5% 和 97.5% 分位数，种子为 42。该区间描述本测试集有限照片引入的抽样变动。训练种子和数据子集只有一组。","",
           "|前后条件|表达与输入配对数|照片数|平均 ΔIoU|95% 聚类区间|提高 / 持平 / 降低|",
           "|---|---:|---:|---:|---:|---:|"])
    names={"mixed_vs_clean_clean":"Clean-only → Mixed，干净","mixed_vs_clean_degraded":"Clean-only → Mixed，四类退化",
           "base_nlm":"Base，高斯 → NLM","base_bicubic":"Base，降采样 → Bicubic",
           "mixed_nlm":"Mixed，高斯 → NLM","mixed_bicubic":"Mixed，降采样 → Bicubic"}
    for c in contrasts:
        lines.append(f"|{names[c['contrast']]}|{c['n']}|{c['images']}|{c['mean_delta_iou']:+.4f}|[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]|{c['higher']} / {c['equal']} / {c['lower']}|")
    for arm in ("base","mixed"):
        for v in ("nlm","bicubic"):
            subset=[r for r in paired if r["arm"]==arm and r["variant"]==v and r["d_psnr"] and
                    float(r["d_psnr"])>0 and float(r["d_ssim"])>0]
            if subset:
                lower=sum(float(r["d_iou"])<0 for r in subset)
                equal=sum(float(r["d_iou"])==0 for r in subset)
                lines.append(f"\n{arm} / {LABEL[v]} 中，PSNR 和 SSIM 同时提高的 {len(subset)} 条表达里，严格 IoU 降低 {lower} 条、持平 {equal} 条、提高 {len(subset)-lower-equal} 条。")
    registration=(f"诊断规则登记时已有 {protocol['fixed_test_predictions_at_recording']} 条正式测试预测。"
                  if "fixed_test_predictions_at_recording" in protocol else "本次运行未提供诊断规则登记时的测试计数。")
    lines.extend(["","## 输出格式敏感性","",
           "验证生成中出现了以 Markdown 围栏包装的 JSON。"+registration+"诊断仅移除包住完整答案的一对空标签或 json 标签围栏，再使用相同解析器、坐标约定和分母。两种口径都从同一份原始回复重算。","",
           "|实验|原始围栏数|去围栏后新增合法数|严格 mIoU|去围栏 mIoU|去围栏 IoU@0.5|","|---|---:|---:|---:|---:|---:|"])
    for r in reg:
        lines.append(f"|{r['experiment']}|{r['single_fenced']}|{r['valid_after_unwrap']}|{fmt(r['strict_miou'])}|{fmt(r['fence_miou'])}|{fmt(r['fence_iou_at_50'])}|")
    coordinate_file=results/"metrics/coordinate_sensitivity.json"
    if coordinate_file.is_file():
        scope=results/"provenance/coordinate-diagnostic-protocol.json"
        counts=readj(scope)["test_rows_at_recording"] if scope.is_file() else None
        timing=(f"登记时，Base 已生成 {counts['base']:,} 条，Clean-only 与 Mixed 分别生成 {counts['clean']} 和 {counts['mixed']} 条测试预测。"
                if counts is not None else "本次复现未提供登记时刻。")
        lines.extend(["","## 坐标单位的事后诊断","",
            "Qwen2.5-VL 官方说明描述以图像实际尺度表达定位坐标。本实验提示与教师标签要求 0–1000 整数。底座与微调组的严格得分同时受格式、坐标单位和定位能力影响。[Qwen2.5-VL 官方说明](https://qwenlm.github.io/blog/qwen2.5-vl/)","",
            "检查 Base 原始回复后增加了下列探索性分析。"+timing+"每组统一先按单层围栏规则解析，再将通过结构检查的四个整数当作处理后画布像素。宽高来自固定版本图像处理器实际输出的 patch 网格。越界、无框及无效回复均计零，每条回复只使用同一套换算规则。","",
            "|实验|样本|像素解释下合法框|超出画布|严格 mIoU|仅去围栏 mIoU|按处理后像素 mIoU|像素 IoU@0.5|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        coordinate_rows=readj(coordinate_file)
        for c in coordinate_rows:
            if c["variant"]=="all":
                lines.append(f"|{c['experiment']}|{c['n']}|{c['in_bounds']}|{c['out_of_grid']}|{c['strict_miou']:.4f}|{c['fence_only_miou']:.4f}|{c['pixel_miou']:.4f}|{c['pixel_iou_at_50']:.4f}|")
        native={c["variant"]:c["pixel_miou"] for c in coordinate_rows if c["experiment"] in {"E1","E2","E3","E4"} and c["variant"]!="all"}
        base_clean=next(c for c in coordinate_rows if c["experiment"]=="E1" and c["variant"]=="all")
        worst=min(("gaussian","motion","downsample","jpeg"),key=lambda v:native[v])
        lines.extend(["",f"对于完全相同的底座干净输入回复，仅去围栏的 mIoU 为 {base_clean['fence_only_miou']:.4f}，把整数按实际处理画布像素读取得到 {base_clean['pixel_miou']:.4f}。微调相对底座的严格得分变化同时包含了学习输出格式与坐标约定的效果，单凭该差值无法判断视觉定位本身改善了多少。","",
            f"统一采用像素解读时，底座最弱的退化条件为{LABEL[worst]}（{native[worst]:.4f}），与干净输入相差 {native[worst]-native['clean']:+.4f}。NLM 相对高斯噪声变化 {native['nlm']-native['gaussian']:+.4f}，Bicubic 相对降采样变化 {native['bicubic']-native['downsample']:+.4f}。","",
            "主矩阵仍以事先约定的严格 JSON 及归一化边框计分。用于应用比较时，还应独立测试各模型明确原生支持的提示与坐标约定。[逐条像素解读](metrics/coordinate_per_prediction.csv)"])
    alignment=results/"metrics/expression_alignment.json"
    if alignment.is_file():
        lines.extend(alignment_section(readj(alignment)))
        lines.append("\n面试展示时，在“代表样本”中选取一张有多条标注的照片，切换“同图表达”，保持模型和图像条件相同，观察 GT、预测框和原始回复怎样变化。[同图表达核对 CSV](metrics/expression_alignment.csv)")
    lines.extend(["","## 训练、模型选择与资源","",
            f"底座为 {cfg['id']} 的固定提交 {cfg['revision']}。使用 {doctor['device']}、PyTorch {doctor['torch']}、CUDA {doctor['cuda']}、Transformers {doctor['transformers']}、PEFT {doctor['peft']}。云端完成单图和小批推理、一步训练与四样本 32 步过拟合检查。相同四样本的 loss 从 {warm['before_eval_loss']:.4f} 降至 {warm['after_eval_loss']:.4f}。","",
            "两组训练均冻结视觉编码器与基座，LoRA 覆盖语言自注意力的 q/k/v/o 投影，rank 8、alpha 16、dropout 0.05、学习率 1e-4，一轮训练，batch 1、梯度累积 8，seed 42。Mixed 的干净与四类退化各占 20%。完全相同的 300 条验证表达采用固定分配，每类输入 60 条。每次保存和最终步骤测量该验证集 loss，在候选中选取最低值，同值取较早步骤。","",
            "|训练组|样本数|最终步|Adapter 参数量|训练器实测秒|显存峰值 GiB|最佳步|最佳验证 loss|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for a,t in training.items():
        lines.append(f"|{a}|{t['examples']}|{t['steps']}|{t['adapter_elements']:,}|{t['seconds']:.1f}|{t['peak_bytes']/2**30:.2f}|{t['best_step']}|{t['best_loss']:.4f}|")
    lines.extend(["","|Mixed 训练输入|轻度|中度|重度|","|---|---:|---:|---:|"])
    for variant in ("gaussian","motion","downsample","jpeg"):
        counts=recipes["mixed_strength"]
        lines.append("|"+LABEL[variant]+"|"+"|".join(str(counts.get(variant+"/"+level,0)) for level in ("mild","medium","strong"))+"|")
    lines.extend(["",f"Mixed 另含 {recipes['mixed_counts']['clean']} 条干净输入。本机冻结训练清单的 SHA-256 与两次云端训练实际登记的输入一致。[采样分布与清单摘要](provenance/training-recipes.json)"])
    lines.extend(["","![训练和独立验证损失](figures/training_loss.png)","",
                  "## 目标大小与失败样本","",
                  "|实验|小于 1%（n / mIoU）|1%–10%|至少 10%|","|---|---:|---:|---:|"])
    for e in ("E1","E5","E7","E8"):
        data={r["value"]:r for r in breakrows if r["group"]=="area_bin" and r["experiment"]==e}
        lines.append("|"+e+"|"+"|".join((str(data[k]["n"])+" / "+fmt(data[k]["miou"])) if k in data else "—" for k in ("<1%","1-10%",">=10%"))+"|")
    small_large={r["value"]:r for r in breakrows if r["group"]=="area_bin" and r["experiment"]=="E8"}
    if {"<1%",">=10%"}<=small_large.keys():
        small,large=small_large["<1%"],small_large[">=10%"]
        lines.extend(["",f"Mixed 在四种退化上，小目标的 IoU@0.5 为 {fmt(small['iou_at_50'])}，大目标为 {fmt(large['iou_at_50'])}。各桶样本组成不同，该差异为描述性比较。"])
    lines.extend(["",f"离线样本浏览器收录 {len(cases)} 张代表照片，包含配对变化、格式失败和定位对照。以下图以绿色标注 GT，橙色标注严格口径的有效预测。",""])
    for r in bad_cases:
        lines.append(f"- {r['id']}，{r['arm']} / {LABEL[r['variant']]}，IoU {r['iou']:.3f}。表达为“{r['expression']}”。{r['finding']} [查看样例]({r['file']})")
    prep_file=results/"provenance/local-preparation.json"
    if prep_file.is_file():
        prep=readj(prep_file)
        hw=prep["hardware"]
        lines.extend(["","## 本机数据准备与复原验证","",
            f"本机使用 {hw['cpu']}、{hw['ram_bytes']/2**30:.1f} GiB 可见内存和 {hw.get('gpu','未记录的本地显卡')}。"
            f"图像处理和小模型接口检查在 CPU 上运行，本机环境的 PyTorch 版本为 {prep['local_torch']}。"])
        if hw["image_pipeline_min_available_bytes"] is not None:
            lines.append(f"数据和图像流程的资源日志中，最低可用内存采样值为 {hw['image_pipeline_min_available_bytes']/2**30:.2f} GiB。")
        if "unit_tests" in prep:
            suite=prep["unit_tests"]
            passed=suite["tests"]-suite["errors"]-suite["failures"]-suite["skipped"]
            lines.append(f"本机成果验收版本运行了 {suite['tests']} 项单元测试，{passed} 项通过。")
        if prep["pretrained_smoke"]:
            lines.extend(["","以下是预训练复原模型的真实 CPU 单图验证。表中注明采样划分和图像 ID，正式 E3/E4 的方法为 NLM 和 Bicubic。","",
                "|模型|划分 / COCO 图片|输入 → 原生输出（像素）|前向秒数|退化 → 复原 PSNR（dB）|退化 → 复原 SSIM|",
                "|---|---|---|---:|---:|---:|"])
            for obs in prep["pretrained_smoke"]:
                before,after=obs["degraded"],obs["restored"]
                size=" → ".join("×".join(map(str,obs[k])) for k in ("source_size","native_output_size"))
                lines.append(f"|{obs['model']}|{obs['split']} / {obs['image_id']}|{size}|{obs['forward_seconds']:.3f}|"
                             f"{before['psnr_db']:.2f} → {after['psnr_db']:.2f}|{before['ssim']:.4f} → {after['ssim']:.4f}|")
        lines.extend(["","[本机环境与单图验证记录](provenance/local-preparation.json)"])
    lines.extend(["","## 适用范围与复现","",
      "同图多条表达共享视觉内容，300 条测试表达分布在 86 张照片上。照片许可筛选、320 像素参考网格、每图每类只有一个退化强度、单次训练随机种子均限定了外推范围。所有 GT 均为正例，因此该集合无法单独测量真实无目标输入的误报率。主矩阵的超分方法为 Bicubic。公开 Real-ESRGAN 与 NAFNet 仅在本机做过单图验证。当前实验无法把任何定位变化归因于生成式超分的伪纹理。","",
      f"本次授权上限为 {guard['cap_rmb']} 元，单价 {guard['hourly_rmb']} 元/小时。"])
    billing=results/"provenance/billing.json"
    if billing.exists():
        bill=readj(billing)
        lines.append(bill["report_text"])
    else:
        lines.append("平台账单在实例完成关机后核对。")
    lines.extend(["","在项目仓库中运行 scripts/download_results.py 下载白名单阶段，scripts/build_results.py 重建本页和图表，scripts/result_bundle.py verify 检查文件清单。双击 index.html 可离线筛选真实回复、对照图像并查看边框。","",
                  "逐表达数据、分桶统计、相关性和逐步训练记录均随此包交付。[逐条指标](metrics/per_prediction.csv) · [实验指标](metrics/experiments.json) · [训练日志表](metrics/training_loss.csv) · [照片来源与许可](gallery/photo-sources.json)",""])
    write(results/"EXPERIMENT_REPORT.md","\n".join(lines))


def render_html_report(results):
    from markdown_it import MarkdownIt
    parser=MarkdownIt("commonmark", {"html":False}).enable("table")
    content=parser.render((results/"EXPERIMENT_REPORT.md").read_text(encoding="utf-8"))
    html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RestoreGround-VLM · 实验报告</title><link rel="stylesheet" href="./static/site.css"></head>
<body><header class="topbar"><div class="top-inner">
<a class="wordmark" href="./index.html"><span class="mark" aria-hidden="true"></span>RestoreGround VLM</a>
<a class="report-link" href="./index.html">返回离线展示</a></div></header>
<main class="report-page">''' + content + '</main></body></html>'
    write(results/"report.html",html)
