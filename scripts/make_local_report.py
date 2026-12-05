"""Publish the aggregate local-stage record from measured receipts; raw data stays outside Git."""
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

from restoreground.io import readj,rows,write


def main():
    data=readj("reports/local/data.json")
    quality=readj("reports/local/quality.json")
    recipes=readj("reports/local/recipes.json")
    audit=readj("reports/local/collator_audit.json")
    tiny=readj("reports/local/tiny_interface.json")
    matrix=readj("reports/cloud/experiments.json")
    suite=ET.parse("runs/logs/unit-tests.xml").getroot().find("testsuite")
    checks=int(suite.attrib["tests"])-sum(int(suite.attrib[k]) for k in ("failures","errors","skipped"))
    env=readj("runs/logs/environment.json")
    resources=list(rows("runs/logs/resources.jsonl"))
    q=quality["variants"]
    worst=quality["least_favorable_nlm"]
    src=data["selection"]["counts"]
    out=["# RestoreGround-VLM 本机实验报告","",
        "以冻结的 RefCOCOg / UMD 子集研究图像质量与指代表达定位的关系。此版记录本机执行结果。","",
        "## 数据与资源","",
        "|划分|表达数|唯一原图|","|---|---:|---:|"]
    for split,r in data["splits"].items(): out.append(f"|{split}|{r['expressions']:,}|{r['images']:,}|")
    out+=["",f"合计 {data['unique_images']} 张原图，原图 SHA-256 共有 {data['unique_image_hashes']} 个。"
        f"跨划分的原图 ID 与原图摘要交集均为 0。三份源文件包含 {sum(src[f'{s}_source_references'] for s in data['splits']):,} 条对象引用；"
        f"其中 {src['photo_license_filter']:,} 条因原图许可筛选排除。按原图与文本去重或消除歧义共涉及 "
        f"{sum(src[f'{s}_redundant_or_ambiguous'] for s in data['splits'])} 条冗余候选。"
        "子集的采样单位为表达，源分片的计数单位为对象引用。","",
        f"本机为 {env['cpu']['Name']}、约 {env['os']['TotalVisibleMemorySize']/1024**2:.1f} GiB 可见 RAM、RTX 3050 Laptop 4 GB。"
        f"隔离环境 Python 3.11、PyTorch 2.6.0+cpu。本机资源日志的离散采样点中，最低可用 RAM 为 "
        f"{min(r['available_ram'] for r in resources)/2**30:.2f} GiB。图像与模型逐个在 CPU 上运行。","",
        "## 测试集图像质量","",
        f"每项均按 {data['splits']['test']['images']} 张唯一测试原图求均值。共生成并校验 {quality['views']:,} 个模型输入视图。"
        "耗时为单次算子执行均值，不含磁盘读写与质量指标计算。","",
        "|输入|平均 PSNR (dB)|平均 SSIM|算子均时 (ms)|","|---|---:|---:|---:|"]
    for k in ("gaussian","nlm","downsample","bicubic","motion","jpeg"):
        r=q[k]
        out.append(f"|{k}|{r['mean_psnr_db']:.3f}|{r['mean_ssim']:.4f}|{r['mean_operation_ms']:.2f}|")
    out+=["",f"NLM 相对 Gaussian 的均值变化为 {q['nlm']['mean_psnr_db']-q['gaussian']['mean_psnr_db']:+.2f} dB、"
          f"SSIM {q['nlm']['mean_ssim']-q['gaussian']['mean_ssim']:+.4f}。Bicubic 相对同一 LR 的最近邻展示为 "
          f"{q['bicubic']['mean_psnr_db']-q['downsample']['mean_psnr_db']:+.2f} dB、SSIM "
          f"{q['bicubic']['mean_ssim']-q['downsample']['mean_ssim']:+.4f}。","",
          f"NLM 的最小单图 PSNR 变化出现在 COCO image {worst['image_id']}（{worst['strength']}），"
          f"ΔPSNR {worst['delta_psnr_db']:+.2f} dB、ΔSSIM {worst['delta_ssim']:+.4f}。"
          "可在本机 reports/local/least_favorable_nlm.png 检查细节。图像质量按各划分及强度的 CSV 和三联图均在 reports/local。","",
          "## 预训练复原单图验证","",
          "|方法|输入 → 原生输出 (px)|CPU 前向 (s)|PSNR 前 → 后 (dB)|SSIM 前 → 后|","|---|---|---:|---:|---:|"]
    for arm in ("nafnet","realesr"):
        r=readj(f"reports/local/pretrained/{arm}/result.json")
        out.append(f"|{r['model']}|{r['source_size']} → {r['native_output_size']}|{r['forward_seconds']:.3f}|"
                   f"{r['degraded']['psnr_db']:.2f} → {r['restored']['psnr_db']:.2f}|{r['degraded']['ssim']:.4f} → {r['restored']['ssim']:.4f}|")
    out+=["",f"两次 pretrained inference 使用同一张训练划分图片（COCO {r['image_id']}）。单图只验证权重和推理路径。","",
          "## SFT 与工程验证","",
          f"Clean、Mixed 各 {recipes['examples_per_arm']:,} 条，表达 ID 和顺序逐条相同。Mixed 五种输入各 "
          f"{recipes['mixed_counts']['clean']} 条。官方 processor 对两份清单实际编码并核对监督 token。"
          f"clean 为 {audit['summary']['clean']['min_tokens']}–{audit['summary']['clean']['max_tokens']} token，"
          f"mixed 为 {audit['summary']['mixed']['min_tokens']}–{audit['summary']['mixed']['max_tokens']} token。","",
          f"离线单元测试 {checks} 项通过。缩小并随机初始化的 Qwen 架构完成前向、LoRA 更新、adapter 重载、生成接口和断点恢复至第 "
          f"{tiny['resumed_step']} 步，视觉侧可训练参数为 {tiny['vision_parameters_trainable']}。"
          "3B 的正式推理及 LoRA/SFT 留待租用 GPU 后执行。","",
          "## 固定测试集与云端状态","",
          "|实验|状态|已得 / 应有预测|mIoU|","|---|---|---:|---:|"]
    for k,v in matrix.items():
        out.append(f"|{k}|{v['status']}|{v['predictions']} / {v['expected']}|{v['miou'] if v['miou'] is not None else '—'}|")
    out+=["","目前可报告的是图像复原结果和工程验证。定位质量、复原带来的定位变化、Clean/Mixed 的退化泛化、定位失败样例以及正式训练的显存、耗时和费用，均须由云端运行和账单确定。","",
          "复现口径、安装命令、训练参数及分桶定义见 [README](../README.md)。后续使用同一测试清单、解码配置和评测代码生成云端结果。"]
    write("reports/LOCAL_RESULTS.md","\n".join(out)+"\n")


if __name__=="__main__":
    main()
