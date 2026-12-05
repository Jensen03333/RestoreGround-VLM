# 云端运行与停止

## 租用前核对

选择一张 RTX 4090 24 GB、Linux x86-64、Python 3.11、兼容 CUDA 12.4 的 NVIDIA 驱动、建议至少 32 GB 主存与约 80 GB **可用**持久磁盘。Qwen 两个 BF16 分片合计约 7.51 GB，此外需容纳 CUDA 环境、安装缓存、数据、两个 adapter 与滚动 checkpoint。24 GB 是试跑配置，实际峰值由第一步训练测得。安装锁文件为 Linux / Python 3.11 解析，包内附本机 CPU 接口验证记录。

本次由用户在极智算手动创建按量实例。订单显示单张 RTX 4090 24 GB，计算单价 1.57 元/小时，50 GB 系统盘和 100 GB 数据盘，其他费用未列出。用户授权总额为 30 元，运行预算预留 3.55 元。复现实验时请填入新订单的实际条件。[极智算单卡价目](https://www.jygpu.com/lp/gpu-cloud-bms.html)

|租用前估算项|本项目数量|最初的预算假设|
|---|---:|---|
|固定测试集生成|5,700 次|每次 2–6 秒，约 3.17–9.50 GPU 小时|
|两组单轮训练|3,000 条次|每条次 0.7–2 秒，约 0.58–1.67 小时|
|安装、下载、验证、overfit、保存|一次|预留 0.5–1.5 小时，受网络影响|
|合计|约 4.25–12.67 小时|若结算价为 1.57 元/时，计算费约 6.67–19.89 元，另计实际存储等费用|

上表用于决定试租额度。完成验证集试跑后，用每种输入的实际延迟、生成长度、每个优化步耗时及剩余样本数重新核算。预算紧张时优先保留 Base 和一组完整 LoRA 及其同集评测。若上限或价格变化，先停止作业并据实核对。

## 连接、上传与核验

1. 在已选平台手动创建按量单卡实例，记录启动时刻和单价。在平台配置 SSH 公钥或使用已有 SSH 别名；私钥保存在自己的机器上。向协作者只提供平台名称、已配置的 SSH 别名、工作盘路径和是否授权连接。也可使用平台 SSH 终端或 Jupyter 文件上传。
2. 选择可持久化工作盘。本次极智算数据盘挂载在 `/data`，镜像为 PyTorch 2.6.0 / CUDA 12.4 / Ubuntu 22.04，Python 路径为 `/opt/conda/bin/python3.11`。以下以本机 SSH 别名 `rg-gpu` 和新建的远程目录 `/data/rg-study` 为例。用 `scp RestoreGround-VLM-cloud.zip rg-gpu:/data/rg-study/` 上传云端包，保存本机包旁的 SHA-256 核验值。
3. 在远端比较 `sha256sum RestoreGround-VLM-cloud.zip` 与本机摘要，解压到新的工作目录，进入包内项目。包内逐文件清单可离线核验。

```bash
cd /data/rg-study
export PATH=/opt/conda/bin:$PATH
python3.11 -m zipfile -e RestoreGround-VLM-cloud.zip .
cd RestoreGround-VLM
bash scripts/cloud.sh verify
nvidia-smi
df -h .
python3.11 --version
```

## 单样本、验证及预算

用实例实际值填写下列变量。START 需包含时区，为平台显示的**开始计费时刻**。预算工具会计入实例的全部经过时间，留出预备金。达到上限会中断前台作业。仍须在平台控制台完成关机确认，平台支持时同时设置自动关机。

```bash
read -rp '实际单价（元/小时） ' RATE
read -rp '实际启动时间（ISO 8601，含时区） ' START
read -rp '本次授权总额（元） ' CAP
read -rp '为回传、关机及其他费用预留金额（元） ' RESERVE
bash scripts/cloud.sh budget init --hourly-rmb "$RATE" --billing-start "$START" --cap-rmb "$CAP" --reserve-rmb "$RESERVE"
bash scripts/cloud.sh setup
bash scripts/cloud.sh test
bash scripts/cloud.sh download
bash scripts/cloud.sh infer --arm base --split val --experiment E1 --limit 1
bash scripts/cloud.sh infer --arm base --split val --experiment E1 --limit 9
bash scripts/cloud.sh train --arm clean --mode dry
bash scripts/cloud.sh train --arm clean --mode overfit
```

检查 `runs/inference/base/val/` 的原始输出、JSON、耗时及峰值。检查 `runs/training/clean/dry/` 的一步 loss 与 checkpoint，核对 `overfit/finished.json` 的同四条样本训练前后损失。loss 非有限、显存紧张或小样本 loss 无改善时先排查。若调整像素上限或采样口径，使用新的运行目录，对两组使用相同配置并记录调整。

## 正式实验

```bash
bash scripts/cloud.sh infer --arm base --split test
bash scripts/cloud.sh train --arm clean --mode full
bash scripts/cloud.sh infer --arm clean --split test
bash scripts/cloud.sh train --arm mixed --mode full
bash scripts/cloud.sh infer --arm mixed --split test
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/measure_processor_grids.py
bash scripts/cloud.sh evaluate
bash scripts/cloud.sh budget status
```

每个 arm 在固定的 300 条 test 指令上运行。Base 覆盖 E1–E4，Clean LoRA 覆盖 E5–E6，Mixed LoRA 覆盖 E7–E9。检查点含 optimizer、scheduler、随机状态与 adapter，两个 arm 独立保存。重复同一条训练命令从最近完整 checkpoint 续训；推理每条提交 SQLite，重新执行时跳过已存结果。验证集试跑采用独立目录。

测量画布的命令在 CPU 上把每个真实测试输入送入冻结版本的图像处理器，记录 patch 网格和实际空间尺寸，供报告的坐标单位事后诊断使用。固定 E1–E9 始终按归一化 JSON 契约评分。

结果保存在 `runs/training`、`runs/inference`、`runs/cloud` 和 `reports/cloud`。预算计算文件记录用户输入的开机时间和价格，实际消费以平台账单为准。无进展时查看 `loss.jsonl`、`progress.jsonl`、磁盘余量和 `nvidia-smi`，确认挂起后中断该前台作业。断点允许以后从已保存步骤继续。

## 精简回传与离线展示

云端项目需要含有 `scripts/result_bundle.py`。在本机项目根目录运行以下命令，将示例别名和远端目录替换为本次实例的实际值。下载端使用 Python 3.11 标准库和 OpenSSH。自定义 SSH 配置文件可用 `--ssh-config` 指定。可用 `--stage base-test` 等分阶段接收，也可用 `--all` 读取七个完整阶段。训练仍在运行时加入 `--watch`，脚本会等待各阶段完成，自动下载并核验。重新运行会核验并跳过已完成阶段。

~~~bash
python scripts/download_results.py --host rg-gpu --remote-project /data/rg-study/RestoreGround-VLM --remote-python /opt/conda/bin/python3.11 --all
python -m pip install -e ".[results]"
python scripts/build_results.py
python scripts/result_bundle.py pack --results Results --output ../RestoreGround-VLM-Results.zip
python scripts/result_bundle.py verify Results
python scripts/result_bundle.py verify ../RestoreGround-VLM-Results.zip
~~~

下载前分别检查成果目录及暂存目录所在磁盘的剩余空间，为归档和解压内容预留空间，另保留 512 MiB。每个云端归档提供大小与 SHA-256。先校验归档，再逐文件核验解压结果，凭证保存在 `Results/provenance/transfers/`。默认累计回传与最终压缩、解压体积都受 2 GB 十进制上限约束。SFTP 使用断点续传。

两组训练分别保留最后一步和同一验证采样方案下 loss 最低的 Adapter，指标相同时取较早步骤。权重相同时，`versions.json` 中两种角色指向相同目录。训练日志、完整参数及云端 checkpoint 索引随包交付。基础权重、原始数据集、optimizer 和中间 checkpoint 留在云端。展示需要的少量照片和处理图像从先前核验的本机数据中复制。

解压后双击 `index.html`。面试电脑只需浏览器，无需 Python、联网或加载模型。可在准备机器上安装 `python -m pip install -e ".[display-test]"`，用已安装的 Edge 执行 `python scripts/check_showcase.py --results Results`，也可传入 `--browser-channel chrome`。该检查会禁用网络，验证图片解码、GT/预测框、筛选、分页和原始回复。

准备机装好 results 和 display-test 两组依赖后，可以用 `python scripts/finalize_results.py --output ../RestoreGround-VLM-Results.zip` 一次执行完整构建、断网展示测试、Adapter 和预测核验、打包及解压目录比对。机器可读取的验收凭据写入 `runs/offline-check/delivery-verified.json`。对已封存的成果运行 `python scripts/make_cloud_report.py`，可生成只含汇总数据的仓库报告。

若要按面试电脑的使用方式验收成品，可运行 `python scripts/check_showcase.py --results ../RestoreGround-VLM-Results.zip --evidence runs/portable-check`。它会在一个新的临时目录解包，核对逐文件 SHA-256，并用浏览器断网打开解压出的页面。结果记录在 `runs/portable-check/portable-check.json`。

## 停止计费

核验两组 Adapter、七份阶段凭证、5,700 条正式预测、离线页面及最终归档后，在平台控制台对本次实例关机，核对已关机状态和账单。保留包含原始 checkpoint 的云端数据盘。实例释放和磁盘删除须另行确认。
