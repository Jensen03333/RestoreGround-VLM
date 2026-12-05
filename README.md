# RestoreGround-VLM

在同一张照片、同一条指代表达和同一真实边框上，测量噪声、运动模糊、降采样和 JPEG 压缩怎样改变定位表现。先比较退化与复原后的像素质量，再用相同的测试集检验 Qwen2.5-VL 能否找回目标。训练对照为 Clean-only LoRA 和 Mixed-Degradation LoRA。

**English abstract.** RestoreGround-VLM pairs controlled image degradations and restoration with referring-expression grounding on a licensed-image subset of RefCOCOg. Two equal-budget LoRA recipes share expressions, ground-truth boxes, training order and evaluation settings. Image quality is measured against a clean reference. Localization is measured from raw model generations, including failures and abstentions.

**E1–E9 已全部完成。** 单张 RTX 4090 24 GB 完成两组各 1,500 条表达的 LoRA 训练，并在 86 张测试照片、300 条表达上获取 5,700 条真实生成。两组均使用最后一步 Adapter 评测。[云端实验报告](reports/CLOUD_RESULTS.md)

|固定测试输入|Clean-only LoRA mIoU|Mixed LoRA mIoU|配对差值的 95% 区间|
|---|---:|---:|---:|
|干净图|0.4811|0.4825|−0.0125 至 +0.0166|
|四类退化图合计|0.4102|0.4254|+0.0062 至 +0.0236|

在这次单种子实验中，Mixed 的改善主要出现在退化输入。对 Mixed 做同图比较，NLM 令平均 PSNR 提高约 4.81 dB，配对平均 IoU 变化为 −0.0063，95% 区间跨过零。底座干净图的严格 mIoU 为 0.0002，同一批回复按处理后像素重新解读得到 0.5966。后者是事后诊断，微调对严格得分的影响同时包含格式和坐标单位遵从度。[实测表与适用范围](reports/CLOUD_RESULTS.md)

本机阶段的数据、硬件和预训练复原单图记录见[本机实验报告](reports/LOCAL_RESULTS.md)。云端复现、精简回传和关机步骤见[运行手册](CLOUD_RUNBOOK.md)。数据和模型的许可及来源见[来源说明](DATASETS_AND_LICENSES.md)。

## 系统与数据

~~~mermaid
flowchart LR
    A[RefCOCOg 与 COCO 原图] --> B[图像级官方划分与清洗]
    B --> C[只读原图与干净参考图]
    C --> D[四种受控退化]
    D --> E[NLM / Bicubic]
    C --> F[Clean-only SFT]
    D --> G[等预算 Mixed SFT]
    C --> H[固定测试集]
    D --> H
    E --> H
    H --> I[Base / Clean LoRA / Mixed LoRA]
    F --> I
    G --> I
    I --> J[严格 JSON 解析及分桶评测]
~~~

RefCOCOg 提供人工指代表达，边框来自 COCO 实例标注。读取固定 Parquet 分片，按官方 UMD 图像级划分、照片授权、原图和表达 ID 筛选。本项目仅选 COCO license ID 4。句子为空、边框越界或量化坍缩、相同图片与文本有冲突、跨划分重复等情况均得到处理。种子 42。原始 JPEG 可由 manifest 的图片 ID、来源链接、SHA-256 追溯。[数据目录说明](data/README.md)

clean 参考图以面积插值等比缩至最长边 320 px，不放大小图，不裁剪。每张原图有一个 clean、四个退化和两个复原输入。各退化独立按图像 ID 分配轻、中、重三档之一。角度和噪声种子固定。强度是跨图分桶，单张图只有一个该类强度。参数见 [图像配置](configs/images.json)。

|输入|变换与对照|
|---|---|
|Gaussian → NLM|独立 RGB 高斯噪声，σ 为 10、25 或 45。OpenCV 彩色非局部均值的滤波强度随 σ 调整。|
|Motion|线性运动核长度为 5、11 或 19，角度从四个固定方向中抽取。|
|Downsample → Bicubic|先取面积平均降采样 2、3 或 4 倍。退化组用最近邻显示在参考网格，Bicubic 从同一个原生低分辨率图恢复到该网格。两组交给 VLM 的画布尺寸一致。|
|JPEG|质量因子 65、35 或 12，经过真实 JPEG 编解码，再无损保存供比较。|
|NAFNet / Real-ESRGAN|两种官方预训练模型分别在 CPU 上运行单图冒烟。结果和尺寸保存在本机报告，正式 E3/E4 使用传统基线。|

## 安装与本机复现

从项目根目录运行。已测试 Windows、Python 3.11、16 GB 级内存。在本机设置单个 OpenCV/BLAS 线程，图像逐张处理，数据审核最多两个网络下载线程。DataLoader 为 0 worker。可用物理内存低于 3 GiB 时延后下一项，可用磁盘低于 2 GiB 时保存现有进度并停止。建议为本机隔离环境、缓存和双份交付文件预留至少 10 GB 可用盘。传统图像流程使用 CPU。完整 VLM 上云。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e . pytest==8.4.2
python -m restoreground.data
python -m restoreground.images --smoke
python -m restoreground.images
python -m restoreground.recipes
python -m restoreground.figures
python -m restoreground.evaluation
python -m pytest -q
~~~

可选的本机模型接口验证在同一隔离环境执行以下命令。先安装 CPU PyTorch。前置 `--smoke` 会写入真实样本的单图输入清单。极小随机模型只检验 processor、梯度、生成和断点，不产生正式定位指标。

~~~powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-model.txt -r requirements-restoration.txt
python scripts/processor_assets.py
python -m restoreground.pretrained nafnet --download
python -m restoreground.pretrained realesr --download
python scripts/tiny_interface.py
python scripts/validate_recipes.py
~~~

可使用 [Windows CPU 依赖快照](requirements-local.lock) 核对复现环境。CI 仅运行无需数据下载和模型权重的测试。下载与图像处理都使用临时文件、校验和与逐图凭证。正式训练数据和图像在云端包中已经就绪。

## Qwen 输入、训练与预测

采用 Transformers + PEFT。固定底座为 Qwen2.5-VL-3B-Instruct。对话有系统输出契约、用户图像和原始指代表达。教师答案含 target、bbox_1000、status。边框使用 0–1000 的整数 XYXY，左上为原点。模型提示与教师答案均使用这套坐标。训练标签精确屏蔽系统、用户、图像和 padding token，只监督 assistant 回复及结束标记。测试不提供 GT。

Clean 与 Mixed 各选相同 1,500 条表达，并采用相同顺序、seed、超参数及一步的有效 batch。Mixed 按固定置换使 clean 与四种退化各占 20%。训练一轮、batch 1、梯度累积 8、学习率 1e-4，冻结视觉编码器与底座。LoRA 仅挂在语言自注意力 q、k、v、o 的投影上，rank 8、alpha 16、dropout 0.05。分辨率约束为 64–256 个合并视觉 token。正式步骤、峰值和实际 loss 从训练日志读取。[模型配置](configs/model.json)

云端包解压并按手册完成核验、初始化预算、安装、下载、单样本、dry-run 和四样本 overfit 后，分别执行下列命令。推理使用 greedy、batch 1、最多 96 个新 token。每条预测提交 SQLite。正式训练每 25 个优化步保存可续训的 checkpoint。两组均以相同 300 条独立验证表达的 loss 选择最佳 Adapter。每类输入 60 条，最后一步也参与选择。固定测试矩阵统一使用最后一步权重。

~~~bash
bash scripts/cloud.sh infer --arm base --split test
bash scripts/cloud.sh train --arm clean --mode full
bash scripts/cloud.sh infer --arm clean --split test
bash scripts/cloud.sh train --arm mixed --mode full
bash scripts/cloud.sh infer --arm mixed --split test
bash scripts/cloud.sh evaluate
~~~

## 评测与实验解读

RGB PSNR 按每张图的均方误差计算后取图像平均。完全一致的图单独计数。SSIM 采用 11×11 高斯窗、σ=1.5、有效边界，平均 RGB 通道。图片只按唯一原图计一次。NLM 与 Gaussian 配对，Bicubic 与最近邻展示的低分图配对。

定位以指代表达为统计单位。全体 GT 均为正样本。严格解析单个 JSON 对象，检查重复键、数值类型、范围、顺序及状态。无效格式、not_found、uncertain 在 mIoU 和 IoU@0.5 中记零。合法弃答计入格式合法率。中心误差为两个框中心的像素距离除以原图对角线，仅在成功输出合法定位框时计算，同时给出覆盖数。延迟从加载单张图起到解码完成，含前后处理及 GPU 同步。报告同时记录均值、中位数、P95。

[E1–E9 矩阵](configs/experiments.json) 固定了模型和输入。先看 clean 到各退化的变化，再检验复原前后的配对差值。按强度、框占图面积（小于 1%、1%–10%、至少 10%）、参考网格中等面积正方形的边长（32、96 px 阈值）分桶。质量与 IoU 的相关性按原图聚合，以免同图的多个表达重复加权。预测覆盖全部固定输入后才生成该实验的正式指标。

报告程序输出对照图、GT/预测框叠图和低 IoU、无效回答样例。两组正式训练和相应测试均完成后才绘制 Clean 与 Mixed 对比。公开数据可能出现在底座预训练中；照片许可筛选、320 px 网格、单次分强度和仅含正例共同限定了外推范围。像素相似度的改善需要由独立的定位结果检验。

## 交付与状态

面试展示时，将成果 ZIP 解压到一个文件夹，双击 `index.html`。页面直接读取本地文件。完整报告的网页版是 `report.html`。

1. 打开后可看到测试样本 `g50489`，指令要求定位黄色沙发旁边的白色沙发。去噪让 PSNR 从 20.75 dB 升到 25.27 dB，Mixed 的定位 IoU 从 0.634 降到 0。点“查看回复”可核对原始文本，也可切换“同图表达”观察绿色 GT 框与橙色预测框是否随指令移动。
2. 选择高斯噪声或降采样，同屏对照原图、退化图与复原图。依次切换 Clean-only 和 Mixed，比较同一目标的 IoU。点“看模型输入”可核对干净参考图的实际分辨率。
3. 在“实验指标”查看完整分母、配对差值和失败样例。Base 样本可切换严格 JSON、单层去围栏和处理后像素解释，三种口径共享同一份生成文本。坐标单位分析是在读过 Base 回复后增加的探索性诊断。
4. 在“全部预测”搜索样本 ID 或英文表达，在“训练记录”查看两组 loss 和最佳版本的选择依据。300 条表达的原始生成和 GT 均随包保存。可浏览照片的表达复用同一批代表性图片。

在可访问本项目所用原图与处理图像的准备机上重建展示时，安装 `python -m pip install -e ".[results,display-test]"` 和 Edge。训练和评测结束后，先取得七份阶段记录，再执行以下命令。封包前会禁用网络打开页面、逐条核验预测身份并检查 Adapter 权重。[精简下载与校验步骤](CLOUD_RUNBOOK.md#精简回传与离线展示)

~~~bash
python scripts/finalize_results.py --output ../RestoreGround-VLM-Results.zip
python scripts/result_bundle.py verify Results
python scripts/result_bundle.py verify ../RestoreGround-VLM-Results.zip
~~~

单个压缩包和解压内容各有 2,000,000,000 字节上限。模型文件只包含两组 LoRA 的最后一步与验证最优权重，相同版本复用同一份文件。完整配置、日志和逐条评测都保留。图库最多选取 12 张原始照片，另存至多 6 张代表性失败对照图。源码、测试、配置和筛查后的聚合结论进入本地 Git，实验私有材料保存在 `Results/`。代码许可和公开发布由项目所有者确认。
