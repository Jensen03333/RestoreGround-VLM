# 数据、权重与代码来源

|对象|来源及本项目用途|许可与发布边界|
|---|---|---|
|RefCOCOg 指代表达|Google RefExp，Mao 等，CVPR 2016。使用 UMD 的 train、val、test 图像分组|作者明确以 CC BY 4.0 发布表达数据。保留原始 ID、论文归属和来源。|
|COCO 2014 边框与元数据|从同一份 RefCOCOg 记录中的原始 COCO annotation 读取 XYWH，转换为 XYXY|COCO 对其标注采用 CC BY 4.0。|
|COCO 2014 照片|从 COCO 的 Amazon S3 图像桶逐张读取。仅选原始元数据中 license ID 4，保留 Flickr 照片链接|对应 CC BY 2.0。照片权利归原摄影者，COCO 不拥有照片版权。报告示例与训练素材用于此次研究。公开示例前核对原摄影者署名及来源，公开 Git 清单排除照片与其派生图。|
|规格化数据副本|jxu124/refcocog 的 Parquet 分片，提交 55319436ad54b9480cefda6b9d64397de92456dd。每个分片的 SHA-256 固定在 configs/data.json|该副本是读取渠道。表达和原图分别按作者公布的条款处理。|
|Qwen2.5-VL-3B-Instruct|Qwen Team，提交 66285546d2b821cf421d4f5eb2576359d3770cd3。科研与评估使用|3B 版本为 Qwen Research License。模型、衍生 adapter 和使用场景须核对该协议，权重与 adapter 不进入本项目公开源码。|
|NAFNet-SIDD-width32|Chen 等，Simple Baselines for Image Restoration，ECCV 2022。作者从项目 README 链接的 Google Drive 权重|上游 LICENSE 列出 MIT 等第三方条款。对权重单独再分发的授权尚待核实，本项目仅做单图 pretrained inference，交付链接和校验和。|
|Real-ESRGAN general-x4v3|Wang 等，Real-ESRGAN，ICCVW 2021。作者 GitHub Release v0.2.5.0|上游代码 BSD-3-Clause。使用 Spandrel 的 Compact 架构载入官方权重，权重只在本机缓存。|
|运行时|PyTorch、torchvision、Transformers、PEFT、Accelerate、Spandrel、OpenCV、NumPy、Pillow 等通过独立依赖安装|各依赖沿用其分发包许可与第三方 notices，源码包与云端包不嵌入依赖二进制。|

RefCOCOg 的实际图像级分组由 UMD 划分记录决定。项目保留选入样本的原文并生成归一化边框、受控图像版本与指令格式。公开发布的代码许可待项目所有者确认。

- 表达数据及原始许可。[Google RefExp](https://github.com/mjhucla/Google_Refexp_toolbox) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 划分与数据渠道。[REFER](https://github.com/lichengunc/refer) · [TFDS 对 UMD 划分的记录](https://www.tensorflow.org/datasets/catalog/ref_coco) · [固定数据版本](https://huggingface.co/datasets/jxu124/refcocog/tree/55319436ad54b9480cefda6b9d64397de92456dd)
- 图片、标注及使用条款。[COCO](https://cocodataset.org/#termsofuse) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
- 模型卡与实际协议。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) · [3B 权重许可原文](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)
- 复原模型、依赖与权重。[NAFNet](https://github.com/megvii-research/NAFNet) · [NAFNet LICENSE](https://github.com/megvii-research/NAFNet/blob/main/LICENSE) · [Real-ESRGAN 发布页](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) · [Spandrel](https://github.com/chaiNNer-org/spandrel)
