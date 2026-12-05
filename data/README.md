# 数据目录

本机从 RefCOCOg 的 UMD 划分抽取指代表达。每行样本保留句子、引用对象、COCO 原图 ID、原始坐标、归一化坐标、图像校验和与 Flickr 来源。公开仓库仅跟踪本说明。相关许可见 [DATASETS_AND_LICENSES.md](../DATASETS_AND_LICENSES.md)。

|路径|用途|
|---|---|
|cache|分块读取的固定版本 Parquet、临时 SQLite 索引、图片验证凭证、仅含词表和配置的 Qwen processor|
|originals|只读使用的 COCO 2014 JPEG|
|views/{split}/{image_id}|clean、四种退化、原生低分辨率、NLM、Bicubic 及逐图处理凭证|
|manifests/selection.jsonl|按种子与源元数据固定的抽样名单|
|manifests/samples.jsonl|通过 JPEG 解码、尺寸、标注及泄漏检查的样本|
|manifests/views.jsonl|逐图参数、强度、种子、UTC 时间、尺寸和处理耗时|
|manifests/sft_clean.jsonl、sft_mixed.jsonl|等预算对话训练清单|
|manifests/val.jsonl、test.jsonl|独立验证集及冻结测试集|

每个样本以原图为分组，允许同图不同表达。跨 split 的图像 ID 或原图字节摘要重合会导致校验失败。同图同文本的冲突标签被排除，等价重复只保留一个。每张原图最多八条表达，抽样顺序由种子 42 和 SHA-256 派生。仅保留 COCO license ID 4 图像。每张图片的方向、坐标和归属继承自标注，采样的图像许可分布与完整数据集有差异。

云端运行包直接携带已处理的图像与清单。原始 JPEG、源分片和下载缓存留在本机。本机从空数据目录重建时，先运行 `python -m restoreground.data`，再运行 `python -m restoreground.images` 和 `python -m restoreground.recipes`。
