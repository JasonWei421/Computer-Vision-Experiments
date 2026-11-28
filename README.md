# Computer Vision Experiments

整理 ELEC5304 的图像去噪、限时分类与目标检测三项课程实践。提供独立模型、训练示例、VOC 转换工具和回归检查，避免把多个作业拆成重复仓库。

## Modules

| 模块 | 关键实现 | 入口 |
| --- | --- | --- |
| 图像去噪 | 卷积/BatchNorm、残差噪声预测、PSNR、散斑噪声泛化 | `denoising.py`, `notebooks/denoising.ipynb` |
| 图像分类 | 24/48/96 通道轻量残差网络、AMP、梯度裁剪、训练预算 | `classification.py`, `notebooks/classification.ipynb` |
| 目标检测 | 预训练 YOLOv8s 微调、VOC 转换、分类别指标和失败案例 | `voc.py`, `notebooks/detection.ipynb` |

## Portable runs

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python smoke.py
python train.py --synthetic --task classification --epochs 1
python train.py --synthetic --task denoising --epochs 1
```

真实 CIFAR-10 标准训练入口：

```bash
python train.py --task classification --data data/cifar --download --epochs 15
```

下载只在提供 `--download` 时执行。真实去噪输入使用 NPZ，键为 `noisy,clean`，数组形状 `[N,1,H,W]`，数值应处于 `[0,1]`。CLI 保存 checkpoint，但不凭训练损失推断测试精度或 PSNR。

检测需要另外安装 `requirements-detection.txt`，按 Notebook 配置本地 VOC 数据。`python voc.py data/example.xml` 可单独检查标注转换。转换明确处理 VOC 的 1-based 坐标、越界裁剪和 difficult 对象；不附带数据、模型权重或重分发课程模板资产。

## 历史结果与协议

| 实验 | 原保存输出 |
| --- | --- |
| CIFAR-10 常规训练 | 测试准确率 85.26% |
| T4 约 59.5 秒训练，五个种子 | 平均测试准确率 76.04% |
| VOC 2007 测试，预训练 YOLOv8s 微调 | mAP@0.5 为 0.8689；mAP@0.5:0.95 为 0.6568 |

这些来自已有 Notebook/报告，不是本次复训结果。CIFAR 原作业使用自定义训练/验证/测试划分，不能与官方标准 split 的数字直接横比；当前 CLI 使用 torchvision 的标准训练集，不声称复现自定义协议。限时训练计的是训练循环，不是下载、预处理和完整实验总时长；不同硬件不能保证相同耗时与精度。历史数字见 [historical metrics](results/historical_metrics.json)。

## Verification and contribution

4 项测试通过：分类器形状与反向、去噪形状、PSNR 参考值、VOC 坐标与 difficult 规则。合成分类/去噪各一轮训练通过。未复训全量数据或重新评估历史模型。详见 [release checks](results/release_checks.json)。

原作业包含团队成果和课程脚手架，具体个人分工不根据文件位置推定。此次补充的模块、跨平台入口、转换规则与测试使用 Codex 辅助；详见 [PROVENANCE](PROVENANCE.md)。
