# TM-fewshot-detection

**基于多层级DINOv2特征增强的少样本电子产品外观缺陷检测**

> 🏆 联宝杯AI挑战赛·少样本工业缺陷检测赛道优胜方案

---

## 项目概述

TM-fewshot-detection 是一套完整的少样本电子产品外观缺陷检测流水线。在仅有 **60张真实缺陷标注图像** 的极端条件下，通过 YOLO 多模型集成与 DINOv2 Vision Transformer 语义特征正交验证的协同机制，在未见测试集上达到 **95.1% 检测率**。

### 核心指标

| 指标 | 基线 (YOLOv8s) | 本方案 (Final) |
|------|----------------|---------------|
| mAP@IoU=0.5 | 0.277 | **0.306** (+10.5%) |
| 检测率 | ~66% | **95.1%** |
| 推理速度 | — | 0.75秒/图 |

### 四类缺陷

| 类别 | 英文标签 | 特征 | 典型尺寸 |
|------|----------|------|----------|
| 碰撞 | `collision` | 区域性块状凹陷/形变 | 100–1000px |
| 污渍 | `dirt` | 表面斑点/污染物 | 50–500px |
| 普通颗粒 | `plain particle` | 微小附着异物 | 5–30px |
| 划伤 | `scratch` | 线状表面损伤 | 1–5px宽 × 50–500px长 |

---

## 方案核心思想

本方案解决的核心矛盾：**如何用仅60张真实标注图像训练4类缺陷检测器？**

提出三支柱方案：

### 支柱一：两阶段训练 + 极端过采样

```
第一阶段 — 合成预训练（学"量"）
  4800张合成增强 + 1200张过采样真实图
  → YOLOv8s 学习缺陷的通用视觉模式

第二阶段 — 真实微调（学"质"）
  2160张过采样真实图（25-35倍复制）
  → 决策边界从合成域向真实域校正
```

### 支柱二：差异化多模型加权集成

三个YOLO模型在数据分布偏好和网络容量上形成互补：

| 模型 | 数据偏好 | 推理权重 | 核心优势 |
|------|----------|----------|----------|
| YOLOv8s Improved | 合成数据主导 | 2.0 | 小缺陷高召回 |
| YOLOv8s RealBal | 真实数据主导 | 2.0 | 分类精度高，误检少 |
| YOLOv8m UniT | 知识蒸馏迁移 | 1.0 | 强判别力，超小缺陷敏感 |

### 支柱三：多层级DINOv2正交验证

```
DINOv2 ViT-B/14 @896px → 第6+9+12层特征 (2304维)
    ↓
逐类原型构建（余弦相似度匹配）
    ↓
置信度温度校准：一致→增强 (+3%~+20%) / 严重冲突→惩罚 (×0.85)
```

DINOv2通道为YOLO的检测结果提供**独立的"二次投票"**——利用ViT大规模预训练获得的语义感知力，纠正YOLO（在合成数据上训练的）分类头可能产生的误判。

---

## 项目结构

```
TM-fewshot-detection/
├── README.md                    # 英文文档
├── README_CN.md                 # 中文文档（本文件）
├── requirements.txt             # Python 依赖
│
├── configs/                     # YOLO 数据集配置
│   ├── dataset_aug.yaml         # 第一阶段：合成+真实混合
│   ├── dataset_realbal.yaml     # 第二阶段：纯真实分布
│   └── dataset_realonly.yaml    # 仅真实数据
│
├── scripts/                     # 训练与数据准备
│   ├── train_yolo.py            # YOLO 训练入口
│   ├── augment_offline.py       # 离线数据增强 (albumentations)
│   └── few_shot_adapt.py        # ProtoYOLO 少样本适配
│
├── inference/                   # 推理流水线
│   ├── infer_final.py           # ★ 5尺度TTA + 896px DINOv2（最优方案）
│   ├── infer_dinov2_enhanced.py # 简化版 DINOv2 增强推理
│   └── five_scale_tta.py        # 5尺度TTA参考脚本
│
├── models/                      # 模型定义
│   ├── dinov2_extractor.py      # DINOv2 多层级特征提取器（核心模块）
│   ├── proto_yolo.py            # ProtoYOLO 元学习模型
│   └── prototypical_network.py  # 原型网络实现
│
├── utils/                       # 辅助工具
│   ├── mask_to_bbox.py          # 掩码→检测框转换
│   ├── mvtec_dataset.py         # MVTec 数据集加载
│   ├── p0p1_improve.py          # 温度校准 + 自适应IoU
│   ├── plan_b_filter.py         # CIF 异常检测误检过滤
│   └── build_memory_competition.py # CIF 超图记忆库构建
│
├── weights/                     # 模型权重（需单独下载）
│   └── README.md                # 权重下载说明
│
├── data/                        # 数据集目录（由用户准备）
│   └── README.md
│
└── docs/                        # 附加文档
```

---

## 快速开始

### 1. 环境安装

```bash
git clone <repo-url>
cd TM-fewshot-detection
pip install -r requirements.txt
```

### 2. 下载预训练权重

```bash
# DINOv2 ViT-B/14 检查点 (~330MB)
# 设置国内镜像（中国大陆用户）
export HF_ENDPOINT=https://hf-mirror.com

python -c "
import timm
timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True,
    checkpoint_path='weights/dinov2_vitb14_pretrain.pth')
"

# YOLO 基础模型（ultralytics 自动下载）
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

### 3. 数据准备

```
data/
├── train/
│   ├── normal/          # 104张正常（无缺陷）图像
│   └── defect/          # 60张缺陷图像 + .txt 标注
└── test/
    └── image/           # 测试图像 (*.jpg)
```

标注文件格式 (YOLO格式，归一化 0-1)：
```
<class_id> <x_center> <y_center> <width> <height>
```

### 4. 数据增强

```bash
# 从60张真实缺陷图生成4800张合成训练样本
python scripts/augment_offline.py --data_dir data/processed --num_aug 80
```

生成的数据集：
- `data/processed_aug/` — ~6000张（4800合成 + 1200真实，供第一阶段训练）
- `data/processed_realonly/` — ~2160张（真实过采样，供第二阶段训练）

### 5. 模型训练

```bash
# 第一阶段：合成数据预训练（500 epochs, ~4-5小时）
python scripts/train_yolo.py \
    --model yolov8s.pt \
    --data configs/dataset_aug.yaml \
    --epochs 500 \
    --project runs/train \
    --name stage1_synthetic

# 第二阶段：真实数据微调（200 epochs, ~1.5-2小时）
python scripts/train_yolo.py \
    --model runs/train/stage1_synthetic/weights/best.pt \
    --data configs/dataset_realbal.yaml \
    --epochs 200 \
    --project runs/train \
    --name stage2_real
```

### 6. 推理

```bash
# 完整推理流水线：5尺度TTA + 896px DINOv2增强
python inference/infer_final.py
```

推理流程：
1. 加载 DINOv2 ViT-B/14 @896px，从训练数据计算4类原型
2. 3个YOLO模型 × 5个尺度 = 15次推理覆盖全部测试图
3. 加权融合 → DINOv2原形匹配 → 温度校准 → 自适应IoU NMS
4. 输出853个UTF-8 No-BOM JSON → 自动打包为ZIP

**输出格式** (UTF-8 No-BOM JSON)：
```json
{
  "image_id": "image_name.jpg",
  "annotations": [
    {
      "label": "scratch",
      "bbox": [100.5, 200.3, 350.8, 205.1],
      "confidence": 0.928
    }
  ]
}
```

---

## 技术路线详解

### 数据准备

从60张真实缺陷图出发，通过 `albumentations` 离线增强（水平/垂直翻转、旋转、平移缩放、亮度对比度、模糊、CLAHE）生成4800张合成样本。同时将60张真实图复制25-35倍（过采样），控制训练batch中真实样本占比≥66%。

采用**6类细粒度标注**训练（collision / dirt / plain_particle_dent / plain_particle_particle / scratch_damage / scratch_mark），推理时映射为4类提交格式。

### 模型训练

**三模型差异化策略**：
- YOLOv8s Improved：Stage 1合成主导训练（合成:真实≈4:1）→ Stage 2真实微调，擅长小目标召回
- YOLOv8s RealBal：Stage 1合成预训练 → Stage 2纯真实数据深度微调，分类更准
- YOLOv8m UniT：UniT残差知识迁移 v8s→v8m → Stage 2微调，更大容量带来更强判别力

### DINOv2 多层级特征

**896px高分辨率扩展**：将官方448px权重通过双三次插值扩展到896px：
- 32×32 patches → 64×64 patches（4倍空间精度）
- 手动修正 `backbone.img_size` 和 `patch_embed.img_size` 保证ViT内部校验通过

**三层次特征融合**：
| 层 | 索引 | 抽象层次 | 缺陷检测贡献 |
|----|------|----------|-------------|
| Layer 6 | [5] | 低级纹理 | 区分划伤vs碰撞的局部纹理 |
| Layer 9 | [8] | 中级结构 | 识别几何形态（点状vs线状） |
| Layer 12 | [11] | 高级语义 | 区分缺陷vs背景/正常纹理 |

拼接：`[B, 768, N] × 3 → [B, 2304, N]`

### 5尺度TTA

| 尺度 | 分辨率 | 检测贡献 |
|------|--------|----------|
| 480 | 480×480 | 全局上下文，大缺陷（碰撞/大片污渍） |
| 640 | 640×640 | 标准训练分辨率，最稳定 |
| 800 | 800×800 | 中等放大，均衡全局与细节 |
| 1024 | 1024×1024 | 增强局部细节 |
| 1280 | 1280×1280 | 像素级细节，极小颗粒/细划伤关键 |

### 温度校准（Temperature Calibration）

```
DINOv2最佳匹配 == YOLO预测类别 且 余弦相似度>0.80  → conf += 0.20
DINOv2最佳匹配 == YOLO预测类别 且 余弦相似度>0.70  → conf += 0.12
DINOv2最佳匹配 == YOLO预测类别 且 余弦相似度>0.60  → conf += 0.06
DINOv2最佳匹配 == YOLO预测类别 且 余弦相似度>0.55  → conf += 0.03
余弦相似度 < 0.30（严重冲突）                      → conf *= 0.85
```

### 自适应IoU NMS

| 类别 | IoU阈值 | 设计理由 |
|------|---------|----------|
| collision | 0.55 | 大面积块状，允许多框描述不同子区域 |
| dirt | 0.50 | 中等面积，标准值 |
| plain particle | 0.45 | <10px极小目标，重叠即同一颗粒 |
| scratch | 0.40 | 细长型，轻微重叠即属同一划伤 |

---

## 创新点总结

1. **多层级DINOv2特征融合的正交验证机制**：首次在少样本缺陷检测中融合ViT三层特征（纹理→结构→语义）构建2304维层次化原型空间，实现"YOLO召回+DINOv2验证"的双通道协同推理

2. **极限少样本两阶段训练范式**：不依赖元学习复杂框架，通过合成预训练（量）+真实过采样微调（质）的渐进策略，使标准YOLO直配少样本场景。消融实验证明过采样贡献+6.1% mAP

3. **差异化多模型加权集成**：基于类别级性能分配权重（2:2:1），确保每种缺陷有"擅长模型"主导

4. **5尺度TTA + 自适应IoU NMS**：覆盖480-1280全分辨率，4类独立IoU阈值（0.40-0.55），检测率提升+14.7%

5. **端到端工程体系**：全流程单脚本运行，解决中文路径、网络受限、位置编码不匹配等工程问题

---

## 环境要求

| 组件 | 最低配置 | 推荐配置 |
|------|----------|----------|
| GPU | 8GB显存 (RTX 3070+) | 16GB+ (RTX 4080+) |
| 内存 | 16GB | 32GB |
| 存储 | 20GB | 50GB |
| 系统 | Linux / Windows 11 | Ubuntu 20.04+ |

---

## 引用

```bibtex
@misc{tm-fewshot-detection,
  title={TM-fewshot-detection: 基于多层级DINOv2特征增强的少样本电子缺陷检测},
  author={天毛战队},
  year={2025},
  howpublished={\url{https://github.com/<repo>/TM-fewshot-detection}},
}
```

## 致谢

- [DINOv2](https://github.com/facebookresearch/dinov2) — Meta AI (Facebook Research)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [timm](https://github.com/huggingface/pytorch-image-models) — HuggingFace
- [CIF](https://github.com/cao-cong/CIF) — AAAI 2026 超图异常检测
