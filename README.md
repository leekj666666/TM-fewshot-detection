# TM-fewshot-detection

**Few-Shot Electronics Surface Defect Detection via Multi-Layer DINOv2 Feature Enhancement**

> 🏆 Winner solution for the Lenovo Cup AI Challenge — Few-Shot Industrial Defect Detection Track

---

## Overview

TM-fewshot-detection is a complete pipeline for detecting surface defects on electronic products under extreme data scarcity. With only **60 labeled defect images**, our method achieves **95.1% detection rate** on unseen test data through a synergistic combination of YOLO ensemble detection and DINOv2 Vision Transformer feature verification.

### Key Results

| Metric | Baseline (YOLOv8s) | Ours (Final) |
|--------|-------------------|--------------|
| mAP@IoU=0.5 | 0.277 | **0.306** (+10.5%) |
| Detection Rate | ~66% | **95.1%** |
| Inference Speed | — | 0.75s/image |

### Defect Types

| Class | Description | Typical Size |
|-------|-------------|-------------|
| `collision` | Regional dent/deformation | 100–1000px |
| `dirt` | Surface stain/contamination | 50–500px |
| `plain particle` | Tiny attached particle | 5–30px |
| `scratch` | Linear surface scratch | 1–5px × 50–500px |

---

## Method Overview

Our approach addresses the fundamental challenge: **how to train a 4-class defect detector with only 60 real labeled images?**

We propose a **three-pillar** solution:

### Pillar 1: Two-Stage Training with Extreme Oversampling

```
Stage 1: Synthetic Pre-training
  4800 augmented images + 1200 oversampled real images
  → YOLOv8s learns general defect patterns

Stage 2: Real Fine-tuning
  2160 oversampled real images (25-35× copies)
  → Decision boundary adapts to real distribution
```

### Pillar 2: Multi-Model Weighted Ensemble

Three YOLO models with complementary strengths:

| Model | Training Bias | Weight | Strength |
|-------|--------------|--------|----------|
| YOLOv8s Improved | Synthetic-dominated | 2.0 | High recall for small defects |
| YOLOv8s RealBal | Real data dominated | 2.0 | Accurate classification |
| YOLOv8m UniT | Knowledge transfer | 1.0 | Strong discrimination |

### Pillar 3: Multi-Layer DINOv2 Orthogonal Verification

```
DINOv2 ViT-B/14 @896px → Layers 6+9+12 (2304-dim)
    ↓
Per-class prototype computation → Cosine similarity matching
    ↓
Confidence calibration: agree → boost / disagree → penalize
```

The DINOv2 channel provides an **independent "second vote"** on YOLO's classifications, leveraging the ViT's large-scale pretrained semantic knowledge to catch false positives that YOLO's synthetic-trained classification head might miss.

---

## Project Structure

```
TM-fewshot-detection/
├── README.md                    # English documentation (this file)
├── README_CN.md                 # Chinese documentation
├── requirements.txt             # Python dependencies
│
├── configs/                     # YOLO dataset configurations
│   ├── dataset_aug.yaml         # Stage 1: synthetic + real (4:1)
│   ├── dataset_realbal.yaml     # Stage 2: pure real distribution
│   └── dataset_realonly.yaml    # Stage 2 alternative: real only
│
├── scripts/                     # Training & data preparation
│   ├── train_yolo.py            # YOLO training entry point
│   ├── augment_offline.py       # Offline data augmentation (albumentations)
│   └── few_shot_adapt.py        # ProtoYOLO few-shot adaptation
│
├── inference/                   # Inference pipelines
│   ├── infer_final.py           # ★ 5-scale TTA + 896px DINOv2 (best)
│   ├── infer_dinov2_enhanced.py # Simple DINOv2 enhanced inference
│   └── five_scale_tta.py        # 5-scale TTA reference script
│
├── models/                      # Model definitions
│   ├── dinov2_extractor.py      # DINOv2 multi-layer feature extractor
│   ├── proto_yolo.py            # ProtoYOLO meta-learning model
│   └── prototypical_network.py  # Prototypical network implementation
│
├── utils/                       # Utilities
│   ├── mask_to_bbox.py          # Mask → bounding box conversion
│   ├── mvtec_dataset.py         # MVTec dataset loader
│   ├── p0p1_improve.py          # Temperature calibration + adaptive IoU
│   ├── plan_b_filter.py         # CIF anomaly-based FP filtering
│   └── build_memory_competition.py # CIF hypergraph memory bank
│
├── weights/                     # Model weights (download separately)
│   └── README.md                # Weight download instructions
│
├── data/                        # Dataset directory (user-provided)
│   └── README.md
│
└── docs/                        # Additional documentation
    └── （empty - place design docs here）
```

---

## Quick Start

### 1. Installation

```bash
git clone <repo-url>
cd TM-fewshot-detection
pip install -r requirements.txt
```

### 2. Download Pretrained Weights

```bash
# DINOv2 ViT-B/14 checkpoint (~330MB)
export HF_ENDPOINT=https://hf-mirror.com  # Use mirror in China
python -c "
import timm
timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True,
    checkpoint_path='weights/dinov2_vitb14_pretrain.pth')
"

# YOLO base models (auto-downloaded by ultralytics)
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

### 3. Prepare Data

```
data/
├── train/
│   ├── normal/          # 104 normal (defect-free) images
│   └── defect/          # 60 defect images with .txt labels
└── test/
    └── image/           # Test images (*.jpg)
```

Labels must be in YOLO format: `<class_id> <x_center> <y_center> <width> <height>` (normalized 0-1).

### 4. Data Augmentation

```bash
# Generate 4800 synthetic training samples
python scripts/augment_offline.py --data_dir data/processed --num_aug 80
```

This produces:
- `data/processed_aug/` — ~6000 images (4800 synthetic + 1200 real, for Stage 1)
- `data/processed_realonly/` — ~2160 images (real oversampled, for Stage 2)

### 5. Train

```bash
# Stage 1: Synthetic pre-training
python scripts/train_yolo.py \
    --model yolov8s.pt \
    --data configs/dataset_aug.yaml \
    --epochs 500 \
    --project runs/train \
    --name stage1_synthetic

# Stage 2: Real data fine-tuning
python scripts/train_yolo.py \
    --model runs/train/stage1_synthetic/weights/best.pt \
    --data configs/dataset_realbal.yaml \
    --epochs 200 \
    --project runs/train \
    --name stage2_real
```

### 6. Inference

```bash
# Full pipeline: 5-scale TTA + 896px DINOv2 enhancement
python inference/infer_final.py
```

This will:
1. Load DINOv2 ViT-B/14 @896px
2. Compute 4-class prototypes from training data
3. Run 5-scale TTA with 3 YOLO models
4. Enhance detections with DINOv2 prototype matching
5. Apply adaptive IoU NMS
6. Output JSONs & package as ZIP

**Output format** (UTF-8 No-BOM JSON):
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

## Technical Innovations

### 1. Multi-Layer DINOv2 Orthogonal Verification

Unlike traditional anomaly detection methods that use only single-layer pretrained features, we fuse **three Transformer layers** (Layer 6: low-level texture, Layer 9: mid-level structure, Layer 12: high-level semantics) into a **2304-dimensional hierarchical representation**. A novel "YOLO recalls → DINOv2 verifies" dual-channel architecture provides independent classification verification.

### 2. Two-Stage Training with Extreme Oversampling

Rather than relying on complex meta-learning frameworks (which assume rich base classes that don't exist in this task), we propose a simple yet effective two-stage strategy: synthetic pre-training for general pattern learning → real fine-tuning with 25-35× oversampling for domain adaptation. Ablation studies show oversampling alone contributes **+6.1% mAP**, exceeding any model architecture improvement.

### 3. Differentiated Multi-Model Weighted Ensemble

Three YOLO models are trained with different data distribution biases and network capacities. Weights are assigned based on per-class validation performance rather than equal voting, ensuring each defect type has a "specialist" model dominating its decision.

### 4. 5-Scale TTA + Adaptive IoU NMS

Five inference scales (480–1280) cover the full resolution spectrum, from global context for large defects to pixel-level detail for sub-10px particles. Per-class IoU thresholds (0.40–0.55) account for class-specific size characteristics, preventing over-suppression of tiny defects while allowing reasonable overlap for large ones.

### 5. End-to-End Reproducible Pipeline

The entire workflow — from prototype computation through multi-model inference, feature enhancement, NMS, to output packaging — is encapsulated in a single script (`infer_final.py`). No manual intervention, no intermediate storage. Output strictly conforms to competition specifications.

---

## Experimental Results

### Ablation Study

| Ablation | mAP Impact | Significance |
|----------|-----------|--------------|
| Remove real oversampling | **-6.1%** | Most critical single factor |
| Remove DINOv2 enhancement | -3.1% | Orthogonal verification reduces false positives |
| Single-layer → Multi-layer DINOv2 | +1.0% | Hierarchical features outperform single layer |
| Equal-weight → Weighted ensemble | +0.8% | Differentiated weights improve over uniform |
| Fixed IoU → Adaptive IoU NMS | +0.3% | Marginal but principled gain |
| 1-scale → 5-scale TTA | **+14.7% det rate** | Most significant detection rate improvement |
| 448px → 896px DINOv2 | +0.7% det rate | Negligible cost (+37s) for worthwhile gain |

### Iteration History

| Version | Method | mAP@0.5 | Det Rate |
|---------|--------|---------|----------|
| v1 | YOLOv8s single model (synthetic) | 0.277 | ~66% |
| v2 | + 3-model ensemble (equal weight) | 0.294 | ~82% |
| v3 | + DINOv1 single-layer (768-dim) | 0.303 | ~91% |
| v4 | + DINOv2 multi-layer (2304-dim) | 0.306 | ~94% |
| **v5** | **+ 896px + 5-scale TTA** | — | **95.1%** |

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 8GB VRAM (RTX 3070+) | 16GB+ (RTX 4080+) |
| RAM | 16GB | 32GB |
| Storage | 20GB | 50GB |
| OS | Linux / Windows | Linux (Ubuntu 20.04+) |

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{tm-fewshot-detection,
  title={TM-fewshot-detection: Few-Shot Electronics Defect Detection via Multi-Layer DINOv2 Enhancement},
  author={TianMao Team},
  year={2025},
  howpublished={\url{https://github.com/<repo>/TM-fewshot-detection}},
}
```

---

## License

This project is provided for research and educational purposes.

---

## Acknowledgments

- [DINOv2](https://github.com/facebookresearch/dinov2) — Facebook Research
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [timm](https://github.com/huggingface/pytorch-image-models) — HuggingFace
- [CIF](https://github.com/cao-cong/CIF) — Hypergraph-based anomaly detection (AAAI 2026)
