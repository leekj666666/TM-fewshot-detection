# Model Weights

Place the following weight files in this directory. None of them are tracked by
Git — they are either downloaded from HuggingFace or from this project's GitHub
Release.

## Required Weights

| File | Size | Source |
|------|------|--------|
| `dinov2_vitb14_pretrain.pth` | ~330MB | [HuggingFace](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m) or [HF Mirror](https://hf-mirror.com/timm/vit_base_patch14_dinov2.lvd142m) |
| `finetune_8s_improved_s2.pt` | ~22MB | [GitHub Release](../../releases) |
| `finetune_6cls_realbal.pt` | ~22MB | [GitHub Release](../../releases) |
| `finetune_8m_unit_s2.pt` | ~52MB | [GitHub Release](../../releases) |

## DINOv2 Backbone (download from HuggingFace)

The code loads DINOv2 from `weights/dinov2_vitb14_pretrain.pth`. Download the
checkpoint from HuggingFace and rename it to this filename:

```bash
# Via HuggingFace
wget https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m/resolve/main/model.safetensors
mv model.safetensors weights/dinov2_vitb14_pretrain.pth

# Or via hf-mirror (China)
export HF_ENDPOINT=https://hf-mirror.com
python -c "import timm; timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True)"
# then locate the cached file and copy it to weights/dinov2_vitb14_pretrain.pth
```

## YOLO Model Weights (download from GitHub Release)

These three fine-tuned YOLO weights are our training outputs:

- `finetune_8s_improved_s2.pt` - YOLOv8s Stage 1 (synthetic pre-training)
- `finetune_6cls_realbal.pt` - YOLOv8s Stage 2 (real fine-tuning)
- `finetune_8m_unit_s2.pt` - YOLOv8m Stage 2 (knowledge transfer)

### Download

Go to the [Releases page](../../releases) and download all three `.pt` files into
this `weights/` directory. Or via command line (replace the URL with the asset
URL shown on the release page):

```bash
wget https://github.com/leekj666666/TM-fewshot-detection/releases/download/v1.0/finetune_8s_improved_s2.pt -O weights/finetune_8s_improved_s2.pt
wget https://github.com/leekj666666/TM-fewshot-detection/releases/download/v1.0/finetune_6cls_realbal.pt   -O weights/finetune_6cls_realbal.pt
wget https://github.com/leekj666666/TM-fewshot-detection/releases/download/v1.0/finetune_8m_unit_s2.pt     -O weights/finetune_8m_unit_s2.pt
```

After downloading all four files, the `weights/` directory should contain:

```
weights/
├── README.md
├── dinov2_vitb14_pretrain.pth   # from HuggingFace
├── finetune_8s_improved_s2.pt   # from GitHub Release
├── finetune_6cls_realbal.pt     # from GitHub Release
└── finetune_8m_unit_s2.pt       # from GitHub Release
```

## Reproduce from Scratch

To retrain the YOLO weights yourself instead of downloading them, follow the
two-stage training pipeline in the main [README](../README.md) using the scripts
under `scripts/`.
