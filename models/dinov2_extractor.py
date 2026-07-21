"""
DINOv2 Multi-Layer Feature Extractor for Few-Shot Defect Detection.

Supports:
  - 448px native resolution (matching official checkpoint)
  - 896px resolution via bicubic interpolation of position embeddings
  - Multi-layer feature extraction (layers 6, 9, 12 → 2304-dim concatenation)
  - Prototype computation from training data

Usage:
  extractor = DINOv2Extractor(resolution=896, checkpoint_path='weights/dinov2_vitb14_pretrain.pth')
  features = extractor(images)  # [B, 2304, num_patches]
  prototypes = extractor.compute_prototypes(label_dir, img_dir, class_mapping)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import timm


class MultiLayerViT(nn.Module):
    """DINOv2 ViT-B/14 with configurable multi-layer output."""

    def __init__(
        self,
        checkpoint_path: str = 'weights/dinov2_vitb14_pretrain.pth',
        img_size: int = 448,
        out_layers: list = None,  # default: [5, 8, 11] → layers 6, 9, 12
        num_blocks: int = 12,
    ):
        super().__init__()
        if out_layers is None:
            out_layers = [5, 8, 11]

        self.img_size = img_size
        self.patch_size = 14
        self.side = img_size // self.patch_size  # 32 or 64
        self.out_layers = out_layers
        self.feat_dim = 768 * len(out_layers)  # 768 * 3 = 2304

        # Load base model at 448px
        self.backbone = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            pretrained=False,
            checkpoint_path=checkpoint_path,
            img_size=448,
        )

        # If target resolution != 448, interpolate position embeddings
        if img_size != 448:
            self._interpolate_pos_embed()

        # Truncate to desired number of blocks
        self.backbone.blocks = nn.Sequential(*self.backbone.blocks[:num_blocks])

    def _interpolate_pos_embed(self):
        """Bicubic interpolation from 32×32 → target_side×target_side."""
        old_pos = self.backbone.pos_embed.data  # [1, 1025, 768]
        cls_token = old_pos[:, :1, :]
        pos_tokens = old_pos[:, 1:, :].reshape(1, 32, 32, 768).permute(0, 3, 1, 2)
        new_pos_tokens = F.interpolate(
            pos_tokens, size=(self.side, self.side), mode='bicubic', align_corners=False
        )
        new_pos = new_pos_tokens.permute(0, 2, 3, 1).reshape(1, self.side * self.side, 768)
        self.backbone.pos_embed = nn.Parameter(torch.cat([cls_token, new_pos], dim=1))

        # CRITICAL: update internal size attributes, otherwise ViT forward checks fail
        self.backbone.img_size = (self.img_size, self.img_size)
        self.backbone.patch_embed.img_size = (self.img_size, self.img_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] normalized image tensor
        Returns:
            [B, feat_dim, num_patches] multi-layer concatenated features
        """
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x)

        feats = []
        for i, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if i in self.out_layers:
                # Remove CLS token, transpose to [B, 768, N]
                feats.append(self.backbone.norm(x)[:, 1:].permute(0, 2, 1))

        return torch.cat(feats, dim=1)  # [B, 2304, N]


class DINOv2Extractor:
    """High-level wrapper for DINOv2 feature extraction and prototype computation."""

    def __init__(self, resolution: int = 896, checkpoint_path: str = 'weights/dinov2_vitb14_pretrain.pth', device: str = 'cuda'):
        self.resolution = resolution
        self.device = device

        print(f'Loading DINOv2 ViT-B/14 @{resolution}px (2304-dim)...')
        self.model = MultiLayerViT(
            checkpoint_path=checkpoint_path,
            img_size=resolution,
            out_layers=[5, 8, 11],  # layers 6, 9, 12
        ).to(device).eval()

        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        self.prototype_cache = {}

    @torch.no_grad()
    def extract(self, image):
        """Extract multi-layer features from a PIL Image or tensor."""
        if isinstance(image, Image.Image):
            image = image.convert('RGB')
            t = self.transform(image).unsqueeze(0).to(self.device)
        elif isinstance(image, torch.Tensor):
            t = image.to(self.device)
        else:
            raise TypeError(f'Expected PIL Image or torch.Tensor, got {type(image)}')
        return self.model(t)  # [1, 2304, N]

    @torch.no_grad()
    def compute_prototypes(
        self,
        label_dir: str,
        img_dir: str,
        class_mapping: dict = None,  # e.g. {0:0, 1:1, 2:2, 3:2, 4:3, 5:3} for 6→4 merge
        class_names: list = None,    # ['collision', 'dirt', 'plain particle', 'scratch']
    ) -> dict:
        """
        Compute class prototypes from labeled training data.

        Args:
            label_dir: Path to YOLO-format label directory (*.txt)
            img_dir: Path to corresponding image directory (*.jpg)
            class_mapping: Dict mapping source class_id → target class_id
            class_names: List of target class names

        Returns:
            dict: {class_name: torch.Tensor[feat_dim]} prototype dictionary
        """
        if class_mapping is None:
            class_mapping = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3}
        if class_names is None:
            class_names = ['collision', 'dirt', 'plain particle', 'scratch']

        num_classes = len(class_names)
        class_feats = {c: [] for c in range(num_classes)}
        side = self.resolution // 14

        lbl_dir = Path(label_dir)
        img_dir = Path(img_dir)

        for lbl_path in tqdm(list(lbl_dir.glob('*.txt')), desc='Computing prototypes'):
            img_path = img_dir / (lbl_path.stem + '.jpg')
            if not img_path.exists():
                continue

            with open(lbl_path) as f:
                lines = f.readlines()
            if not lines:
                continue

            try:
                feats = self.extract(Image.open(img_path))  # [1, 2304, side*side]
            except Exception:
                continue

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                src_cls = int(parts[0])
                target_cls = class_mapping.get(src_cls, 0)

                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

                # Map normalized bbox to patch grid
                py1 = max(0, int((cy - h / 2) * side))
                py2 = min(side - 1, int((cy + h / 2) * side)) + 1
                px1 = max(0, int((cx - w / 2) * side))
                px2 = min(side - 1, int((cx + w / 2) * side)) + 1

                idxs = [py * side + px for py in range(py1, py2) for px in range(px1, px2)]
                if idxs:
                    class_feats[target_cls].append(
                        feats[0, :, idxs].mean(dim=1).cpu().numpy()
                    )

        # Build prototypes
        prototypes = {}
        for c in range(num_classes):
            if class_feats[c]:
                prototypes[class_names[c]] = torch.tensor(
                    np.mean(class_feats[c], axis=0), device=self.device
                )
            else:
                prototypes[class_names[c]] = torch.zeros(self.model.feat_dim, device=self.device)

            print(f'  {class_names[c]}: {len(class_feats[c])} bboxes → prototype [{self.model.feat_dim}]')

        self.prototype_cache = prototypes
        return prototypes

    @torch.no_grad()
    def match(self, features, bbox, img_width, img_height):
        """
        Compute cosine similarity between a bbox region's features and all prototypes.

        Args:
            features: [1, feat_dim, num_patches] extracted features
            bbox: [x1, y1, x2, y2] in absolute pixel coordinates
            img_width, img_height: original image dimensions

        Returns:
            dict: {class_name: cosine_similarity_score}
        """
        side = self.resolution // 14
        x1, y1, x2, y2 = bbox
        px1 = max(0, int(x1 / img_width * side))
        py1 = max(0, int(y1 / img_height * side))
        px2 = min(side - 1, int(x2 / img_width * side)) + 1
        py2 = min(side - 1, int(y2 / img_height * side)) + 1

        idxs = [py * side + px for py in range(py1, py2) for px in range(px1, px2)]
        if idxs:
            region_feat = features[0, :, idxs].mean(dim=1)
        else:
            region_feat = features[0, :, side * side // 2]

        rn = F.normalize(region_feat.unsqueeze(0), dim=1)
        sims = {}
        for cls_name, proto in self.prototype_cache.items():
            pn = F.normalize(proto.unsqueeze(0), dim=1)
            sims[cls_name] = float((rn * pn).sum().item())

        return sims
