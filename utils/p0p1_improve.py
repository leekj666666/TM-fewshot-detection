"""P0+P1: 896px multi-layer DINOv2 + temperature calibration + adaptive IoU"""
import json, os, shutil, zipfile
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import timm
from collections import defaultdict

IMG_SIZE = 896
SIDE = IMG_SIZE // 14  # 64

class MultiLayerViT(torch.nn.Module):
    """DINOv2 with multi-layer output (layers 6, 9, 12)"""
    def __init__(self):
        super().__init__()
        # Load at 448px (matching checkpoint), then interpolate to 896px
        self.backbone = timm.create_model('vit_base_patch14_dinov2.lvd142m',
            pretrained=False, checkpoint_path='checkpoints/dinov2_vitb14_pretrain.pth', img_size=448)
        # Interpolate position embedding from 32x32 (448px) to 64x64 (896px)
        old_pos = self.backbone.pos_embed.data  # [1, 1025, 768] = 32*32+CLS
        old_n = 32  # 448/14
        new_n = IMG_SIZE // 14  # 64
        cls_token = old_pos[:, :1, :]
        pos_tokens = old_pos[:, 1:, :].reshape(1, old_n, old_n, 768).permute(0, 3, 1, 2)
        new_pos_tokens = torch.nn.functional.interpolate(pos_tokens, size=(new_n, new_n), mode='bicubic', align_corners=False)
        new_pos = new_pos_tokens.permute(0, 2, 3, 1).reshape(1, new_n*new_n, 768)
        self.backbone.pos_embed = torch.nn.Parameter(torch.cat([cls_token, new_pos], dim=1))
        # Fix img_size to match new resolution
        self.backbone.img_size = (IMG_SIZE, IMG_SIZE)
        self.backbone.patch_embed.img_size = (IMG_SIZE, IMG_SIZE)
        self.backbone.blocks = torch.nn.Sequential(*self.backbone.blocks[:12])
        self.out_layers = [5, 8, 11]  # 0-indexed: layers 6, 9, 12
    def forward(self, x, multi_layer=True):
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x)
        if multi_layer:
            feats = []
            for i, blk in enumerate(self.backbone.blocks):
                x = blk(x)
                if i in self.out_layers:
                    feats.append(self.backbone.norm(x)[:, 1:].permute(0, 2, 1))
            return torch.cat(feats, dim=1)  # [B, 2304, N]
        else:
            for blk in self.backbone.blocks: x = blk(x)
            x = self.backbone.norm(x)
            return x[:, 1:].permute(0, 2, 1)

print(f'Loading DINOv2 multi-layer @{IMG_SIZE}px...')
extractor = MultiLayerViT().cuda().eval()
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
FEAT_DIM = 2304  # 768 * 3 layers

# ===== #1+#4: Multi-layer DINOv2 Prototypes at 896px =====
print(f'Computing multi-layer prototypes ({FEAT_DIM}dim)...')
MERGE = {0:0, 1:1, 2:2, 3:2, 4:3, 5:3}
NAMES = ['collision', 'dirt', 'plain particle', 'scratch']
lbl_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\labels\train')
img_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\images\train')
class_feats = {0:[], 1:[], 2:[], 3:[]}

for lbl_path in tqdm(list(lbl_dir.glob('*.txt')), desc='Proto'):
    img_path = img_dir / (lbl_path.stem + '.jpg')
    if not img_path.exists(): continue
    with open(lbl_path) as f: lines = f.readlines()
    if not lines: continue
    try:
        t = transform(Image.open(img_path).convert('RGB')).unsqueeze(0).cuda()
        with torch.no_grad(): feats = extractor(t)
    except: continue
    for line in lines:
        p = line.strip().split()
        if len(p) < 5: continue
        c4 = MERGE.get(int(p[0]), 0)
        cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        py1, py2 = max(0, int((cy-h/2)*SIDE)), min(SIDE-1, int((cy+h/2)*SIDE)) + 1
        px1, px2 = max(0, int((cx-w/2)*SIDE)), min(SIDE-1, int((cx+w/2)*SIDE)) + 1
        idxs = [py*SIDE+px for py in range(py1, py2) for px in range(px1, px2)]
        if idxs:
            class_feats[c4].append(feats[0, :, idxs].mean(dim=1).cpu().numpy())

dino_protos = {}
for c in range(4):
    dino_protos[NAMES[c]] = torch.tensor(np.mean(class_feats[c], axis=0)).cuda() if class_feats[c] else torch.zeros(FEAT_DIM).cuda()
    print(f'  {NAMES[c]}: {len(class_feats[c])} bboxes')

# ===== #1+#4+#6: Enhance YOLO with temperature calibration =====
print('Enhancing YOLO with multi-layer DINOv2 + temp calibration...')
yolo_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_unit_fusion\json')
json_files = sorted(yolo_dir.glob('*.json'))
OUT = r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_p0p1\json'
os.makedirs(OUT, exist_ok=True)

enhanced = total = 0
all_anns_by_img = []

# P0#5: Per-class adaptive IoU thresholds
CLASS_IOU = {'collision': 0.55, 'dirt': 0.50, 'plain particle': 0.45, 'scratch': 0.40}

for jf in tqdm(json_files, desc='Enhance'):
    with open(jf, 'r', encoding='utf-8') as f: data = json.load(f)
    img_name = data['image_id']
    anns = data.get('annotations', [])
    if not anns:
        all_anns_by_img.append((data, img_name, []))
        continue
    img_path = os.path.join(r'c:\Users\houjia\少样本检测\dataset\test\image', img_name)
    if not os.path.exists(img_path):
        all_anns_by_img.append((data, img_name, []))
        continue
    try:
        img = Image.open(img_path).convert('RGB')
        w_img, h_img = img.size
        t = transform(img).unsqueeze(0).cuda()
        with torch.no_grad(): feats = extractor(t)
    except:
        all_anns_by_img.append((data, img_name, []))
        continue

    enhanced_anns = []
    for ann in anns:
        total += 1
        bbox, conf, label = ann['bbox'], ann['confidence'], ann['label']
        x1, y1, x2, y2 = bbox
        px1, py1 = max(0, int(x1/w_img*SIDE)), max(0, int(y1/h_img*SIDE))
        px2, py2 = min(SIDE-1, int(x2/w_img*SIDE))+1, min(SIDE-1, int(y2/h_img*SIDE))+1
        idxs = [py*SIDE+px for py in range(py1, py2) for px in range(px1, px2)]
        if idxs:
            region_feat = feats[0, :, idxs].mean(dim=1)
        else:
            region_feat = feats[0, :, SIDE*SIDE//2]

        rn = torch.nn.functional.normalize(region_feat.unsqueeze(0), dim=1)
        sims = {}
        for cls_name, proto in dino_protos.items():
            sims[cls_name] = float((rn * torch.nn.functional.normalize(proto.unsqueeze(0), dim=1)).sum().item())

        best_cls = max(sims, key=sims.get)
        best_sim = sims[best_cls]

        # P1#6: Temperature-calibrated confidence
        if best_cls == label and best_sim > 0.55:
            if best_sim > 0.80:
                boost = 0.20  # Very confident: +20%
            elif best_sim > 0.70:
                boost = 0.12  # Confident: +12%
            elif best_sim > 0.60:
                boost = 0.06  # Moderately confident: +6%
            else:
                boost = 0.03  # Marginally confident: +3%
            new_conf = min(1.0, conf + boost)
            enhanced += 1
        elif best_sim < 0.30:
            new_conf = round(conf * 0.85, 6)  # Very uncertain: -15%
        else:
            new_conf = conf

        enhanced_anns.append({'label': label, 'bbox': bbox, 'confidence': round(new_conf, 6)})

    # P0#5: Per-class adaptive IoU NMS
    # Sort by confidence, then NMS per class with adaptive IoU
    enhanced_anns.sort(key=lambda x: x['confidence'], reverse=True)
    kept = []
    for ann in enhanced_anns:
        cls_iou = CLASS_IOU.get(ann['label'], 0.50)
        dup = False
        for k in kept:
            if ann['label'] != k['label']:  # Only NMS within same class
                continue
            x1a, y1a, x2a, y2a = ann['bbox']
            x1b, y1b, x2b, y2b = k['bbox']
            xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
            xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
            inter = max(0, xi2-xi1) * max(0, yi2-yi1)
            area_a = (x2a-x1a)*(y2a-y1a)
            area_b = (x2b-x1b)*(y2b-y1b)
            if inter/(area_a+area_b-inter+1e-6) >= cls_iou:
                dup = True; break
        if not dup:
            kept.append(ann)

    all_anns_by_img.append((data, img_name, kept))

# Write output
has_det = total_dets = 0
for data, img_name, kept in all_anns_by_img:
    if kept:
        has_det += 1
        total_dets += len(kept)
    out_data = {'image_id': img_name, 'annotations': kept}
    with open(os.path.join(OUT, Path(img_name).stem + '.json'), 'wb') as f:
        f.write(json.dumps(out_data, ensure_ascii=False, indent=2).encode('utf-8'))

pct_enhanced = enhanced*100//max(1,total)
print(f'P0+P1 Result: {has_det}/{len(json_files)} imgs, {total_dets} boxes')
print(f'Enhanced: {enhanced}/{total} ({pct_enhanced}%)')
print(f'Adaptive IoU: collision=0.55, dirt=0.50, particle=0.45, scratch=0.40')

# Package
folder = '少样本条件下电子产品外观缺陷检测_天毛战队_P0P1'
base = r'c:\Users\houjia\少样本检测'
for d in [f'{base}/{folder}', f'{base}/{folder}.zip']:
    if os.path.exists(d): (shutil.rmtree if os.path.isdir(d) else os.remove)(d)
os.makedirs(f'{base}/{folder}')
for f in os.listdir(OUT): shutil.copy2(os.path.join(OUT,f), f'{base}/{folder}/{f}')
with zipfile.ZipFile(f'{base}/{folder}.zip','w',zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(f'{base}/{folder}')): zf.write(f'{base}/{folder}/{f}', f'{folder}/{f}')
zip_path = os.path.join(base, folder + '.zip')
print(f'Package: {os.path.getsize(zip_path)/1024:.0f}KB')
