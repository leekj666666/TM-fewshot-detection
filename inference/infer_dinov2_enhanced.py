"""DINOv2 Enhanced inference for round 2 test set (853 images).
Replicates the approach that achieved 0.306 mAP:
- 3-model YOLO ensemble (2×v8s + 1×v8m)
- Multi-layer DINOv2 ViT-B/14 @448px (layers 6,9,12 → 2304-dim)
- Simple confidence boost via prototype matching
- Standard IoU=0.5 NMS
"""
import json, os, time, shutil, zipfile
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from ultralytics import YOLO
import timm

# ===== Config =====
DINO_SIZE = 448
DINO_SIDE = DINO_SIZE // 14  # 32
MERGE_6TO4 = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3}
NAMES_4 = ['collision', 'dirt', 'plain particle', 'scratch']
TEST_DIR = r'c:\Users\houjia\少样本检测\少样本条件下电子产品外观缺陷检测 - 复赛\提供比赛者\复赛数据\测试集\image'

# ===== DINOv2 Multi-Layer @448px =====
class MultiLayerViT(torch.nn.Module):
    """DINOv2 ViT-B/14 with multi-layer output at native 448px (no interpolation needed)."""
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('vit_base_patch14_dinov2.lvd142m',
            pretrained=False,
            checkpoint_path=r'c:\Users\houjia\少样本检测\CIF-main\checkpoints\dinov2_vitb14_pretrain.pth',
            img_size=DINO_SIZE)
        self.backbone.blocks = torch.nn.Sequential(*self.backbone.blocks[:12])
        self.out_layers = [5, 8, 11]  # layers 6, 9, 12 (0-indexed)

    def forward(self, x):
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x)
        feats = []
        for i, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if i in self.out_layers:
                feats.append(self.backbone.norm(x)[:, 1:].permute(0, 2, 1))
        return torch.cat(feats, dim=1)  # [B, 2304, N]

# ===== Load DINOv2 =====
print('Loading DINOv2 multi-layer @448px...')
dino_ext = MultiLayerViT().cuda().eval()
dino_trans = transforms.Compose([
    transforms.Resize((DINO_SIZE, DINO_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ===== Compute 4-class prototypes from training data =====
print('Computing DINOv2 prototypes (2304-dim)...')
lbl_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\labels\train')
img_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\images\train')

class_feats = {0: [], 1: [], 2: [], 3: []}
for lbl_path in tqdm(list(lbl_dir.glob('*.txt')), desc='Proto'):
    img_path = img_dir / (lbl_path.stem + '.jpg')
    if not img_path.exists():
        continue
    with open(lbl_path) as f:
        lines = f.readlines()
    if not lines:
        continue
    try:
        t = dino_trans(Image.open(img_path).convert('RGB')).unsqueeze(0).cuda()
        with torch.no_grad():
            feats = dino_ext(t)  # [1, 2304, 1024]
    except:
        continue
    for line in lines:
        p = line.strip().split()
        if len(p) < 5:
            continue
        c4 = MERGE_6TO4.get(int(p[0]), 0)
        cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        # Map bbox to DINOv2 patch grid (32x32)
        py1 = max(0, int((cy - h/2) * DINO_SIDE))
        py2 = min(DINO_SIDE - 1, int((cy + h/2) * DINO_SIDE)) + 1
        px1 = max(0, int((cx - w/2) * DINO_SIDE))
        px2 = min(DINO_SIDE - 1, int((cx + w/2) * DINO_SIDE)) + 1
        idxs = [py * DINO_SIDE + px for py in range(py1, py2) for px in range(px1, px2)]
        if idxs:
            class_feats[c4].append(feats[0, :, idxs].mean(dim=1).cpu().numpy())

protos = {}
for c in range(4):
    if class_feats[c]:
        protos[NAMES_4[c]] = torch.tensor(np.mean(class_feats[c], axis=0)).cuda()
    else:
        protos[NAMES_4[c]] = torch.zeros(2304).cuda()
    print(f'  {NAMES_4[c]}: {len(class_feats[c])} bboxes')

# ===== Load YOLO models =====
BASE = r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\runs\detect\runs\detect\experiments'
models = [
    (YOLO(f'{BASE}/finetune_8s_improved_s2/weights/best.pt'), 2.0),
    (YOLO(f'{BASE}/finetune_6cls_realbal/weights/last.pt'), 2.0),
    (YOLO(f'{BASE}/finetune_8m_unit_s2/weights/best.pt'), 1.0),
]

# ===== YOLO inference on round 2 test set =====
test_files = sorted(Path(TEST_DIR).glob('*.jpg'))
print(f'\nRunning YOLO ensemble on {len(test_files)} test images...')

OUT = r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_dinov2_enhanced\json'
os.makedirs(OUT, exist_ok=True)

t0 = time.time()

# Single-scale inference (640px — standard for DINOv2_Enhanced approach)
all_results = []
for model, weight in models:
    results = list(model.predict(source=TEST_DIR, imgsz=640, conf=0.05, iou=0.5,
                                  augment=True, stream=True, verbose=False))
    all_results.append((results, weight))
    print(f'  Model done: {time.time() - t0:.0f}s')

# ===== Merge + DINOv2 Enhance =====
print('Merging and enhancing with DINOv2...')
has_det = total_dets = enhanced_ct = 0

for i in tqdm(range(len(test_files)), desc='Merge'):
    name = test_files[i].name
    all_boxes = []

    # Collect from all models
    for results, weight in all_results:
        r = results[i]
        if r.boxes is not None and len(r.boxes) > 0:
            for bx, cid, cf in zip(r.boxes.xyxy.cpu().tolist(),
                                    r.boxes.cls.cpu().tolist(),
                                    r.boxes.conf.cpu().tolist()):
                if cf >= 0.10:
                    all_boxes.append({
                        'bbox': bx,
                        'cls': int(cid),
                        'conf': float(cf) * weight
                    })

    if not all_boxes:
        with open(os.path.join(OUT, Path(name).stem + '.json'), 'wb') as f:
            f.write(json.dumps({'image_id': name, 'annotations': []},
                      ensure_ascii=False, indent=2).encode('utf-8'))
        continue

    # Sort by confidence, apply standard NMS (IoU=0.5) pre-dedup
    all_boxes.sort(key=lambda x: x['conf'], reverse=True)
    kept = []
    for box in all_boxes:
        if box['conf'] < 0.20:
            continue
        dup = False
        for k in kept:
            x1a, y1a, x2a, y2a = box['bbox']
            x1b, y1b, x2b, y2b = k['bbox']
            xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
            xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            aa = (x2a - x1a) * (y2a - y1a)
            ab = (x2b - x1b) * (y2b - y1b)
            if inter / (aa + ab - inter + 1e-6) > 0.5:
                dup = True
                break
        if not dup:
            kept.append(box)

    # DINOv2 feature extraction for this image
    try:
        img = Image.open(test_files[i]).convert('RGB')
        w_img, h_img = img.size
        t = dino_trans(img).unsqueeze(0).cuda()
        with torch.no_grad():
            dinof = dino_ext(t)  # [1, 2304, 1024]
    except:
        dinof = None

    # DINOv2 enhancement: simple prototype matching
    final_anns = []
    for box in kept:
        conf = box['conf'] / 2.0  # denormalize weight (sum of weights = 5.0, so conf/5*2.5 ≈ conf/2)
        cls_4 = MERGE_6TO4.get(box['cls'] % 6, box['cls'] % 4)
        label = NAMES_4[cls_4]

        if dinof is not None:
            # Extract region feature from DINOv2 patch grid
            x1, y1, x2, y2 = box['bbox']
            px1 = max(0, int(x1 / w_img * DINO_SIDE))
            py1 = max(0, int(y1 / h_img * DINO_SIDE))
            px2 = min(DINO_SIDE - 1, int(x2 / w_img * DINO_SIDE)) + 1
            py2 = min(DINO_SIDE - 1, int(y2 / h_img * DINO_SIDE)) + 1
            idxs = [py * DINO_SIDE + px for py in range(py1, py2) for px in range(px1, px2)]
            if idxs:
                rf = dinof[0, :, idxs].mean(dim=1)
            else:
                rf = dinof[0, :, DINO_SIDE * DINO_SIDE // 2]

            # Cosine similarity with prototypes
            rn = torch.nn.functional.normalize(rf.unsqueeze(0), dim=1)
            sims = {}
            for cn, proto in protos.items():
                sims[cn] = float(
                    (rn * torch.nn.functional.normalize(proto.unsqueeze(0), dim=1)).sum().item()
                )

            best_cls = max(sims, key=sims.get)
            best_sim = sims[best_cls]

            # DINOv2_Enhanced: simple binary boost (no temperature calibration)
            if best_cls == label and best_sim > 0.50:
                conf = min(1.0, conf + 0.10)  # +10% for agreement
                enhanced_ct += 1
            elif best_sim < 0.25:
                conf = round(conf * 0.85, 6)  # -15% for very uncertain

        final_anns.append({
            'label': label,
            'bbox': [round(box['bbox'][0], 2), round(box['bbox'][1], 2),
                     round(box['bbox'][2], 2), round(box['bbox'][3], 2)],
            'confidence': round(min(conf, 1.0), 6)
        })

    # Standard NMS (IoU=0.5)
    final_anns.sort(key=lambda x: x['confidence'], reverse=True)
    final = []
    for ann in final_anns:
        dup = False
        for k in final:
            if ann['label'] != k['label']:
                continue
            x1a, y1a, x2a, y2a = ann['bbox']
            x1b, y1b, x2b, y2b = k['bbox']
            xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
            xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            aa = (x2a - x1a) * (y2a - y1a)
            ab = (x2b - x1b) * (y2b - y1b)
            if inter / (aa + ab - inter + 1e-6) >= 0.5:
                dup = True
                break
        if not dup:
            final.append(ann)

    if final:
        has_det += 1
        total_dets += len(final)

    with open(os.path.join(OUT, Path(name).stem + '.json'), 'wb') as f:
        f.write(json.dumps({'image_id': name, 'annotations': final},
                  ensure_ascii=False, indent=2).encode('utf-8'))

elapsed = time.time() - t0
print(f'\nDINOv2 Enhanced: {has_det}/{len(test_files)} ({has_det*100//len(test_files)}%), '
      f'{total_dets} boxes, {elapsed:.0f}s')
print(f'Enhanced: {enhanced_ct} boxes')

# ===== Package =====
folder = '少样本条件下电子产品外观缺陷检测_天毛战队_DINOv2_Enhanced_复赛'
base = r'c:\Users\houjia\少样本检测'
for d in [f'{base}/{folder}', f'{base}/{folder}.zip']:
    if os.path.exists(d):
        if os.path.isdir(d):
            shutil.rmtree(d)
        else:
            os.remove(d)
os.makedirs(f'{base}/{folder}')
for f in os.listdir(OUT):
    shutil.copy2(os.path.join(OUT, f), f'{base}/{folder}/{f}')
with zipfile.ZipFile(f'{base}/{folder}.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(f'{base}/{folder}')):
        zf.write(f'{base}/{folder}/{f}', f'{folder}/{f}')
zp = os.path.join(base, folder + '.zip')
print(f'Package: {os.path.getsize(zp)/1024:.0f}KB')
print(f'Output: {zp}')
