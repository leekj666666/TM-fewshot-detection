"""Final inference: 5-scale TTA + DINOv2 enhance + adaptive IoU — for round 2 test set"""
import json, os, time, shutil, zipfile
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from ultralytics import YOLO
import timm
from collections import defaultdict

SCALES = [480, 640, 800, 1024, 1280]
DINO_SIZE, DINO_SIDE = 896, 64
MERGE_6TO4 = {0:0, 1:1, 2:2, 3:2, 4:3, 5:3}
NAMES_4 = ['collision', 'dirt', 'plain particle', 'scratch']
CLASS_IOU = {'collision': 0.55, 'dirt': 0.50, 'plain particle': 0.45, 'scratch': 0.40}
TEST_DIR = r'c:\Users\houjia\少样本检测\少样本条件下电子产品外观缺陷检测 - 复赛\提供比赛者\复赛数据\测试集\image'

class MLViT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('vit_base_patch14_dinov2.lvd142m',
            pretrained=False, checkpoint_path=r'c:\Users\houjia\少样本检测\CIF-main\checkpoints\dinov2_vitb14_pretrain.pth', img_size=448)
        old_pos = self.backbone.pos_embed.data
        ct = old_pos[:, :1, :]
        pts = old_pos[:, 1:, :].reshape(1, 32, 32, 768).permute(0, 3, 1, 2)
        npt = torch.nn.functional.interpolate(pts, size=(DINO_SIDE, DINO_SIDE), mode='bicubic')
        np2 = npt.permute(0, 2, 3, 1).reshape(1, DINO_SIDE*DINO_SIDE, 768)
        self.backbone.pos_embed = torch.nn.Parameter(torch.cat([ct, np2], dim=1))
        self.backbone.img_size = (DINO_SIZE, DINO_SIZE)
        self.backbone.patch_embed.img_size = (DINO_SIZE, DINO_SIZE)
        self.backbone.blocks = torch.nn.Sequential(*self.backbone.blocks[:12])
        self.out_layers = [5, 8, 11]
    def forward(self, x):
        x = self.backbone.patch_embed(x); x = self.backbone._pos_embed(x); x = self.backbone.norm_pre(x)
        feats = []
        for i, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if i in self.out_layers: feats.append(self.backbone.norm(x)[:, 1:].permute(0, 2, 1))
        return torch.cat(feats, dim=1)

print('Loading DINOv2...')
dino_ext = MLViT().cuda().eval()
dino_trans = transforms.Compose([
    transforms.Resize((DINO_SIZE, DINO_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Prototypes
lbl_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\labels\train')
img_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\images\train')
class_feats = {0:[], 1:[], 2:[], 3:[]}
for lbl_path in tqdm(list(lbl_dir.glob('*.txt')), desc='Proto'):
    img_path = img_dir / (lbl_path.stem + '.jpg')
    if not img_path.exists(): continue
    with open(lbl_path) as f: lines = f.readlines()
    if not lines: continue
    try:
        t = dino_trans(Image.open(img_path).convert('RGB')).unsqueeze(0).cuda()
        with torch.no_grad(): feats = dino_ext(t)
    except: continue
    for line in lines:
        p = line.strip().split()
        if len(p) < 5: continue
        c4 = MERGE_6TO4.get(int(p[0]), 0)
        cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        py1, py2 = max(0, int((cy-h/2)*DINO_SIDE)), min(DINO_SIDE-1, int((cy+h/2)*DINO_SIDE)) + 1
        px1, px2 = max(0, int((cx-w/2)*DINO_SIDE)), min(DINO_SIDE-1, int((cx+w/2)*DINO_SIDE)) + 1
        idxs = [py*DINO_SIDE+px for py in range(py1, py2) for px in range(px1, px2)]
        if idxs: class_feats[c4].append(feats[0, :, idxs].mean(dim=1).cpu().numpy())

protos = {}
for c in range(4):
    protos[NAMES_4[c]] = torch.tensor(np.mean(class_feats[c], axis=0)).cuda() if class_feats[c] else torch.zeros(2304).cuda()

# YOLO
BASE = r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\runs\detect\runs\detect\experiments'
models = [
    (YOLO(f'{BASE}/finetune_8s_improved_s2/weights/best.pt'), 2.0),
    (YOLO(f'{BASE}/finetune_6cls_realbal/weights/last.pt'), 2.0),
    (YOLO(f'{BASE}/finetune_8m_unit_s2/weights/best.pt'), 1.0),
]

# 5-Scale TTA
test_files = sorted(Path(TEST_DIR).glob('*.jpg'))
OUT = r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_final\json'
os.makedirs(OUT, exist_ok=True)

t0 = time.time()
results_by_scale = []
for scale in SCALES:
    scale_results = []
    for model, weight in models:
        r = list(model.predict(source=TEST_DIR, imgsz=scale, conf=0.05, iou=0.5, augment=True, stream=True, verbose=False))
        scale_results.append((r, weight))
    results_by_scale.append(scale_results)
    print(f'Scale {scale}: {time.time()-t0:.0f}s')

# Merge
has_det = total_dets = enhanced_ct = 0
for i in tqdm(range(len(test_files)), desc='Merge'):
    name = test_files[i].name
    all_boxes = []
    for scale_results in results_by_scale:
        for results, weight in scale_results:
            r = results[i]
            if r.boxes is not None and len(r.boxes) > 0:
                for bx, cid, cf in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist(), r.boxes.conf.cpu().tolist()):
                    if cf >= 0.10: all_boxes.append({'bbox': bx, 'cls': int(cid), 'conf': float(cf) * weight})
    if not all_boxes:
        with open(os.path.join(OUT, Path(name).stem + '.json'), 'wb') as f:
            f.write(json.dumps({'image_id': name, 'annotations': []}, ensure_ascii=False, indent=2).encode('utf-8'))
        continue

    all_boxes.sort(key=lambda x: x['conf'], reverse=True)
    kept = []
    for box in all_boxes:
        if box['conf'] < 0.20: continue
        dup = False
        for k in kept:
            x1a, y1a, x2a, y2a = box['bbox']; x1b, y1b, x2b, y2b = k['bbox']
            xi1, yi1 = max(x1a, x1b), max(y1a, y1b); xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
            inter = max(0, xi2-xi1) * max(0, yi2-yi1)
            aa = (x2a-x1a)*(y2a-y1a); ab = (x2b-x1b)*(y2b-y1b)
            if inter/(aa+ab-inter+1e-6) > 0.5: dup = True; break
        if not dup: kept.append(box)

    # DINOv2
    try:
        img = Image.open(test_files[i]).convert('RGB')
        w_img, h_img = img.size
        t = dino_trans(img).unsqueeze(0).cuda()
        with torch.no_grad(): dinof = dino_ext(t)
    except: dinof = None

    enhanced_anns = []
    for box in kept:
        conf = box['conf'] / 2.0; cls_4 = MERGE_6TO4.get(box['cls'] % 6, box['cls'] % 4); label = NAMES_4[cls_4]
        if dinof is not None:
            x1, y1, x2, y2 = box['bbox']
            px1, py1 = max(0, int(x1/w_img*DINO_SIDE)), max(0, int(y1/h_img*DINO_SIDE))
            px2, py2 = min(DINO_SIDE-1, int(x2/w_img*DINO_SIDE))+1, min(DINO_SIDE-1, int(y2/h_img*DINO_SIDE))+1
            idxs = [py*DINO_SIDE+px for py in range(py1, py2) for px in range(px1, px2)]
            rf = dinof[0, :, idxs].mean(dim=1) if idxs else dinof[0, :, DINO_SIDE*DINO_SIDE//2]
            rn = torch.nn.functional.normalize(rf.unsqueeze(0), dim=1)
            sims = {cn: float((rn * torch.nn.functional.normalize(proto.unsqueeze(0), dim=1)).sum().item()) for cn, proto in protos.items()}
            best_cls = max(sims, key=sims.get); best_sim = sims[best_cls]
            if best_cls == label and best_sim > 0.55:
                boost = 0.20 if best_sim > 0.80 else (0.12 if best_sim > 0.70 else (0.06 if best_sim > 0.60 else 0.03))
                conf = min(1.0, conf + boost); enhanced_ct += 1
            elif best_sim < 0.30: conf = round(conf * 0.85, 6)
        enhanced_anns.append({'label': label, 'bbox': [round(box['bbox'][0],2), round(box['bbox'][1],2), round(box['bbox'][2],2), round(box['bbox'][3],2)], 'confidence': round(min(conf, 1.0), 6)})

    # Adaptive IoU NMS
    enhanced_anns.sort(key=lambda x: x['confidence'], reverse=True)
    final = []
    for ann in enhanced_anns:
        cls_iou = CLASS_IOU.get(ann['label'], 0.50); dup = False
        for k in final:
            if ann['label'] != k['label']: continue
            x1a, y1a, x2a, y2a = ann['bbox']; x1b, y1b, x2b, y2b = k['bbox']
            xi1, yi1 = max(x1a, x1b), max(y1a, y1b); xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
            inter = max(0, xi2-xi1) * max(0, yi2-yi1)
            aa = (x2a-x1a)*(y2a-y1a); ab = (x2b-x1b)*(y2b-y1b)
            if inter/(aa+ab-inter+1e-6) >= cls_iou: dup = True; break
        if not dup: final.append(ann)

    if final: has_det += 1; total_dets += len(final)
    with open(os.path.join(OUT, Path(name).stem + '.json'), 'wb') as f:
        f.write(json.dumps({'image_id': name, 'annotations': final}, ensure_ascii=False, indent=2).encode('utf-8'))

elapsed = time.time() - t0
pct = enhanced_ct*100//max(1,total_dets)
print(f'Final: {has_det}/{len(test_files)} ({has_det*100//len(test_files)}%), {total_dets} boxes, {elapsed:.0f}s')
print(f'Enhanced: {enhanced_ct} ({pct}%)')

# Package
folder = '少样本条件下电子产品外观缺陷检测_天毛战队_复赛'
base = r'c:\Users\houjia\少样本检测'
for d in [f'{base}/{folder}', f'{base}/{folder}.zip']:
    if os.path.exists(d): (shutil.rmtree if os.path.isdir(d) else os.remove)(d)
os.makedirs(f'{base}/{folder}')
for f in os.listdir(OUT): shutil.copy2(os.path.join(OUT,f), f'{base}/{folder}/{f}')
with zipfile.ZipFile(f'{base}/{folder}.zip','w',zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(f'{base}/{folder}')): zf.write(f'{base}/{folder}/{f}', f'{folder}/{f}')
zp = os.path.join(base, folder + '.zip')
print(f'Package: {os.path.getsize(zp)/1024:.0f}KB')
