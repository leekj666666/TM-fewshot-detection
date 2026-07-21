"""Plan B: CIF anomaly map → FP filtering on large bboxes only."""
import json, os, shutil, zipfile
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import timm

IMG_SIZE = 448
SIDE = IMG_SIZE // 14  # 32

class ViTExtractorV2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('vit_base_patch14_dinov2.lvd142m',
            pretrained=False, checkpoint_path='checkpoints/dinov2_vitb14_pretrain.pth', img_size=IMG_SIZE)
        self.backbone.blocks = torch.nn.Sequential(*self.backbone.blocks[:12])
    def forward(self, x):
        x = self.backbone.patch_embed(x); x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x); x = self.backbone.blocks(x); x = self.backbone.norm(x)
        return x[:, 1:].permute(0, 2, 1)

print('Loading DINOv2 + memory...')
extractor = ViTExtractorV2().cuda().eval()
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

total_feats = torch.load('checkpoints/cif_memory/rgb_total_feats.pth').cuda()
memory_nodes = total_feats[:, :-1]
print(f'Memory: {memory_nodes.shape[0]} nodes, {memory_nodes.shape[1]} dim')

# Use DINOv2 Enhanced as base
yolo_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_dinov2\json')
if not yolo_dir.exists():
    yolo_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_unit_fusion\json')
json_files = sorted(yolo_dir.glob('*.json'))

OUT = r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\first_data\result_planb\json'
os.makedirs(OUT, exist_ok=True)

# Pass 1: global anomaly stats
all_anomaly = []
print('Pass 1: anomaly statistics...')
for jf in tqdm(json_files, desc='Pass1'):
    with open(jf, 'r', encoding='utf-8') as f: data = json.load(f)
    anns = data.get('annotations', [])
    if not anns: continue
    img_path = os.path.join(r'c:\Users\houjia\少样本检测\dataset\test\image', data['image_id'])
    if not os.path.exists(img_path): continue
    try:
        img = Image.open(img_path).convert('RGB')
        w_img, h_img = img.size
        t = transform(img).unsqueeze(0).cuda()
        with torch.no_grad(): feats = extractor(t)
    except: continue
    test_nodes = feats[0].permute(1, 0)
    min_dists = torch.full((test_nodes.shape[0],), float('inf'), device='cuda')
    for start in range(0, memory_nodes.shape[0], 128):
        end = min(start+128, memory_nodes.shape[0])
        dists = torch.cdist(test_nodes, memory_nodes[start:end])
        min_dists = torch.min(min_dists, dists.min(dim=1).values)
    for ann in anns:
        bbox = ann['bbox']
        area = (bbox[2]-bbox[0])*(bbox[3]-bbox[1])
        if area < 1000: continue
        px1, py1 = max(0, int(bbox[0]/w_img*SIDE)), max(0, int(bbox[1]/h_img*SIDE))
        px2, py2 = min(SIDE-1, int(bbox[2]/w_img*SIDE))+1, min(SIDE-1, int(bbox[3]/h_img*SIDE))+1
        idxs = [py*SIDE+px for py in range(py1, py2) for px in range(px1, px2)]
        if idxs:
            all_anomaly.append(min_dists[idxs].mean().item())

all_anomaly.sort()
FP_THRESH = np.percentile(all_anomaly, 15)
lo, hi = all_anomaly[0], all_anomaly[-1]
print(f'FP threshold (P15): {FP_THRESH:.4f}, range: [{lo:.4f}, {hi:.4f}]')

# Pass 2: apply filter
print('Pass 2: filtering...')
deboosted = total = total_large = 0
for jf in tqdm(json_files, desc='Pass2'):
    with open(jf, 'r', encoding='utf-8') as f: data = json.load(f)
    anns = data.get('annotations', [])
    if not anns:
        with open(os.path.join(OUT, jf.stem+'.json'), 'wb') as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8'))
        continue
    img_path = os.path.join(r'c:\Users\houjia\少样本检测\dataset\test\image', data['image_id'])
    if not os.path.exists(img_path):
        with open(os.path.join(OUT, jf.stem+'.json'), 'wb') as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8'))
        continue
    try:
        img = Image.open(img_path).convert('RGB')
        w_img, h_img = img.size
        t = transform(img).unsqueeze(0).cuda()
        with torch.no_grad(): feats = extractor(t)
    except:
        with open(os.path.join(OUT, jf.stem+'.json'), 'wb') as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8'))
        continue
    test_nodes = feats[0].permute(1, 0)
    min_dists = torch.full((test_nodes.shape[0],), float('inf'), device='cuda')
    for start in range(0, memory_nodes.shape[0], 128):
        end = min(start+128, memory_nodes.shape[0])
        dists = torch.cdist(test_nodes, memory_nodes[start:end])
        min_dists = torch.min(min_dists, dists.min(dim=1).values)

    new_anns = []
    for ann in anns:
        total += 1
        bbox, conf, label = ann['bbox'], ann['confidence'], ann['label']
        area = (bbox[2]-bbox[0])*(bbox[3]-bbox[1])
        new_conf = conf
        if area >= 1000:
            total_large += 1
            px1, py1 = max(0, int(bbox[0]/w_img*SIDE)), max(0, int(bbox[1]/h_img*SIDE))
            px2, py2 = min(SIDE-1, int(bbox[2]/w_img*SIDE))+1, min(SIDE-1, int(bbox[3]/h_img*SIDE))+1
            idxs = [py*SIDE+px for py in range(py1, py2) for px in range(px1, px2)]
            if idxs and min_dists[idxs].mean().item() < FP_THRESH:
                new_conf = round(conf * 0.7, 6)
                deboosted += 1
        new_anns.append({'label': label, 'bbox': bbox, 'confidence': new_conf})

    with open(os.path.join(OUT, jf.stem+'.json'), 'wb') as f:
        f.write(json.dumps({'image_id': data['image_id'], 'annotations': new_anns}, ensure_ascii=False, indent=2).encode('utf-8'))

pct_large = total_large*100//max(1,total)
pct_deboost_large = deboosted*100//max(1,total_large)
pct_deboost_all = deboosted*100//max(1,total)
print(f'Plan B: {len(json_files)} imgs, {total} boxes')
print(f'Large bboxes: {total_large}/{total} ({pct_large}%)')
print(f'FP deboosted: {deboosted}/{total_large} ({pct_deboost_large}% of large)')
print(f'FP deboosted: {deboosted}/{total} ({pct_deboost_all}% of all)')

folder = '少样本条件下电子产品外观缺陷检测_天毛战队_PlanB'
base = r'c:\Users\houjia\少样本检测'
for d in [f'{base}/{folder}', f'{base}/{folder}.zip']:
    if os.path.exists(d): (shutil.rmtree if os.path.isdir(d) else os.remove)(d)
os.makedirs(f'{base}/{folder}')
for f in os.listdir(OUT): shutil.copy2(os.path.join(OUT,f), f'{base}/{folder}/{f}')
with zipfile.ZipFile(f'{base}/{folder}.zip','w',zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(f'{base}/{folder}')): zf.write(f'{base}/{folder}/{f}', f'{folder}/{f}')
zip_path = os.path.join(base, folder + '.zip')
print(f'Package: {os.path.getsize(zip_path)/1024:.0f}KB')
