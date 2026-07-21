"""
Standalone CIF memory bank builder for competition data.
Bypasses complex import chain, uses only core hypergraph logic.
"""
import os, sys, torch, numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import timm
from sklearn.cluster import KMeans
import torch.nn.functional as F

# ========== ViT Extractor (minimal, no 3D deps) ==========
class ViTExtractor(torch.nn.Module):
    def __init__(self, ckpt='checkpoints/dino_vitbase8_pretrain.pth'):
        super().__init__()
        self.backbone = timm.create_model('vit_base_patch8_224_dino',
                                          pretrained=False, checkpoint_path=ckpt)
        self.backbone.blocks = torch.nn.Sequential(*self.backbone.blocks[:12])
    def forward(self, x):
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x)
        x = self.backbone.blocks(x)
        x = self.backbone.norm(x)
        return x[:, 1:].permute(0, 2, 1)

# ========== Hypergraph Construction (from models/hypergraph.py) ==========
def construct_hypergraph(features, mask, num_clusters, threshold=0.85, eps=1e-12, adj=None):
    bs, dim, num_patches = features.shape
    device = features.device
    if adj is None:
        hypergraph_adj = torch.zeros((bs, num_patches, num_clusters), device=device)
        mask_flat = mask.reshape(features.shape[0], -1)
        for b in range(bs):
            feat = features[b].T
            valid_mask = mask_flat[b].bool()
            valid_feat = feat[valid_mask]
            valid_feat_cpu = valid_feat.cpu().detach().numpy()
            kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init='auto')
            kmeans.fit(valid_feat_cpu)
            centroids = torch.tensor(kmeans.cluster_centers_, device=device, dtype=torch.float32)
            nf = F.normalize(feat, p=2, dim=1)
            nc = F.normalize(centroids, p=2, dim=1)
            cosine_sim = torch.mm(nf, nc.T)
            mn, mx = cosine_sim.min(dim=1, keepdim=True).values, cosine_sim.max(dim=1, keepdim=True).values
            denom = (mx - mn); denom[denom == 0] = 1e-8
            cs = (cosine_sim - mn) / denom
            hypergraph_adj[b] = (cs >= threshold).float()
            hypergraph_adj[b, ~valid_mask, :] = 0
    else:
        hypergraph_adj = adj
    D_HE = torch.diag_embed(1.0 / torch.clamp(hypergraph_adj.sum(dim=1), min=eps))
    D_HV = torch.diag_embed(1.0 / torch.sqrt(torch.clamp(hypergraph_adj.sum(dim=2), min=eps)))
    X_E = D_HE @ hypergraph_adj.transpose(1, 2) @ D_HV @ features.transpose(1, 2)
    return hypergraph_adj, X_E

# ========== Memory Bank (simplified, no anomalib) ==========
class SimpleMemoryBank:
    def __init__(self, dim, num_clusters):
        self.dim = dim; self.num_clusters = num_clusters
        self.node_bank = []; self.edge_bank = None

    def update(self, node_feat, edge_feat, adj):
        node_feat = node_feat.T
        valid = (adj.max(dim=1).values > 0)
        node_feat, adj = node_feat[valid], adj[valid]
        if self.edge_bank is None:
            cids = torch.argmax(adj, dim=1).unsqueeze(1).float()
            self.node_bank.append(torch.cat([node_feat, cids], dim=1))
            self.edge_bank = edge_feat.clone()
        else:
            sim = F.cosine_similarity(edge_feat.unsqueeze(1), self.edge_bank.unsqueeze(0), dim=2)
            matched = torch.argmax(sim, dim=1)
            old_cids = torch.argmax(adj, dim=1)
            mapped = matched[old_cids]
            self.node_bank.append(torch.cat([node_feat, mapped.unsqueeze(1).float()], dim=1))
            self._recompute_edges()

    def _recompute_edges(self, eps=1e-6):
        nb = torch.cat(self.node_bank, dim=0)
        nf, cids = nb[:, :-1], nb[:, -1].long()
        H = torch.zeros(nf.size(0), self.num_clusters)
        H[torch.arange(nf.size(0)), cids] = 1.0
        D_HE = torch.diag(1.0 / torch.clamp(H.sum(dim=0), min=eps))
        D_HV = torch.diag(1.0 / torch.sqrt(torch.clamp(H.sum(dim=1), min=eps)))
        self.edge_bank = D_HE @ H.T @ D_HV @ nf

    def sample(self, ratio):
        nb = torch.cat(self.node_bank, dim=0)
        n_total = nb.size(0)
        target = max(1, int(n_total * ratio))
        # Simple random sampling per cluster (no anomalib dep)
        ids = nb[:, -1].long()
        kept = []
        for c in range(self.num_clusters):
            c_nodes = torch.where(ids == c)[0]
            if len(c_nodes) == 0: continue
            n_sample = max(1, int(len(c_nodes) * ratio))
            # K-Center greedy approximation: random + farthest
            if n_sample >= len(c_nodes):
                kept.append(c_nodes)
            else:
                idxs = [c_nodes[torch.randint(0, len(c_nodes), (1,)).item()].item()]
                for _ in range(n_sample - 1):
                    dists = torch.cdist(nb[c_nodes, :-1], nb[torch.tensor(idxs), :-1]).min(dim=1).values
                    idxs.append(c_nodes[torch.argmax(dists)].item())
                kept.append(torch.tensor(idxs))
        all_kept = torch.cat(kept)
        self.node_bank = [nb[all_kept]]

    def get_len(self): return sum(n.size(0) for n in self.node_bank)

    def save(self, path, fname='rgb_total_feats.pth'):
        torch.save(torch.cat(self.node_bank, dim=0), os.path.join(path, fname))

# ========== MAIN ==========
if __name__ == '__main__':
    device = 'cuda'
    print('Loading DINO ViT-B/8...')
    extractor = ViTExtractor().cuda().eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # ---- S1: Memory Bank from 104 normal images ----
    print('Building CIF memory bank from normal images...')
    normal_dir = Path(r'c:\Users\houjia\少样本检测\dataset\train\正样本')
    normal_imgs = sorted(list(normal_dir.glob('*.jpg')) + list(normal_dir.glob('*.JPG')))

    bank = SimpleMemoryBank(dim=768, num_clusters=6)
    errs = 0
    for start in tqdm(range(0, len(normal_imgs), 4), desc='Memory'):
        batch_paths = normal_imgs[start:start+4]
        tensors = []
        for p in batch_paths:
            try:
                tensors.append(transform(Image.open(p).convert('RGB')))
            except:
                errs += 1; continue
        if not tensors: continue
        rgb = torch.stack(tensors).cuda()
        with torch.no_grad(): feats = extractor(rgb)
        mask = torch.ones(len(tensors), 1, 28, 28).cuda()
        adj, he = construct_hypergraph(feats, mask, 6, threshold=0.85)
        for b in range(len(tensors)):
            bank.update(feats[b].cpu(), he[b].cpu(), adj[b].cpu())

        # Periodic sampling to prevent O(N²) slowdown
        if (start // 4) % 10 == 9:
            bank.sample(0.3)
            torch.cuda.empty_cache()

    bank.sample(0.15)
    out_dir = 'checkpoints/cif_memory'
    os.makedirs(out_dir, exist_ok=True)
    bank.save(out_dir)
    print(f'Memory saved: {bank.get_len()} nodes (errors: {errs})')

    # ---- S2: Prototypes from 60 defect images (1 feature per bbox) ----
    print('Computing 4-class prototypes (1 feature per bbox)...')
    MERGE = {0:0, 1:1, 2:2, 3:2, 4:3, 5:3}
    NAMES = ['collision', 'dirt', 'plain particle', 'scratch']
    lbl_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\labels\train')
    img_dir = Path(r'c:\Users\houjia\少样本检测\FewShotDefectDetection-main\data\processed_realonly\images\train')
    class_feats = {0: [], 1: [], 2: [], 3: []}

    lbl_files = list(lbl_dir.glob('*.txt'))
    for lbl_path in tqdm(lbl_files, desc='Proto'):
        img_path = img_dir / (lbl_path.stem + '.jpg')
        if not img_path.exists(): continue
        with open(lbl_path) as f: lines = f.readlines()
        if not lines: continue
        try:
            t = transform(Image.open(img_path).convert('RGB')).unsqueeze(0).cuda()
            with torch.no_grad(): feats = extractor(t)  # [1, 768, 784]
        except: continue
        for line in lines:
            p = line.strip().split()
            if len(p) < 5: continue
            c4 = MERGE.get(int(p[0]), 0)
            cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            py1, py2 = max(0, int((cy-h/2)*28)), min(27, int((cy+h/2)*28)) + 1
            px1, px2 = max(0, int((cx-w/2)*28)), min(27, int((cx+w/2)*28)) + 1
            if py2 > py1 and px2 > px1:
                # Mean pool over bbox region patches
                region = feats[0, :, py1*28+px1:py2*28+px2].reshape(768, -1)
                if region.shape[1] > 0:
                    class_feats[c4].append(region.mean(dim=1).cpu().numpy())

    protos = {}
    for c in range(4):
        protos[NAMES[c]] = np.mean(class_feats[c], axis=0) if class_feats[c] else np.zeros(768)
        print(f'  {NAMES[c]}: {len(class_feats[c])} bboxes')

    np.savez(os.path.join(out_dir, 'prototypes.npz'), **protos)
    print(f'Memory + Prototypes saved to {out_dir}/')
