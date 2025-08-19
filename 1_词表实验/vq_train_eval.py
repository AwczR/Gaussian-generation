#!/usr/bin/env python3
import os, math, json, argparse, time, pathlib, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

# ----------------------------
# Data loading
# ----------------------------
def load_vectors_from_json(json_path, expect_dim):
    with open(json_path, "r") as f:
        data = json.load(f)
    vecs = []
    for g in data:
        theta = g["theta"]
        vecs.append([
            g["mu_x"], g["mu_y"],
            g["sigma_x"], g["sigma_y"],
            math.sin(theta), math.cos(theta),
            g["amp"][0], g["amp"][1], g["amp"][2] if "amp" in g and len(g["amp"])>=3 else 0.0
        ])
    v = np.array(vecs, dtype=np.float32)
    if v.shape[1] > expect_dim:
        v = v[:, :expect_dim]
    elif v.shape[1] < expect_dim:
        pad = np.zeros((v.shape[0], expect_dim - v.shape[1]), dtype=np.float32)
        v = np.concatenate([v, pad], axis=1)
    return v

def load_all_vectors(meta_csv, stats_path, max_files=0):
    meta = pd.read_csv(meta_csv)
    if "abs_path" not in meta.columns:
        raise ValueError("metadata_csv must contain 'abs_path' column.")
    paths = meta["abs_path"].tolist()
    if max_files > 0:
        paths = paths[:max_files]

    stats = torch.load(stats_path, map_location="cpu")
    mins = stats["mins"].float().numpy()
    maxs = stats["maxs"].float().numpy()
    D = mins.shape[0]

    all_vecs = []
    file_offsets = [0]
    for p in tqdm(paths, desc="Loading JSON"):
        v = load_vectors_from_json(p, D)
        if v.size == 0:
            file_offsets.append(file_offsets[-1]); continue
        all_vecs.append(v)
        file_offsets.append(file_offsets[-1] + v.shape[0])
    if len(all_vecs) == 0:
        raise RuntimeError("No gaussian vectors found.")
    X = np.concatenate(all_vecs, axis=0)  # [N,D]
    return X, mins, maxs, file_offsets, paths

def normalize(X, mins, maxs):
    rng = maxs - mins
    rng[rng == 0] = 1.0
    return (X - mins) / rng * 2.0 - 1.0

def denormalize(Xn, mins, maxs):
    rng = maxs - mins
    rng[rng == 0] = 1.0
    return (Xn + 1.0) / 2.0 * rng + mins

# ----------------------------
# Model: VQ-EMA (single codebook)
# ----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hid, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, out_dim)
        )
    def forward(self, x): return self.net(x)

class VectorQuantEMA(nn.Module):
    """
    VQ-VAE (EMA) codebook.
    - embedding: [K, d]
    - EMA updates for codebook vectors and cluster sizes (no codebook gradients).
    """
    def __init__(self, K, d, decay=0.99, eps=1e-5):
        super().__init__()
        embed = torch.randn(K, d)
        embed = nn.functional.normalize(embed, dim=1)
        self.register_buffer("embed", embed)                 # [K,d]
        self.register_buffer("cluster_size", torch.zeros(K)) # [K]
        self.register_buffer("embed_avg", self.embed.clone())
        self.decay = decay
        self.eps = eps
        self.K = K
        self.d = d

    @torch.no_grad()
    def _ema_update(self, z_e, codes):
        # z_e: [B,d], codes: [B]
        onehot = torch.zeros(self.K, device=z_e.device)
        onehot = onehot.index_add(0, codes, torch.ones_like(codes, dtype=onehot.dtype))
        self.cluster_size.mul_(self.decay).add_(onehot, alpha=1 - self.decay)

        embed_sum = torch.zeros_like(self.embed)            # [K,d]
        embed_sum.index_add_(0, codes, z_e)
        self.embed_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

        n = self.cluster_size.sum()
        cluster_size = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n

        embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)
        self.embed.copy_(embed_normalized)

    def forward(self, z_e):
        # z_e: [B,d]
        # nearest neighbor lookup
        # distances = |z|^2 + |e|^2 - 2 z e^T
        z2 = (z_e ** 2).sum(dim=1, keepdim=True)           # [B,1]
        e2 = (self.embed ** 2).sum(dim=1)                  # [K]
        dist = z2 + e2.unsqueeze(0) - 2 * z_e @ self.embed.t()  # [B,K]
        codes = torch.argmin(dist, dim=1)                  # [B]
        z_q = self.embed[codes]                            # [B,d]
        return z_q, codes

# ----------------------------
# Train / Eval
# ----------------------------
def psnr_from_mse(m):
    if m <= 1e-12: return 99.0
    return 10.0 * math.log10(1.0 / m)

def train_vq(args):
    # seed
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device=="cuda" else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # data
    X, mins, maxs, file_offsets, paths = load_all_vectors(args.metadata_csv, args.stats_path, args.max_files)
    Xn = normalize(X, mins, maxs).astype(np.float32)
    N, D = Xn.shape

    # split
    idx = np.arange(N); np.random.shuffle(idx)
    n_val = int(N * 0.1)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    Xtr = torch.from_numpy(Xn[train_idx]).to(device)
    Xva = torch.from_numpy(Xn[val_idx]).to(device)

    # model
    enc = MLP(D, args.hid, args.d).to(device)
    dec = MLP(args.d, args.hid, D).to(device)
    codebook = VectorQuantEMA(args.K, args.d, decay=args.decay).to(device)

    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=args.lr, weight_decay=args.wd)
    beta_commit = args.beta

    # train
    def run_epoch(split):
        is_train = split == "train"
        enc.train(is_train); dec.train(is_train)
        B = args.batch_size
        Xs = Xtr if is_train else Xva
        n = Xs.size(0)
        order = torch.randperm(n, device=device) if is_train else torch.arange(n, device=device)
        total_l1, total_mse, steps = 0.0, 0.0, 0
        for i in range(0, n, B):
            mb = Xs[order[i:i+B]]  # [b,D]
            if mb.numel() == 0: continue
            with torch.set_grad_enabled(is_train):
                z_e = enc(mb)                  # [b,d]
                with torch.no_grad():
                    z_q, codes = codebook(z_e) # [b,d]
                # straight-through
                z_q_st = z_e + (z_q - z_e).detach()
                x_hat = dec(z_q_st)            # [b,D]

                l1 = torch.abs(x_hat - mb).mean()
                mse = torch.mean((x_hat - mb) ** 2)
                commit = torch.mean((z_e.detach() - z_q) ** 2)
                loss = l1 + args.l_render * 0.0 + beta_commit * commit  # 渲染项此脚本先为0

            if is_train:
                opt.zero_grad()
                loss.backward()
                opt.step()
                # EMA update codebook
                with torch.no_grad():
                    codebook._ema_update(z_e.detach(), codes)

            total_l1 += float(l1.detach()) * mb.size(0)
            total_mse += float(mse.detach()) * mb.size(0)
            steps += mb.size(0)

        return total_l1 / steps, total_mse / steps

    best_val = 1e9
    history = []
    for ep in range(1, args.epochs + 1):
        tr_l1, tr_mse = run_epoch("train")
        va_l1, va_mse = run_epoch("val")
        va_psnr = psnr_from_mse(va_mse)
        history.append((ep, tr_l1, tr_mse, va_l1, va_mse, va_psnr))
        print(f"Epoch {ep:03d} | train L1 {tr_l1:.4f} MSE {tr_mse:.4f} | val L1 {va_l1:.4f} MSE {va_mse:.4f} PSNR {va_psnr:.2f}")
        # save best
        if va_mse < best_val:
            best_val = va_mse
            torch.save({
                "enc": enc.state_dict(),
                "dec": dec.state_dict(),
                "embed": codebook.embed.detach().cpu(),
                "mins": torch.tensor(mins),
                "maxs": torch.tensor(maxs),
                "cfg": vars(args)
            }, os.path.join(args.out_dir, "vq_best.pt"))

    # finalize: dump code usage and centers
    # use full data to encode
    enc.eval(); dec.eval()
    with torch.no_grad():
        Xe = torch.from_numpy(Xn).to(device)
        z_e = enc(Xe)
        z_q, codes = codebook(z_e)
    codes_np = codes.cpu().numpy()
    centers = codebook.embed.detach().cpu().numpy()  # [K,d]

    # 保存码本中心(嵌入)、编码结果、以及重建指标历史
    np.save(os.path.join(args.out_dir, "codes.npy"), codes_np)
    np.save(os.path.join(args.out_dir, "centers_embed.npy"), centers)
    pd.DataFrame(history, columns=["epoch","train_L1","train_MSE","val_L1","val_MSE","val_PSNR"]).to_csv(
        os.path.join(args.out_dir, "history.csv"), index=False
    )

    # 使用率统计
    K = args.K
    cnt = np.bincount(codes_np, minlength=K)
    used = (cnt > 0).sum()
    dead = int(K - used)
    p = cnt / max(1, cnt.sum())
    entropy = float(-(p[p>0] * np.log2(p[p>0])).sum())
    with open(os.path.join(args.out_dir, "usage.txt"), "w") as f:
        f.write(f"K={K}\nused={used}\ndead={dead}\nentropy_bits={entropy:.4f}\n")

    # 可选画图（英文标签）
    try:
        import matplotlib.pyplot as plt
        hist = pd.read_csv(os.path.join(args.out_dir, "history.csv"))
        plt.figure()
        plt.plot(hist["epoch"], hist["val_PSNR"], marker="o")
        plt.xlabel("epoch"); plt.ylabel("PSNR")
        plt.title("VQ-EMA Validation PSNR")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "val_psnr.png"), dpi=140)
        plt.close()

        plt.figure()
        plt.plot(hist["epoch"], hist["val_L1"], marker="s")
        plt.xlabel("epoch"); plt.ylabel("L1")
        plt.title("VQ-EMA Validation L1")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "val_l1.png"), dpi=140)
        plt.close()
    except Exception:
        pass

def add_args(ap):
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--stats_path", required=True)
    ap.add_argument("--out_dir", default="./vq_runs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_files", type=int, default=0)

    # VQ-EMA config
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--decay", type=float, default=0.99)
    ap.add_argument("--beta", type=float, default=0.25)

    # Train
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--l_render", type=float, default=0.0)  # 先置0，后续可接renderer

    # Misc
    ap.add_argument("--seed", type=int, default=42)
    return ap

if __name__ == "__main__":
    ap = argparse.ArgumentParser("VQ-EMA single-token baseline")
    ap = add_args(ap)
    args = ap.parse_args()
    train_vq(args)