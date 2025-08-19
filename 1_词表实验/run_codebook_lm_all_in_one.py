#!/usr/bin/env python3
# run_codebook_lm_all_in_one.py
import os, sys, math, json, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm, trange
from PIL import Image

# ----------------------------
# Utils
# ----------------------------
def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def psnr_from_mse(m, max_val=1.0):
    if m <= 1e-12: return 99.0
    return 10.0 * math.log10((max_val**2)/m)

# ----------------------------
# Stage 1: Build sequences with spatial sort + token XY table
# ----------------------------
def load_count(json_path):
    with open(json_path,"r") as f: return len(json.load(f))

def build_sequences_pos(metadata_csv, labels_npy, centers_npy, K, out_npz, train_ratio=0.9, seed=42):
    meta = pd.read_csv(metadata_csv)
    if "abs_path" not in meta.columns: raise ValueError("metadata_csv needs 'abs_path'")
    paths = meta["abs_path"].tolist()

    labels = np.load(labels_npy).astype(np.int64)  # [N_all]
    centers = np.load(centers_npy).astype(np.float32)  # [K,D], D>=2
    if centers.shape[0] != K: raise ValueError(f"centers rows {centers.shape[0]} != K {K}")
    if centers.shape[1] < 2: raise ValueError("centers need at least 2 dims for (x,y)")

    lens = [load_count(p) for p in tqdm(paths, desc="count-json")]
    if sum(lens) != labels.shape[0]:
        raise ValueError(f"labels total {labels.shape[0]} != sum(json counts) {sum(lens)}")

    BOS, EOS, PAD = K, K+1, K+2
    vocab = K + 3

    seqs = []
    off = 0
    for n in tqdm(lens, desc="build-seqs"):
        if n == 0:
            seqs.append(np.array([BOS, EOS], np.int64)); continue
        s = labels[off:off+n]; off += n
        xy = centers[s, :2]                  # [n,2] (x,y) in original scale
        order = np.lexsort((xy[:,0], xy[:,1]))   # sort by y then x
        seq = np.concatenate([[BOS], s[order], [EOS]]).astype(np.int64)
        seqs.append(seq)

    # dataset split
    idx = np.arange(len(seqs))
    rng = np.random.default_rng(seed); rng.shuffle(idx)
    ntr = int(len(seqs) * train_ratio)
    tr_idx, va_idx = idx[:ntr], idx[ntr:]

    def pack(idxs):
        lengths = [len(seqs[i]) for i in idxs]
        starts = np.cumsum([0] + lengths[:-1]).astype(np.int64)
        flat = np.concatenate([seqs[i] for i in idxs]).astype(np.int64)
        return flat, starts, np.array(lengths, np.int64)

    tr_flat, tr_starts, tr_lens = pack(tr_idx)
    va_flat, va_starts, va_lens = pack(va_idx)

    # token XY table normalized to [0,1] for stability
    tok_xy = np.zeros((vocab, 2), dtype=np.float32)
    tok_xy[:K, :] = centers[:, :2]
    xmin, xmax = tok_xy[:K,0].min(), tok_xy[:K,0].max()
    ymin, ymax = tok_xy[:K,1].min(), tok_xy[:K,1].max()
    tok_xy[:K,0] = (tok_xy[:K,0] - xmin) / max(1e-6, (xmax - xmin))
    tok_xy[:K,1] = (tok_xy[:K,1] - ymin) / max(1e-6, (ymax - ymin))

    np.savez_compressed(out_npz,
        vocab=np.int64(vocab), K=np.int64(K),
        BOS=np.int64(BOS), EOS=np.int64(EOS), PAD=np.int64(PAD),
        train_flat=tr_flat, train_starts=tr_starts, train_lens=tr_lens,
        val_flat=va_flat,   val_starts=va_starts,   val_lens=va_lens,
        tok_xy=tok_xy.astype(np.float32)
    )
    print(f"[build] saved {out_npz} | vocab={vocab} | train={len(tr_lens)} | val={len(va_lens)}")

# ----------------------------
# Stage 2: Train LM with token+coord embeddings
# ----------------------------
class PackedSeqDataset(torch.utils.data.Dataset):
    def __init__(self, flat, starts, lens, max_len=None):
        self.flat, self.starts, self.lens = flat, starts, lens
        self.max_len = max_len
    def __len__(self): return len(self.lens)
    def __getitem__(self, i):
        s, L = self.starts[i], int(self.lens[i])
        x = self.flat[s:s+L]
        if self.max_len and L > self.max_len:
            x = x[:self.max_len]; L = len(x)
        return torch.tensor(x[:-1], dtype=torch.long), torch.tensor(x[1:], dtype=torch.long)

def collate(batch, pad_id):
    xs, ys = zip(*batch)
    L = max(x.size(0) for x in xs)
    X = torch.full((len(xs), L), pad_id, dtype=torch.long)
    Y = torch.full((len(xs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(xs), L), dtype=torch.bool)
    for i,(x,y) in enumerate(zip(xs,ys)):
        X[i,:x.size(0)] = x; Y[i,:y.size(0)] = y; attn[i,:x.size(0)] = True
    return X, Y, attn

class GPTPos(nn.Module):
    def __init__(self, vocab, d_model=512, n_layer=8, n_head=8, dropout=0.2, max_len=1024, tok_xy=None):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.xy_mlp = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.register_buffer("tok_xy", torch.tensor(tok_xy, dtype=torch.float32))  # [vocab,2] in [0,1]
        layer = nn.TransformerDecoderLayer(d_model, n_head, dim_feedforward=4*d_model,
                                           dropout=dropout, activation="gelu", batch_first=True)
        self.dec = nn.TransformerDecoder(layer, num_layers=n_layer)
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab, bias=False)
        self.max_len = max_len
    def forward(self, x, attn_mask):
        B,T = x.size(); dev = x.device
        pos = torch.arange(T, device=dev)
        h = self.tok(x) + self.xy_mlp(self.tok_xy[x].to(dev)) + self.pos(pos).unsqueeze(0)
        causal = torch.triu(torch.ones(T,T, device=dev, dtype=torch.bool), diagonal=1)
        h = self.dec(h, torch.zeros_like(h), tgt_mask=causal, tgt_key_padding_mask=~attn_mask)
        return self.out(self.ln(h))

def cosine_with_warmup(total_steps, warmup):
    def f(step):
        if step < warmup: return step / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * p))
    return f

def train_lm(tokens_npz, out_dir, batch_size=64, max_len=1024, epochs=30, lr=2e-4, wd=0.05,
             warmup_steps=1000, d_model=512, n_layer=8, n_head=8, dropout=0.2, device="cuda"):
    z = np.load(tokens_npz)
    vocab, PAD = int(z["vocab"]), int(z["PAD"])
    tok_xy = z["tok_xy"]  # [vocab,2]

    tr = PackedSeqDataset(z["train_flat"], z["train_starts"], z["train_lens"], max_len=max_len)
    va = PackedSeqDataset(z["val_flat"],   z["val_starts"],   z["val_lens"],   max_len=max_len)
    dl_tr = torch.utils.data.DataLoader(tr, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate(b, PAD))
    dl_va = torch.utils.data.DataLoader(va, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate(b, PAD))

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = GPTPos(vocab, d_model, n_layer, n_head, dropout, max_len, tok_xy).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    total_steps = epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=cosine_with_warmup(total_steps, warmup_steps))

    def eval_ppl():
        model.eval(); total_nll, total_tok = 0.0, 0
        with torch.no_grad():
            for X,Y,attn in dl_va:
                X,Y,attn = X.to(dev),Y.to(dev),attn.to(dev)
                logits = model(X, attn)
                loss = loss_fn(logits.view(-1, vocab), Y.view(-1))
                n = attn.sum().item()
                total_nll += loss.item() * n; total_tok += n
        return math.exp(total_nll / max(1,total_tok))

    os.makedirs(out_dir, exist_ok=True)
    best = 1e9
    for ep in range(1, epochs+1):
        model.train()
        pbar = tqdm(dl_tr, desc=f"Epoch {ep}")
        for X,Y,attn in pbar:
            X,Y,attn = X.to(dev),Y.to(dev),attn.to(dev)
            logits = model(X, attn)
            loss = loss_fn(logits.view(-1, vocab), Y.view(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")
        ppl = eval_ppl(); print(f"Epoch {ep} | val PPL={ppl:.2f}")
        if ppl < best:
            best = ppl
            torch.save({"model": model.state_dict(),
                        "cfg": {"d_model": d_model, "n_layer": n_layer, "n_head": n_head,
                                "dropout": dropout, "max_len": max_len},
                        "vocab": vocab, "tok_xy": tok_xy},
                       os.path.join(out_dir, "best.pt"))

# ----------------------------
# Stage 3: Sampling to token seq -> decode to params
# ----------------------------
@torch.no_grad()
def sample_next(logits, topk, temperature):
    logits = logits / max(temperature, 1e-6)
    if topk > 0:
        v, ix = torch.topk(logits, topk)
        probs = torch.zeros_like(logits).scatter_(0, ix, torch.softmax(v, dim=0))
    else:
        probs = torch.softmax(logits, dim=0)
    return torch.multinomial(probs, 1).item()

def sample_and_decode(tokens_npz, lm_ckpt, centers_npy, out_dir, num_samples=16, temperature=0.9, topk=50, device="cuda"):
    z = np.load(tokens_npz)
    vocab, BOS, EOS, PAD = int(z["vocab"]), int(z["BOS"]), int(z["EOS"]), int(z["PAD"])
    tok_xy = z["tok_xy"]

    ck = torch.load(lm_ckpt, map_location="cpu",weights_only=False)
    cfg = ck["cfg"]
    model = GPTPos(vocab, cfg["d_model"], cfg["n_layer"], cfg["n_head"], cfg["dropout"], cfg["max_len"], tok_xy)
    model.load_state_dict(ck["model"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()

    centers = np.load(centers_npy).astype(np.float32)  # [K,D] original scale
    K, D = centers.shape

    os.makedirs(out_dir, exist_ok=True)
    for s in trange(num_samples, desc="sampling"):
        seq = [BOS]
        while len(seq) < cfg["max_len"]:
            x = torch.tensor(seq, dtype=torch.long, device=dev).unsqueeze(0)
            attn = torch.ones_like(x, dtype=torch.bool)
            logits = model(x, attn)[0, -1]  # [vocab]
            tid = sample_next(logits, topk=topk, temperature=temperature)
            seq.append(tid)
            if tid == EOS: break
        toks = [t for t in seq[1:] if t < K]
        params = centers[toks] if toks else np.zeros((0, D), np.float32)
        np.save(os.path.join(out_dir, f"sample_{s:04d}.npy"), params)
    print(f"[sample] saved {num_samples} sequences to {out_dir}")

# ----------------------------
# Stage 4: Standalone Gaussian renderer -> PNG
# ----------------------------
def render_gaussians_px(gaussians, H, W, alpha_val=0.5, threshold=0.0039, device="cpu"):
    """
    gaussians: [N,9] = [mu_x,mu_y,sx,sy,sinθ,cosθ,r,g,b] in pixel scale, colors in [0,1]
    return: [3,H,W] float 0..1
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    G = torch.tensor(gaussians, dtype=torch.float32, device=dev)
    if G.numel() == 0:
        return torch.zeros(3, H, W, device=dev)

    cx, cy, sx, sy, s_th, c_th, r, g, b = [G[:, i] for i in range(9)]
    theta = torch.atan2(s_th, c_th)

    xs = torch.linspace(0, W - 1, W, device=dev)
    ys = torch.linspace(0, H - 1, H, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    canvas = torch.zeros(3, H, W, device=dev)
    for i in range(G.size(0)):
        cos_t, sin_t = torch.cos(theta[i]), torch.sin(theta[i])
        X = gx - cx[i]; Y = gy - cy[i]
        Xr =  cos_t * X + sin_t * Y
        Yr = -sin_t * X + cos_t * Y
        sx_i = torch.clamp(sx[i], min=1e-6); sy_i = torch.clamp(sy[i], min=1e-6)
        gauss = torch.exp(-0.5 * ((Xr / sx_i) ** 2 + (Yr / sy_i) ** 2))
        mask = gauss > threshold
        if not mask.any(): continue
        a = torch.clamp(alpha_val * gauss, 0.0, 1.0)
        col = torch.stack([r[i], g[i], b[i]])[:, None, None]
        a_m = a[mask]
        for c in range(3):
            old = canvas[c][mask]
            canvas[c][mask] = old * (1.0 - a_m) + col[c] * a_m
    return canvas.clamp(0.0, 1.0)

def render_dir(npy_dir, out_dir, image_size=64, alpha_val=0.5, threshold=0.0039, device="cpu", pattern="sample_*.npy"):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(Path(npy_dir).glob(pattern))
    for f in files:
        arr = np.load(f)
        if arr.ndim != 2 or arr.shape[1] not in (8,9):
            print(f"[render] skip {f.name} shape={arr.shape}"); continue
        if arr.shape[1] == 8:
            # 如果缺少 b 通道，补 0
            arr = np.concatenate([arr, np.zeros((arr.shape[0],1), np.float32)], axis=1)
        img = render_gaussians_px(arr, image_size, image_size, alpha_val, threshold, device).cpu()
        img_np = (img.permute(1,2,0).numpy() * 255).astype(np.uint8)
        Image.fromarray(img_np).save(os.path.join(out_dir, f.stem + ".png"))
    print(f"[render] saved {len(files)} pngs to {out_dir}")

# ----------------------------
# Orchestrator
# ----------------------------
def main():
    ap = argparse.ArgumentParser("Codebook LM all-in-one")
    # data
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--labels_npy",   required=True)  # k{K}_labels.npy
    ap.add_argument("--centers_npy",  required=True)  # k{K}_centers.npy (ORIGINAL scale)
    ap.add_argument("--K", type=int,  required=True)

    # dirs
    ap.add_argument("--work_dir", default="./work_k512")

    # build
    ap.add_argument("--train_ratio", type=float, default=0.9)

    # train
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head",  type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")

    # sample
    ap.add_argument("--num_samples", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--topk", type=int, default=50)

    # render
    ap.add_argument("--image_size", type=int, default=64)
    ap.add_argument("--alpha_val", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.0039)

    # control
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_build", action="store_true")
    ap.add_argument("--run_train", action="store_true")
    ap.add_argument("--run_sample", action="store_true")
    ap.add_argument("--run_render", action="store_true")
    ap.add_argument("--run_all", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)

    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    tokens_npz = str(work / "tokens_pos.npz")
    lm_dir     = str(work / "lm")
    samples_dir= str(work / "samples")
    png_dir    = str(work / "png")

    if args.run_all or args.run_build:
        build_sequences_pos(args.metadata_csv, args.labels_npy, args.centers_npy, args.K,
                            tokens_npz, train_ratio=args.train_ratio, seed=args.seed)

    if args.run_all or args.run_train:
        train_lm(tokens_npz, lm_dir, batch_size=args.batch_size, max_len=args.max_len,
                 epochs=args.epochs, lr=args.lr, wd=args.wd, warmup_steps=args.warmup_steps,
                 d_model=args.d_model, n_layer=args.n_layer, n_head=args.n_head,
                 dropout=args.dropout, device=args.device)

    if args.run_all or args.run_sample:
        lm_ckpt = str(Path(lm_dir) / "best.pt")
        sample_and_decode(tokens_npz, lm_ckpt, args.centers_npy, samples_dir,
                          num_samples=args.num_samples, temperature=args.temperature,
                          topk=args.topk, device=args.device)

    if args.run_all or args.run_render:
        render_dir(samples_dir, png_dir, image_size=args.image_size,
                   alpha_val=args.alpha_val, threshold=args.threshold, device=args.device)

if __name__ == "__main__":
    main()