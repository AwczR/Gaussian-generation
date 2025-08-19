#!/usr/bin/env python3
# vq_post_eval.py
# Evaluate VQ single-token reconstruction on ORIGINAL SCALE (comparable to KMeans summary.csv)

import argparse
import json
import os
import math
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# ----------------------------
# Helpers
# ----------------------------
def load_vectors(json_path, expect_dim):
    with open(json_path, "r") as f:
        data = json.load(f)
    vecs = []
    for g in data:
        theta = g["theta"]
        # [mu_x, mu_y, sigma_x, sigma_y, sin(theta), cos(theta), amp[0], amp[1], amp[2]]
        amps = g.get("amp", [0.0, 0.0, 0.0])
        amp0 = amps[0] if len(amps) > 0 else 0.0
        amp1 = amps[1] if len(amps) > 1 else 0.0
        amp2 = amps[2] if len(amps) > 2 else 0.0
        vecs.append([
            g["mu_x"], g["mu_y"],
            g["sigma_x"], g["sigma_y"],
            math.sin(theta), math.cos(theta),
            float(amp0), float(amp1), float(amp2)
        ])
    v = np.asarray(vecs, dtype=np.float32)
    # match expected dimension (8 or 9)
    if v.shape[1] > expect_dim:
        v = v[:, :expect_dim]
    elif v.shape[1] < expect_dim:
        pad = np.zeros((v.shape[0], expect_dim - v.shape[1]), dtype=np.float32)
        v = np.concatenate([v, pad], axis=1)
    return v  # [Ni, D]

def normalize(X, mins, maxs):
    rng = maxs - mins
    rng[rng == 0] = 1.0
    return (X - mins) / rng * 2.0 - 1.0

def denormalize(Xn, mins, maxs):
    rng = maxs - mins
    rng[rng == 0] = 1.0
    return (Xn + 1.0) / 2.0 * rng + mins

def psnr_from_mse(mse_scalar, max_val):
    if mse_scalar <= 1e-12:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse_scalar)

# ----------------------------
# Tiny MLP (must match training)
# ----------------------------
import torch.nn as nn
class MLP(nn.Module):
    def __init__(self, in_dim, hid, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, out_dim)
        )
    def forward(self, x):
        return self.net(x)

# ----------------------------
# Main
# ----------------------------
@torch.no_grad()
def main(args):
    # Load checkpoint
    ckpt_path = os.path.join(args.out_dir, "vq_best.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Cannot find checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    mins = ckpt["mins"].float().numpy()
    maxs = ckpt["maxs"].float().numpy()
    D = int(mins.shape[0])

    # Infer hid/d from ckpt cfg if not provided
    cfg = ckpt.get("cfg", {})
    hid = args.hid if args.hid is not None else int(cfg.get("hid", 64))
    d   = args.d   if args.d   is not None else int(cfg.get("d",   64))

    # Rebuild encoder/decoder and load weights
    enc = MLP(D, hid, d)
    dec = MLP(d, hid, D)
    enc.load_state_dict(ckpt["enc"])
    dec.load_state_dict(ckpt["dec"])
    embed = torch.as_tensor(ckpt["embed"], dtype=torch.float32).detach().clone()  # [K, d]

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    enc.to(device).eval()
    dec.to(device).eval()
    embed = embed.to(device)

    # Load all JSON vectors on ORIGINAL SCALE
    meta = pd.read_csv(args.metadata_csv)
    if "abs_path" not in meta.columns:
        raise ValueError("metadata_csv must contain column 'abs_path' with JSON paths.")
    paths = meta["abs_path"].tolist()
    if args.max_files > 0:
        paths = paths[:args.max_files]

    X_list = []
    for p in tqdm(paths, desc="load"):
        v = load_vectors(p, D)
        if v.size:
            X_list.append(v)
    if len(X_list) == 0:
        raise RuntimeError("No gaussian vectors found.")
    X = np.concatenate(X_list, axis=0).astype(np.float32)  # ORIGINAL SCALE [N, D]
    N = X.shape[0]

    # Normalize, encode->nearest code->decode
    Xn = normalize(X, mins, maxs)
    Xn_t = torch.from_numpy(Xn).to(device)

    def encode_decode(x_norm, batch=8192):
        outs = []
        K = embed.size(0)
        e2 = (embed ** 2).sum(dim=1)  # [K]
        for i in range(0, x_norm.size(0), batch):
            mb = x_norm[i:i+batch]
            z_e = enc(mb)                              # [b, d]
            z2 = (z_e ** 2).sum(dim=1, keepdim=True)   # [b, 1]
            # dist = ||z||^2 + ||e||^2 - 2 z e^T
            dist = z2 + e2.unsqueeze(0) - 2.0 * (z_e @ embed.t())  # [b, K]
            codes = torch.argmin(dist, dim=1)
            z_q = embed.index_select(0, codes)         # [b, d]
            x_hat_norm = dec(z_q)                      # [b, D] normalized
            outs.append(x_hat_norm)
        return torch.cat(outs, dim=0)

    Xn_rec_t = encode_decode(Xn_t, batch=args.batch_size_eval)
    X_rec = denormalize(Xn_rec_t.cpu().numpy(), mins, maxs)  # ORIGINAL SCALE

    # Metrics on ORIGINAL SCALE
    diff = X_rec - X
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    max_val = float((maxs - mins).max()) if D > 0 else 1.0
    psnr = psnr_from_mse(mse, max_val)
    mae_dim = np.mean(np.abs(diff), axis=0).tolist()

    print(f"Param-scale  MAE={mae:.6f}  MSE={mse:.6f}  PSNR={psnr:.2f} dB")
    print(f"Per-dim MAE: {mae_dim}")

    # Save metrics
    out_json = {
        "N": int(N), "D": int(D),
        "param_mae": mae, "param_mse": mse, "param_psnr": psnr,
        "per_dim_mae": mae_dim,
        "hid": hid, "d": d, "device": str(device)
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "eval_param_metrics.json"), "w") as f:
        json.dump(out_json, f, indent=2)

    # Optional: render-space sampled PSNR
    if args.render_eval:
        try:
            from renderer import render_gaussians

            def to_renderable(seq_nd):  # seq_nd: [Ni, D]
                # If D==8, duplicate last channel as opacity.
                if seq_nd.shape[1] == 8:
                    seq_nd = np.concatenate([seq_nd, seq_nd[:, 7:8]], axis=1)
                return torch.tensor(seq_nd, dtype=torch.float32)

            H = W = args.image_size
            total = len(paths)
            S = min(args.sample_files, total)
            rng = np.random.default_rng(seed=args.seed)
            sel_idx = rng.choice(total, size=S, replace=False)
            mse_list = []

            # Encode-decode per file to avoid large memory usage
            for si in tqdm(sel_idx, desc="render"):
                v = load_vectors(paths[si], D)               # ORIGINAL scale [Ni, D]
                if v.size == 0:
                    continue
                vn = normalize(v, mins, maxs)                # [-1,1]
                vn_t = torch.tensor(vn, dtype=torch.float32, device=device)
                xr_n_t = encode_decode(vn_t, batch=args.batch_size_eval)  # normalized
                xr = denormalize(xr_n_t.cpu().numpy(), mins, maxs)        # ORIGINAL scale

                img_gt = render_gaussians(to_renderable(v), H, W, args.alpha_val, args.threshold).clamp(0, 1).cpu().numpy()
                img_rc = render_gaussians(to_renderable(xr), H, W, args.alpha_val, args.threshold).clamp(0, 1).cpu().numpy()
                mse_img = float(np.mean((img_gt - img_rc) ** 2))
                mse_list.append(mse_img)

            if len(mse_list) > 0:
                mse_r = float(np.mean(mse_list))
                psnr_r = psnr_from_mse(mse_r, max_val=1.0)
                print(f"Render-scale MSE={mse_r:.6f}  PSNR={psnr_r:.2f} dB  (sampled {len(mse_list)}/{S})")
                with open(os.path.join(args.out_dir, "eval_render_metrics.json"), "w") as f:
                    json.dump({"render_mse": mse_r, "render_psnr": psnr_r, "samples": int(len(mse_list))}, f, indent=2)
            else:
                print("Render-scale: no valid samples.")
        except Exception as e:
            print("Render eval skipped:", repr(e))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--stats_path", required=True)
    # Optional override; if None, will read from ckpt["cfg"]
    ap.add_argument("--hid", type=int, default=None)
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max_files", type=int, default=0)

    # Render evaluation options
    ap.add_argument("--render_eval", action="store_true")
    ap.add_argument("--alpha_val", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.0039)
    ap.add_argument("--image_size", type=int, default=64)
    ap.add_argument("--sample_files", type=int, default=64)

    # Batch size for encode-decode
    ap.add_argument("--batch_size_eval", type=int, default=8192)

    # Repro for render sampling
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    main(args)