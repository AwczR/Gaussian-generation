#!/usr/bin/env python3
# test_codebook_reconstruction.py
import argparse, json, os, math, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image

# ---------- IO ----------
def load_vectors(json_path):
    with open(json_path, "r") as f: data = json.load(f)
    vecs = []
    for g in data:
        th = float(g["theta"])
        amp = g.get("amp", [0.0, 0.0, 0.0])
        r = float(amp[0] if len(amp)>0 else 0.0)
        gch = float(amp[1] if len(amp)>1 else 0.0)
        b = float(amp[2] if len(amp)>2 else 0.0)
        vecs.append([float(g["mu_x"]), float(g["mu_y"]),
                     float(g["sigma_x"]), float(g["sigma_y"]),
                     math.sin(th), math.cos(th), r, gch, b])
    return np.asarray(vecs, dtype=np.float32)  # [N,9]

def count_len(json_path):
    with open(json_path, "r") as f: return len(json.load(f))

# ---------- Render ----------
def render_gaussians_px(gaussians, H, W, alpha_val=0.5, threshold=0.0039, device="cpu"):
    # gaussians: [N,9] = [mu_x,mu_y,sx,sy,sinθ,cosθ,r,g,b] (像素坐标/尺度, 颜色0..1)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    G = torch.tensor(gaussians, dtype=torch.float32, device=dev)
    if G.numel()==0: return torch.zeros(3,H,W,device=dev)

    cx, cy, sx, sy, s_th, c_th, r, g, b = [G[:,i] for i in range(9)]
    theta = torch.atan2(s_th, c_th)
    xs = torch.linspace(0, W-1, W, device=dev)
    ys = torch.linspace(0, H-1, H, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    canvas = torch.zeros(3, H, W, device=dev)
    for i in range(G.size(0)):
        cos_t, sin_t = torch.cos(theta[i]), torch.sin(theta[i])
        X = gx - cx[i]; Y = gy - cy[i]
        Xr =  cos_t*X + sin_t*Y
        Yr = -sin_t*X + cos_t*Y
        sx_i = torch.clamp(sx[i], min=1e-6)
        sy_i = torch.clamp(sy[i], min=1e-6)
        gauss = torch.exp(-0.5*((Xr/sx_i)**2 + (Yr/sy_i)**2))
        mask = gauss > threshold
        if not bool(mask.any()): continue
        a = torch.clamp(alpha_val*gauss, 0.0, 1.0)
        col = torch.stack([r[i], g[i], b[i]])[:, None, None]
        a_m = a[mask]
        for c in range(3):
            old = canvas[c][mask]
            canvas[c][mask] = old*(1.0-a_m) + col[c]*a_m
    return canvas.clamp(0,1)

def to_png(timg):  # [3,H,W] -> np.uint8[H,W,3]
    return (timg.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)

# ---------- Metrics ----------
def psnr_from_mse(m, max_val=1.0):
    if m <= 1e-12: return 99.0
    return 10.0*math.log10((max_val**2)/m)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser("Test codebook reconstruction")
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--labels_npy", required=True)     # k{K}_labels.npy (全数据拼接后的labels)
    ap.add_argument("--centers_npy", required=True)    # k{K}_centers.npy (原始尺度9维)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--num_samples", type=int, default=8)
    ap.add_argument("--out_dir", default="./codebook_test")
    ap.add_argument("--image_size", type=int, default=64)
    ap.add_argument("--alpha_val", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.0039)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = args.device

    meta = pd.read_csv(args.metadata_csv)
    if "abs_path" not in meta.columns: raise ValueError("metadata_csv 需要包含 'abs_path' 列")
    paths = meta["abs_path"].tolist()

    labels = np.load(args.labels_npy).astype(np.int64)  # [N_all]
    centers = np.load(args.centers_npy).astype(np.float32)  # [K,9]
    if centers.shape[0] != args.K or centers.shape[1] < 9:
        raise ValueError("centers 期望形状为 [K,9+] 且 K 匹配")

    # 逐文件计数，用于切片 labels
    lens = [count_len(p) for p in paths]
    if sum(lens) != labels.shape[0]:
        raise ValueError(f"labels 总数 {labels.shape[0]} 与 JSON 高斯计数 {sum(lens)} 不一致")

    # 随机抽样一些文件索引
    rng = np.random.default_rng(args.seed)
    non_empty = [i for i,n in enumerate(lens) if n>0]
    pick = rng.choice(non_empty, size=min(args.num_samples, len(non_empty)), replace=False)

    # 遍历，渲染 GT 与 Codebook 重建
    offset = 0
    rows = []
    for idx, n in enumerate(lens):
        if n == 0: 
            continue
        lb = labels[offset:offset+n]         # [n]
        offset += n
        if idx not in set(pick): 
            continue

        gt = load_vectors(paths[idx])        # [n,9] from JSON
        rec = centers[lb]                    # [n,9] via codebook

        # 渲染
        H=W=args.image_size
        gt_img  = render_gaussians_px(gt,  H, W, args.alpha_val, args.threshold, dev)
        rec_img = render_gaussians_px(rec, H, W, args.alpha_val, args.threshold, dev)

        # 指标
        # 参数域
        mae = float(np.mean(np.abs(rec - gt)))
        mse = float(np.mean((rec - gt)**2))
        psnr_p = psnr_from_mse(mse, max_val=float(np.max(rec.max(axis=0) - rec.min(axis=0)) + 1e-6))
        # 渲染域
        diff = to_png(gt_img).astype(np.float32)/255.0 - to_png(rec_img).astype(np.float32)/255.0
        mse_r = float(np.mean(diff**2))
        psnr_r = psnr_from_mse(mse_r, max_val=1.0)

        # 拼接并保存
        both = Image.new("RGB", (W*2, H))
        both.paste(Image.fromarray(to_png(gt_img)), (0,0))
        both.paste(Image.fromarray(to_png(rec_img)), (W,0))
        out_path = os.path.join(args.out_dir, f"case_{idx:05d}.png")
        both.save(out_path)

        rows.append({"file_index": int(idx), "gaussians": int(n),
                     "param_mae": mae, "param_mse": mse, "param_psnr": psnr_p,
                     "render_mse": mse_r, "render_psnr": psnr_r,
                     "png": out_path})

    # 汇总
    import csv
    csv_path = os.path.join(args.out_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["file_index","gaussians","param_mae","param_mse","param_psnr","render_mse","render_psnr","png"])
        w.writeheader()
        for r in rows: w.writerow(r)

    # 打印均值
    if rows:
        pm = np.mean([r["param_mae"] for r in rows]); rm = np.mean([r["render_mse"] for r in rows])
        print(f"Done. {len(rows)} samples.")
        print(f"Param MAE mean={pm:.4f} | Render MSE mean={rm:.6f}")
        print(f"CSV: {csv_path}")
    else:
        print("No samples selected.")

if __name__ == "__main__":
    main()