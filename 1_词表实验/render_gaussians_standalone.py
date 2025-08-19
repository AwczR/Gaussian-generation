# render_gaussians_standalone.py
import argparse, os
from pathlib import Path
import numpy as np
import torch
from PIL import Image

def render_gaussians_px(gaussians, H, W, alpha_val=0.5, threshold=0.0039, device="cpu"):
    """
    gaussians: [N,9] = [mu_x,mu_y,sx,sy,sinθ,cosθ,r,g,b]  (像素坐标/尺度，颜色0..1)
    返回: torch.FloatTensor [3,H,W], 0..1
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    G = torch.tensor(gaussians, dtype=torch.float32, device=dev)  # [N,9]
    if G.numel() == 0:
        return torch.zeros(3, H, W, device=dev)

    cx, cy, sx, sy, s_th, c_th, r, g, b = [G[:, i] for i in range(9)]
    theta = torch.atan2(s_th, c_th)  # [-pi, pi]

    # 网格（像素坐标）
    xs = torch.linspace(0, W - 1, W, device=dev)
    ys = torch.linspace(0, H - 1, H, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [H,W]

    canvas = torch.zeros(3, H, W, device=dev)  # 累积到黑背景
    for i in range(G.size(0)):
        # 旋转到高斯主轴
        cos_t, sin_t = torch.cos(theta[i]), torch.sin(theta[i])
        X = gx - cx[i]
        Y = gy - cy[i]
        Xr =  cos_t * X + sin_t * Y
        Yr = -sin_t * X + cos_t * Y

        # 椭圆高斯
        # 防止除零
        sx_i = torch.clamp(sx[i], min=1e-6)
        sy_i = torch.clamp(sy[i], min=1e-6)
        gauss = torch.exp(-0.5 * ((Xr / sx_i) ** 2 + (Yr / sy_i) ** 2))  # [H,W]

        # 阈值加速
        mask = gauss > threshold
        if not mask.any():
            continue

        # per-gaussian alpha，简单“over”合成
        a = torch.clamp(alpha_val * gauss, 0.0, 1.0)  # [H,W]
        # 颜色
        col = torch.stack([r[i], g[i], b[i]])[:, None, None]  # [3,1,1]
        # 仅在mask区域更新
        a_m = a[mask]
        for c, colc in enumerate(col):
            old = canvas[c][mask]
            canvas[c][mask] = old * (1.0 - a_m) + colc * a_m

    return canvas.clamp(0.0, 1.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--image_size", type=int, default=64)
    ap.add_argument("--alpha_val", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.0039)
    ap.add_argument("--glob", default="sample_*.npy")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(Path(args.npy_dir).glob(args.glob))
    for f in files:
        arr = np.load(f)  # [N,9] 或 [N,8]
        if arr.ndim != 2 or arr.shape[1] not in (8, 9):
            # 跳过非法
            print(f"skip {f.name}: shape {arr.shape}")
            continue
        if arr.shape[1] == 8:
            # 若只有8维（无b通道），复制第7维作为b，颜色可能发灰，这里保守设为0
            # 更合理的做法是你的生成流程输出9维
            arr = np.concatenate([arr, np.zeros((arr.shape[0], 1), np.float32)], axis=1)

        img = render_gaussians_px(arr, args.image_size, args.image_size,
                                  alpha_val=args.alpha_val,
                                  threshold=args.threshold,
                                  device=args.device).cpu()
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(img_np).save(os.path.join(args.out_dir, f.stem + ".png"))

    print(f"done. saved {len(files)} images to {args.out_dir}")

if __name__ == "__main__":
    main()