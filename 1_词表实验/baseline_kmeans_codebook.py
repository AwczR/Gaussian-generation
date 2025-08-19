import argparse, json, math, os, pathlib, time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.cluster import KMeans

# 可选：用于渲染域评估（同你项目）
def try_import_renderer(alpha_val, threshold, image_size):
    try:
        from renderer import render_gaussians
        def to_renderable(seq):  # seq: [N, D] with D=9 or 8
            if seq.shape[1] == 8:
                # 若只有8维，按你旧逻辑补第9维（复制第8维作不透明度）
                seq = np.concatenate([seq, seq[:, 7:8]], axis=1)
            return torch.tensor(seq, dtype=torch.float32)
        def render(seq_np):
            seq = to_renderable(seq_np)  # [N,9]
            canvas = render_gaussians(seq, image_size, image_size, alpha_val, threshold)  # [3,H,W]
            return canvas.clamp(0, 1).cpu().numpy()
        return render
    except Exception:
        return None

def load_vectors_from_json(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    vecs = []
    for g in data:
        theta = g["theta"]
        vecs.append([
            g["mu_x"], g["mu_y"],
            g["sigma_x"], g["sigma_y"],
            math.sin(theta), math.cos(theta),
            g["amp"][0], g["amp"][1], g["amp"][2]
        ])
    return np.array(vecs, dtype=np.float32)  # [Ni, 9]

def normalize(v, mins, maxs):
    # 映射到[-1,1]；落在区间外的值将按线性外推
    rng = (maxs - mins).copy()
    rng[rng == 0] = 1.0
    x01 = (v - mins) / rng
    return x01 * 2.0 - 1.0

def denormalize(v_norm, mins, maxs):
    rng = (maxs - mins).copy()
    rng[rng == 0] = 1.0
    x01 = (v_norm + 1.0) / 2.0
    return x01 * rng + mins

def psnr_mse(mse, max_val=1.0):
    if mse <= 1e-12: return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--stats_path", required=True)
    ap.add_argument("--output_dir", default="./kmeans_codebook")
    ap.add_argument("--Ks", type=str, default="128,256,512,1024")
    ap.add_argument("--max_files", type=int, default=0, help="0=all")
    ap.add_argument("--render_eval", action="store_true")
    ap.add_argument("--alpha_val", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.0039)
    ap.add_argument("--image_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 读 metadata 列：必须包含 abs_path
    meta = pd.read_csv(args.metadata_csv)
    if "abs_path" not in meta.columns:
        raise ValueError("metadata_csv must contain column 'abs_path' with JSON paths.")
    file_paths = meta["abs_path"].tolist()
    if args.max_files > 0:
        file_paths = file_paths[:args.max_files]

    # 载入 mins/maxs（维度应为9）
    stats = torch.load(args.stats_path)
    mins = stats["mins"].cpu().numpy().astype(np.float32)
    maxs = stats["maxs"].cpu().numpy().astype(np.float32)
    if mins.shape[0] not in (8, 9):
        raise ValueError(f"Expected 8 or 9 dims in stats, got {mins.shape[0]}")
    D = mins.shape[0]

    # 汇总所有高斯元向量
    all_vecs = []
    file_offsets = [0]
    print(f"Scanning {len(file_paths)} JSON files...")
    for p in tqdm(file_paths):
        v = load_vectors_from_json(p)
        if v.size == 0:
            file_offsets.append(file_offsets[-1])
            continue
        if v.shape[1] != D:
            # 若JSON有9维而stats只有8维或相反，做安全裁剪/补列
            if v.shape[1] > D:
                v = v[:, :D]
            else:
                pad = np.zeros((v.shape[0], D - v.shape[1]), dtype=np.float32)
                v = np.concatenate([v, pad], axis=1)
        all_vecs.append(v)
        file_offsets.append(file_offsets[-1] + v.shape[0])

    if len(all_vecs) == 0:
        raise RuntimeError("No gaussian vectors found.")
    X = np.concatenate(all_vecs, axis=0)  # [N, D]
    N = X.shape[0]
    print(f"Total gaussians: {N}, dim: {D}")

    # 归一化到[-1,1]
    Xn = normalize(X, mins, maxs)

    # 可选渲染器
    render_fn = try_import_renderer(args.alpha_val, args.threshold, args.image_size) if args.render_eval else None

    results = []
    for K in [int(k) for k in args.Ks.split(",")]:
        print(f"\nKMeans K={K} ...")
        km = KMeans(n_clusters=K, random_state=args.seed, n_init=10, max_iter=300, verbose=0)
        t0 = time.time()
        km.fit(Xn)  # 在归一化空间聚类
        t1 = time.time()

        centers_n = km.cluster_centers_.astype(np.float32)        # [K,D] in [-1,1]
        labels = km.labels_.astype(np.int32)                      # [N]
        centers = denormalize(centers_n, mins, maxs)              # 反归一化到原尺度
        Xrec_n = centers_n[labels]                                # 重建（归一化）
        Xrec = denormalize(Xrec_n, mins, maxs)

        # 参数域指标
        mae = np.mean(np.abs(X - Xrec))
        mae_dim = np.mean(np.abs(X - Xrec), axis=0)
        mse = np.mean((X - Xrec) ** 2)
        psnr = psnr_mse(mse, max_val=(maxs - mins).max() if D > 0 else 1.0)

        rec = {
            "K": K,
            "N": int(N),
            "dim": int(D),
            "fit_time_s": round(t1 - t0, 3),
            "param_mae": float(mae),
            "param_mse": float(mse),
            "param_psnr": float(psnr),
        }

        # 渲染域指标（可选，抽样以控时）
        if render_fn is not None:
            # 抽样 S 个文件，生成 GT 与重建的渲染
            S = min(64, len(file_paths))
            sel_idx = np.linspace(0, len(file_paths) - 1, S, dtype=int)
            render_mse_list = []
            for si in tqdm(sel_idx, desc=f"Render eval K={K}"):
                s0, s1 = file_offsets[si], file_offsets[si+1]
                if s1 <= s0: continue
                seq_gt = X[s0:s1]              # [Ni,D]
                seq_rec = Xrec[s0:s1]          # [Ni,D]
                img_gt = render_fn(seq_gt)     # [3,H,W]
                img_rc = render_fn(seq_rec)
                mse_img = float(np.mean((img_gt - img_rc) ** 2))
                render_mse_list.append(mse_img)
            if len(render_mse_list) > 0:
                render_mse = float(np.mean(render_mse_list))
                render_psnr = psnr_mse(render_mse, max_val=1.0)
                rec["render_mse"] = render_mse
                rec["render_psnr"] = render_psnr

        results.append(rec)

        # 保存产物
        out_prefix = os.path.join(args.output_dir, f"k{K}")
        np.save(out_prefix + "_centers_norm.npy", centers_n)   # 归一化中心
        np.save(out_prefix + "_centers.npy", centers)          # 原尺度中心
        # 大文件：按需保存labels
        np.save(out_prefix + "_labels.npy", labels)

    # 汇总结果
    df = pd.DataFrame(results).sort_values("K")
    df.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)
    print("\nSummary:\n", df.to_string(index=False))

if __name__ == "__main__":
    main()