# build_kmeans_codebook.py
import os, csv, json, math, argparse, yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# 需要 scikit-learn
try:
    from sklearn.cluster import MiniBatchKMeans
except Exception as e:
    raise RuntimeError("pip install scikit-learn") from e


# ------------------------ I/O ------------------------
def _resolve_path(p: str, base: Optional[str]) -> Path:
    pp = Path(p)
    if pp.is_absolute() or base is None:
        return pp
    return Path(base) / pp

def _load_gaussian_json(path: Path) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for g in data:
        theta = g.get("theta", 0.0)
        amp = g.get("amp", [0.0, 0.0, 0.0])
        rows.append([
            g["mu_x"], g["mu_y"], g["sigma_x"], g["sigma_y"],
            math.sin(theta), math.cos(theta),
            amp[0], amp[1], amp[2],
        ])
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expect (T,9), got {arr.shape} @ {path}")
    return arr

def _load_any(path: Path) -> np.ndarray:
    if path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return _load_gaussian_json(path)
        return np.asarray(data, dtype=np.float32)
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".npz":
        z = np.load(path); key = "seq" if "seq" in z.files else z.files[0]; arr = z[key]
    elif path.suffix == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        arr = np.asarray(rows, dtype=np.float32)
    elif path.suffix in [".txt", ".csv"]:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    parts = line.replace(",", " ").split()
                    rows.append([float(x) for x in parts])
        arr = np.asarray(rows, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported file: {path}")
    if arr.ndim != 2:
        raise ValueError(f"Expect (T,D), got {arr.shape} @ {path}")
    return arr.astype(np.float32)

def _read_metadata(meta_csv: Path, base_dir: Optional[str], has_split: Optional[bool],
                   val_ratio: float, seed: int) -> List[dict]:
    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fns = set(reader.fieldnames or [])
        assert ("path" in fns) or ("abs_path" in fns), "metadata.csv must have path or abs_path"
        rows = [row for row in reader]
    for r in rows:
        src = r["abs_path"] if r.get("abs_path") else r.get("path", "")
        r["abs_path"] = str(_resolve_path(src, base_dir))
    if has_split is None:
        has_split = ("split" in rows[0])
    if not has_split:
        import random
        rnd = random.Random(seed)
        rnd.shuffle(rows)
        k = max(1, int(len(rows) * val_ratio))
        for i, r in enumerate(rows):
            r["split"] = "val" if i < k else "train"
    assert any(r["split"].lower() == "train" for r in rows) and any(r["split"].lower() == "val" for r in rows)
    return rows


# ------------------------ Normalize ------------------------
def fit_scaler(train_paths: List[Path], mode: str, stats_pt: Optional[str]) -> Dict[str, np.ndarray]:
    eps = 1e-8
    scaler = {"mode": mode}
    if mode == "standardize":
        chunks = []
        for p in train_paths:
            a = _load_any(p)
            chunks.append(a.reshape(-1, a.shape[1]))
        cat = np.concatenate(chunks, axis=0)
        scaler["mean"] = cat.mean(axis=0).astype(np.float32)
        scaler["std"] = (cat.std(axis=0) + eps).astype(np.float32)
    elif mode == "minmax":
        if stats_pt and Path(stats_pt).exists():
            import torch
            obj = torch.load(stats_pt, map_location="cpu")
            scaler["mins"] = obj["mins"].cpu().numpy().astype(np.float32)
            scaler["maxs"] = obj["maxs"].cpu().numpy().astype(np.float32)
        else:
            mins, maxs = None, None
            for p in train_paths:
                a = _load_any(p)
                mn, mx = a.min(axis=0), a.max(axis=0)
                mins = mn if mins is None else np.minimum(mins, mn)
                maxs = mx if maxs is None else np.maximum(maxs, mx)
            scaler["mins"] = mins.astype(np.float32)
            scaler["maxs"] = maxs.astype(np.float32)
    else:
        pass
    return scaler

def apply_norm(arr: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    eps = 1e-8
    mode = scaler.get("mode", "none")
    if mode == "standardize" and ("mean" in scaler and "std" in scaler):
        return (arr - scaler["mean"]) / (scaler["std"] + eps)
    if mode == "minmax" and ("mins" in scaler and "maxs" in scaler):
        return (arr - scaler["mins"]) / (scaler["maxs"] - scaler["mins"] + eps)
    return arr

def denorm(arr: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    eps = 1e-8
    mode = scaler.get("mode", "none")
    if mode == "standardize" and ("mean" in scaler and "std" in scaler):
        return arr * (scaler["std"] + eps) + scaler["mean"]
    if mode == "minmax" and ("mins" in scaler and "maxs" in scaler):
        return arr * (scaler["maxs"] - scaler["mins"] + eps) + scaler["mins"]
    return arr


# ------------------------ KMeans ------------------------
def train_kmeans_codebook(train_paths: List[Path], scaler: Dict[str, np.ndarray],
                          sample_cap: int, K: int, batch_size: int = 8192, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    pool = []
    for p in train_paths:
        arr = _load_any(p)
        arr = apply_norm(arr, scaler)
        if arr.shape[0] > 0:
            pool.append(arr)
    X = np.concatenate(pool, axis=0)
    if sample_cap > 0 and X.shape[0] > sample_cap:
        idx = rng.choice(X.shape[0], size=sample_cap, replace=False)
        X = X[idx]
    km = MiniBatchKMeans(n_clusters=K, batch_size=batch_size, random_state=seed, n_init="auto", verbose=0)
    km.fit(X)
    return km.cluster_centers_.astype(np.float32)

def quantize_sequence(arr: np.ndarray, centroids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x2 = (arr ** 2).sum(axis=1, keepdims=True)
    c2 = (centroids ** 2).sum(axis=1, keepdims=True).T
    xe = arr @ centroids.T
    dist = x2 + c2 - 2.0 * xe
    codes = dist.argmin(axis=1)
    recon = centroids[codes]
    return codes, recon


# ------------------------ PIL Rendering ------------------------
def render_gaussians_pil(seq_dn: np.ndarray, H: int, W: int,
                         alpha_val: float = 0.5, threshold: float = 1.0/255.0) -> Image.Image:
    """
    seq_dn: (T,9) 反归一化后的参数（μx, μy, σx, σy, sinθ, cosθ, amp_r, amp_g, amp_b）
    返回 PIL.Image(RGB)
    """
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

    for g in seq_dn:
        mu_x, mu_y, sig_x, sig_y, sin_t, cos_t, ar, ag, ab = g
        if sig_x <= 0 or sig_y <= 0:
            continue
        dx = xx - float(mu_x)
        dy = yy - float(mu_y)
        x_r = dx * float(cos_t) + dy * float(sin_t)
        y_r = -dx * float(sin_t) + dy * float(cos_t)
        exp_term = -0.5 * ((x_r / float(sig_x))**2 + (y_r / float(sig_y))**2)
        g_val = np.exp(exp_term, dtype=np.float32)
        alpha = g_val * float(alpha_val)
        mask = alpha > float(threshold)
        if not np.any(mask):
            continue
        a = alpha[mask][..., None]                 # (M,1)
        color = np.array([ar, ag, ab], dtype=np.float32)[None, :]  # (1,3)
        old = canvas[mask]                         # (M,3)
        canvas[mask] = old * (1.0 - a) + a * color

    canvas = np.clip(canvas, 0.0, 1.0)
    return Image.fromarray((canvas * 255).astype(np.uint8), mode="RGB")

def render_pair_pil(gt_dn: np.ndarray, recon_dn: np.ndarray, H: int, W: int,
                    alpha_val: float, threshold: float) -> Image.Image:
    img_L = render_gaussians_pil(gt_dn,   H, W, alpha_val, threshold)
    img_R = render_gaussians_pil(recon_dn, H, W, alpha_val, threshold)
    side = Image.new("RGB", (W*2, H))
    side.paste(img_L, (0, 0))
    side.paste(img_R, (W, 0))
    return side


# ------------------------ Main ------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="./runs/kmeans_codebook")
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--sample_cap", type=int, default=2_000_000)
    ap.add_argument("--val_samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    meta_csv = Path(cfg["data"]["metadata_csv"]).expanduser().resolve()
    base_dir = cfg["data"].get("metadata_base_dir")
    has_split = cfg["data"].get("has_split", None)
    val_ratio = float(cfg["data"].get("val_ratio", 0.05))
    seed = int(cfg.get("seed", args.seed))
    items = _read_metadata(meta_csv, base_dir, has_split, val_ratio, seed)
    train_paths = [Path(it["abs_path"]) for it in items if it["split"].lower() == "train"]
    val_paths   = [Path(it["abs_path"]) for it in items if it["split"].lower() == "val"]

    scaler = fit_scaler(train_paths, cfg["data"].get("normalize", "minmax"), cfg["data"].get("stats_pt", ""))
    out_root = Path(args.out_dir).expanduser().resolve()
    (out_root / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_root / "samples").mkdir(parents=True, exist_ok=True)

    centroids = train_kmeans_codebook(train_paths, scaler, sample_cap=args.sample_cap,
                                      K=args.K, batch_size=8192, seed=seed)
    np.save(out_root / "checkpoints" / f"codebook_K{args.K}.npy", centroids)
    np.savez(out_root / "checkpoints" / "scaler.npz",
             mode=scaler.get("mode","none"),
             mean=scaler.get("mean", None),
             std=scaler.get("std", None),
             mins=scaler.get("mins", None),
             maxs=scaler.get("maxs", None))

    # 渲染参数（与之前一致）
    rcfg = cfg.get("render", {})
    H = int(rcfg.get("H", 64))
    W = int(rcfg.get("W", 64))
    alpha_val = float(rcfg.get("alpha_val", 0.5))
    threshold = float(rcfg.get("threshold", 1.0/255.0))

    # 评估并渲染
    rng = np.random.RandomState(seed)
    pick = val_paths if len(val_paths) <= args.val_samples else list(rng.choice(val_paths, size=args.val_samples, replace=False))
    metrics_path = out_root / "samples" / "metrics.csv"
    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            import csv as _csv
            _csv.writer(f).writerow(["file", "K", "tokens", "mse_norm"])
    for i, p in enumerate(pick):
        arr = _load_any(p)                  # (T,9), 原始域
        arr_n = apply_norm(arr, scaler)     # 归一化
        codes, recon_n = quantize_sequence(arr_n, centroids)
        arr_dn   = denorm(arr_n, scaler)
        recon_dn = denorm(recon_n, scaler)
        img = render_pair_pil(arr_dn, recon_dn, H, W, alpha_val, threshold)
        img.save(out_root / "samples" / f"val_{i:03d}_gt_recon.png")

        mse = float(np.mean((arr_n - recon_n) ** 2))
        with open(metrics_path, "a", newline="") as f:
            import csv as _csv
            _csv.writer(f).writerow([str(p), args.K, arr.shape[0], f"{mse:.6f}"])

    print(f"Done. Codebook -> {out_root/'checkpoints'} ; samples -> {out_root/'samples'}")


if __name__ == "__main__":
    main()