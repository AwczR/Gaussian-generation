# train.py
import os, csv, json, math, time, yaml, random, shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import RVQVAE
from renderer import render_gaussians  # 使用你提供的渲染函数


# ======================= I/O & Preprocess =======================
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
        mu_x = g["mu_x"]; mu_y = g["mu_y"]
        sigma_x = g["sigma_x"]; sigma_y = g["sigma_y"]
        amp = g.get("amp", [0.0, 0.0, 0.0])
        rows.append([
            mu_x, mu_y, sigma_x, sigma_y,
            math.sin(theta), math.cos(theta),
            amp[0], amp[1], amp[2]
        ])
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expect (T,9), got {arr.shape} @ {path}")
    return arr

def _load_any(path: Path) -> np.ndarray:
    # 支持 .json(含你的高斯格式)/.npy/.npz/.jsonl/.txt/.csv -> (T,D)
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
                if line.strip(): rows.append(json.loads(line))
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

def _read_metadata(meta_csv: Path, base_dir: Optional[str], has_split: Optional[bool], val_ratio: float, seed: int) -> List[dict]:
    items = []
    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fns = set(reader.fieldnames or [])
        assert ("path" in fns) or ("abs_path" in fns), "metadata.csv 需包含 path 或 abs_path"
        rows = [row for row in reader]
    for row in rows:
        src = row["abs_path"] if "abs_path" in row and row["abs_path"] else row.get("path", "")
        row["abs_path"] = str(_resolve_path(src, base_dir))
    if has_split is None:
        has_split = ("split" in rows[0])
    if not has_split:
        rng = random.Random(seed)
        rng.shuffle(rows)
        k = max(1, int(len(rows) * val_ratio))
        for i, r in enumerate(rows):
            r["split"] = "val" if i < k else "train"
    items = rows
    assert any(r["split"].lower() == "train" for r in items) and any(r["split"].lower() == "val" for r in items), "需包含 train 与 val"
    return items

def _fit_mean_std(train_paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    chunks = []
    for p in train_paths:
        a = _load_any(p)
        chunks.append(a.reshape(-1, a.shape[1]))
    cat = np.concatenate(chunks, axis=0)
    mean = cat.mean(axis=0).astype(np.float32)
    std = (cat.std(axis=0) + 1e-8).astype(np.float32)
    return mean, std

def _fit_min_max(train_paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    mins = None; maxs = None
    for p in train_paths:
        a = _load_any(p)
        mn = a.min(axis=0); mx = a.max(axis=0)
        mins = mn if mins is None else np.minimum(mins, mn)
        maxs = mx if maxs is None else np.maximum(maxs, mx)
    return mins.astype(np.float32), maxs.astype(np.float32)

def build_cache_from_metadata(cfg: Dict, out_root: Path) -> Tuple[Path, int]:
    """
    生成缓存：
      out_root/
        train/*.npy + manifest.txt
        val/*.npy   + manifest.txt
        scaler.npz  (保存 normalize 模式与参数)
    """
    meta_csv = Path(cfg["data"]["metadata_csv"]).expanduser().resolve()
    base_dir = cfg["data"].get("metadata_base_dir")
    has_split = cfg["data"].get("has_split", None)
    val_ratio = float(cfg["data"].get("val_ratio", 0.05))
    seed = int(cfg.get("seed", 0))
    items = _read_metadata(meta_csv, base_dir, has_split, val_ratio, seed)

    train_paths = [Path(it["abs_path"]) for it in items if it["split"].lower() == "train"]
    val_paths   = [Path(it["abs_path"]) for it in items if it["split"].lower() == "val"]

    d_in = int(_load_any(train_paths[0]).shape[1])

    normalize = cfg["data"].get("normalize", "standardize")  # standardize|minmax|none
    eps = 1e-8
    scaler = {"mode": normalize}
    if normalize == "standardize":
        mean, std = _fit_mean_std(train_paths)
        scaler.update({"mean": mean, "std": std})
    elif normalize == "minmax":
        stats_pt = cfg["data"].get("stats_pt", "")
        if stats_pt and Path(stats_pt).exists():
            obj = torch.load(stats_pt, map_location="cpu")
            mins = obj["mins"].cpu().numpy().astype(np.float32)
            maxs = obj["maxs"].cpu().numpy().astype(np.float32)
        else:
            mins, maxs = _fit_min_max(train_paths)
        scaler.update({"mins": mins, "maxs": maxs})
    else:
        pass

    (out_root / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "val").mkdir(parents=True, exist_ok=True)
    # 保存 scaler
    np.savez(out_root / "scaler.npz", **{k: v for k, v in scaler.items() if isinstance(v, np.ndarray)}, mode=normalize)

    def _apply(arr: np.ndarray) -> np.ndarray:
        if normalize == "standardize":
            mean = scaler["mean"]; std = scaler["std"]
            return (arr - mean) / (std + eps)
        if normalize == "minmax":
            mins = scaler["mins"]; maxs = scaler["maxs"]
            return (arr - mins) / (maxs - mins + eps)
        return arr

    def _dump(paths: List[Path], split: str):
        mani = []
        for i, p in enumerate(paths):
            arr = _apply(_load_any(p))
            out = out_root / split / f"{i:08d}.npy"
            np.save(out, arr.astype(np.float32))
            mani.append(out.name)
        with open(out_root / split / "manifest.txt", "w") as f:
            f.write("\n".join(mani))

    _dump(train_paths, "train")
    _dump(val_paths, "val")
    return out_root, d_in


# ======================= Dataset =======================
class NpySeqDataset(Dataset):
    def __init__(self, root: Path, split: str, pad_to: Optional[int] = None):
        self.root = root / split
        man = self.root / "manifest.txt"
        self.files = [self.root / line.strip() for line in open(man) if line.strip()]
        assert len(self.files), f"No data in {self.root}"
        sample = np.load(self.files[0])
        self.d_in = int(sample.shape[1])
        self.pad_to = pad_to

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        x = torch.from_numpy(np.load(self.files[idx])).float()  # (T,D)
        T, D = x.shape
        if self.pad_to is None:
            mask = torch.ones(T)
            return x, mask
        L = self.pad_to
        if T > L: x = x[:L]; T = L
        pad_len = L - T
        if pad_len > 0:
            x = torch.cat([x, torch.zeros(pad_len, D)], 0)
        mask = torch.zeros(L); mask[:T] = 1.0
        return x, mask

def collate(batch):
    maxT = max(item[0].shape[0] for item in batch)
    D = batch[0][0].shape[1]
    xs, ms = [], []
    for x, m in batch:
        T = x.shape[0]
        if T < maxT:
            x = torch.cat([x, torch.zeros(maxT - T, D)], 0)
            m = torch.cat([m, torch.zeros(maxT - T)], 0)
        xs.append(x); ms.append(m)
    return torch.stack(xs, 0), torch.stack(ms, 0)


# ======================= Train utils =======================
def save_checkpoint(obj: Dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)

def save_config(cfg: Dict, out_dir: Path):
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "configs" / "used_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

def setup_experiment_dirs(cfg: Dict) -> Path:
    root = Path(cfg["train"]["out_root"]).expanduser()
    run_name = cfg["train"].get("run_name") or time.strftime("%Y%m%d-%H%M%S")
    out_dir = root / run_name
    for sub in ["checkpoints", "logs", "samples", "configs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    try:
        src = Path(cfg["data"]["metadata_csv"]).expanduser()
        shutil.copy2(src, out_dir / "configs" / "metadata.csv")
    except Exception:
        pass
    return out_dir

def log_scalar(logfile: Path, step: int, scalars: Dict[str, float], split: str):
    header = ["step", "split"] + list(scalars.keys())
    write_header = not logfile.exists()
    with open(logfile, "a", newline="") as f:
        w = csv.writer(f)
        if write_header: w.writerow(header)
        w.writerow([step, split] + [float(scalars[k]) for k in scalars])

def _load_scaler_npz(scaler_path: Path):
    obj = np.load(scaler_path, allow_pickle=True)
    mode = str(obj["mode"]) if "mode" in obj.files else "standardize"
    pack = {"mode": mode}
    for k in ["mean", "std", "mins", "maxs"]:
        if k in obj.files: pack[k] = obj[k]
    return pack

def _denorm(arr: np.ndarray, scaler: dict, eps: float = 1e-8):
    mode = scaler.get("mode", "standardize")
    if mode == "standardize" and ("mean" in scaler and "std" in scaler):
        return arr * (scaler["std"] + eps) + scaler["mean"]
    if mode == "minmax" and ("mins" in scaler and "maxs" in scaler):
        return arr * (scaler["maxs"] - scaler["mins"] + eps) + scaler["mins"]
    return arr  # none

@torch.no_grad()
def save_recon_samples(model, loader, device, out_dir: Path, epoch: int, render_cfg: Dict, max_batches: int = 1):
    from PIL import Image

    # 渲染参数与 renderer.py 对齐
    H = int(render_cfg.get("H", 64))
    W = int(render_cfg.get("W", 64))
    alpha_val = float(render_cfg.get("alpha_val", 0.5))
    threshold = float(render_cfg.get("threshold", 1.0/255.0))

    # 反归一化参数
    scaler_path = out_dir / "cache" / "scaler.npz"
    scaler = _load_scaler_npz(scaler_path) if scaler_path.exists() else {"mode": "none"}

    model.eval()
    bcnt = 0
    for x, m in loader:
        x, m = x.to(device), m.to(device)
        out = model(x, m)
        # 第一个样本
        gt = x[0].cpu().numpy()           # (T,9) 归一化后
        hat = out["x_hat"][0].cpu().numpy()

        # 反归一化到原域（像素/幅值）
        gt_dn  = _denorm(gt, scaler)
        hat_dn = _denorm(hat, scaler)

        # 转 torch 并渲染（renderer 期望 Kx9，像素坐标）
        g_gt  = torch.from_numpy(gt_dn).to(device)
        g_hat = torch.from_numpy(hat_dn).to(device)
        img_gt  = render_gaussians(g_gt,  H, W, alpha_val=alpha_val, threshold=threshold)  # (3,H,W)
        img_hat = render_gaussians(g_hat, H, W, alpha_val=alpha_val, threshold=threshold)

        # 拼接输出（左右对比）
        side = torch.cat([img_gt, img_hat], dim=2)  # (3,H,2W)
        side = (side.clamp(0,1) * 255).byte().permute(1,2,0).cpu().numpy()
        (out_dir / "samples").mkdir(parents=True, exist_ok=True)
        Image.fromarray(side).save(out_dir / f"samples/recon_epoch{epoch:03d}.png")

        bcnt += 1
        if bcnt >= max_batches: break


def train_one_epoch(model, loader, opt, device, grad_clip, log_interval):
    model.train()
    scalars = {"loss": 0.0, "recon": 0.0, "vq": 0.0}; n_items = 0
    for step, (x, m) in enumerate(loader, 1):
        x, m = x.to(device), m.to(device)
        out = model(x, m)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        if grad_clip > 0: nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        B = x.size(0)
        scalars["loss"] += out["loss"].item() * B
        scalars["recon"] += out["recon_loss"].item() * B
        scalars["vq"] += out["vq_loss"].item() * B
        n_items += B
        if step % log_interval == 0:
            print(f"step {step:05d} | loss {out['loss'].item():.4f} | recon {out['recon_loss'].item():.4f} | vq {out['vq_loss'].item():.4f}")
    for k in scalars: scalars[k] /= max(1, n_items)
    return scalars

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scalars = {"loss": 0.0, "recon": 0.0, "vq": 0.0}; n_items = 0
    for x, m in loader:
        x, m = x.to(device), m.to(device)
        out = model(x, m)
        B = x.size(0)
        scalars["loss"] += out["loss"].item() * B
        scalars["recon"] += out["recon_loss"].item() * B
        scalars["vq"] += out["vq_loss"].item() * B
        n_items += B
    for k in scalars: scalars[k] /= max(1, n_items)
    return scalars


# ======================= Main =======================
def main(cfg: Dict):
    out_dir = setup_experiment_dirs(cfg)
    save_config(cfg, out_dir)
    log_csv = out_dir / "logs" / "scalars.csv"

    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir, d_in = build_cache_from_metadata(cfg, cache_dir)
    print(f"d_in={d_in}")

    ds_train = NpySeqDataset(cache_dir, "train", pad_to=cfg["data"].get("pad_to"))
    ds_val   = NpySeqDataset(cache_dir, "val",   pad_to=cfg["data"].get("pad_to"))
    loader_train = DataLoader(ds_train, batch_size=cfg["train"]["batch_size"], shuffle=True,
                              num_workers=cfg["train"]["num_workers"], collate_fn=collate,
                              pin_memory=True, drop_last=True)
    loader_val = DataLoader(ds_val, batch_size=cfg["train"]["batch_size"], shuffle=False,
                            num_workers=cfg["train"]["num_workers"], collate_fn=collate,
                            pin_memory=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["train"]["cuda"] else "cpu")
    model = RVQVAE(
        d_in=d_in,
        d_model=cfg["model"]["d_model"],
        d_latent=cfg["model"]["d_latent"],
        num_codebooks=cfg["model"]["num_codebooks"],
        codebook_size=cfg["model"]["codebook_size"],
        recon_loss=cfg["model"]["recon_loss"],
        vq_beta=cfg["model"]["vq_beta"],
        ema=cfg["model"]["ema"],
        ema_decay=cfg["model"]["ema_decay"],
        n_layers_enc=cfg["model"]["n_layers_enc"],
        n_layers_dec=cfg["model"]["n_layers_dec"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"],
                              betas=tuple(cfg["optim"]["betas"]), weight_decay=cfg["optim"]["weight_decay"])
    total_steps = max(1, math.ceil(len(loader_train) * cfg["train"]["epochs"]))
    warmup = int(cfg["optim"]["warmup_steps"])
    def lr_lambda(step):
        if step < warmup: return max(1e-8, step / max(1, warmup))
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    best = float("inf"); global_step = 0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        tr = train_one_epoch(model, loader_train, optim, device, cfg["train"]["grad_clip"], cfg["train"]["log_interval"])
        sched.step()
        va = evaluate(model, loader_val, device)
        print(f"epoch {epoch:03d} | {time.time()-t0:.1f}s | train {tr} | val {va}")

        log_scalar(log_csv, epoch, {"loss": tr["loss"], "recon": tr["recon"], "vq": tr["vq"]}, "train")
        log_scalar(log_csv, epoch, {"loss": va["loss"], "recon": va["recon"], "vq": va["vq"]}, "val")
        save_recon_samples(model, loader_val, device, out_dir, epoch, cfg.get("render", {}))

        ckpt = {"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
                "cfg": cfg, "epoch": epoch, "global_step": global_step}
        torch.save(ckpt, out_dir / "checkpoints" / "last.pt")
        if va["loss"] < best:
            best = va["loss"]
            torch.save(ckpt, out_dir / "checkpoints" / "best.pt")
    print("done")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg.get("seed", 0))
    if seed > 0:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    main(cfg)