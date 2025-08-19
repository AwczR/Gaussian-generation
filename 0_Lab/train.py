#
# 文件: train.py (Mamba+MDN训练流程，最终稳定版)
#
import os, yaml, random, argparse, pathlib, datetime, shutil, math
import torch, torch.nn as nn, pandas as pd, matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.distributions import Normal, Categorical
from tqdm import tqdm

from renderer import render_gaussians
from dataset_gaussian_render import GaussianSequenceDataset
from models import MambaMDN, mdn_loss_fn

# ... 辅助函数 ...
def get_unique_output_dir(prefix="exp"): now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S"); outdir = os.path.join("./outputs", f"{prefix}_{now}"); os.makedirs(outdir, exist_ok=True); return outdir
def set_seed(seed): random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
def split_indices(n, ratio): idx = list(range(n)); random.shuffle(idx); s = int(n * ratio); return idx[:s], idx[s:]
from torch.optim.lr_scheduler import LambdaLR
def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps: return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch: return None, None
    input_seqs = [item[0] for item in batch]
    targets = torch.stack([item[1] for item in batch])
    padded_seqs = torch.nn.utils.rnn.pad_sequence(input_seqs, batch_first=True, padding_value=0.0)
    return padded_seqs, targets

# [FIX 3] 增加损失检查和梯度裁剪
def train_one_epoch(model, loader, dev, optim, scheduler, grad_clip_value):
    model.train()
    pbar = tqdm(loader, desc="Training")
    for input_seq, target in pbar:
        if input_seq is None: continue
        input_seq, target = input_seq.to(dev), target.to(dev)
        
        pi_logits, mu, sigma = model(input_seq)
        loss = mdn_loss_fn(pi_logits, mu, sigma, target)
        
        # 核心防御措施
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Skipping update due to invalid loss: {loss.item()}")
            continue
            
        optim.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_value)
        
        optim.step()
        scheduler.step()
        
        pbar.set_postfix(train_loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

# ... evaluate和viz_generation函数保持不变，它们已经是正确的 ...
@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    total_loss, count = 0, 0
    for input_seq, target in tqdm(loader, desc="Evaluating", leave=False):
        if input_seq is None: continue
        input_seq, target = input_seq.to(dev), target.to(dev)
        pi_logits, mu, sigma = model(input_seq)
        loss = mdn_loss_fn(pi_logits, mu, sigma, target)
        if not torch.isnan(loss) and not torch.isinf(loss):
            total_loss += loss.item() * input_seq.size(0)
            count += input_seq.size(0)
    return total_loss / count if count > 0 else float('inf')

@torch.no_grad()
def viz_generation(model, cfg, epoch, device, outdir, mins, ranges):
    model.eval()
    seeds, n_sample = cfg.get("viz_seeds", [42, 123, 2024]), cfg.get("viz_n", 3)
    H, W = cfg["image_size"], cfg["image_size"]
    
    val_set = GaussianSequenceDataset(cfg["metadata_csv"], split_indices(len(pd.read_csv(cfg["metadata_csv"])), 0.9)[1], cfg, cfg["stats_path"])
    fixed_indices = list(range(min(n_sample, len(val_set))))
    
    fig, axes = plt.subplots(n_sample, 3, figsize=(9.5, 3 * n_sample))
    if n_sample == 1: axes = np.array([axes])

    start_step, end_step = 10, 100

    for i, idx in enumerate(fixed_indices):
        full_seq_norm = val_set[idx][0].unsqueeze(0).to(device)
        current_seq_norm = full_seq_norm[:, :start_step, :]

        for _ in tqdm(range(start_step, end_step), desc=f"Generating sample {idx}", leave=False):
            pi_logits, mu, sigma = model(current_seq_norm)
            pi_dist = Categorical(logits=pi_logits)
            k = pi_dist.sample()
            selected_mu = mu[torch.arange(mu.size(0)), k]
            selected_sigma = sigma[torch.arange(sigma.size(0)), k]
            sample = Normal(selected_mu, selected_sigma).sample()
            current_seq_norm = torch.cat([current_seq_norm, sample.unsqueeze(1)], dim=1)

        final_gen_seq_raw = (current_seq_norm.squeeze(0) + 1) / 2 * ranges.to(device) + mins.to(device)
        gt_start_seq_raw = (full_seq_norm.squeeze(0)[:start_step] + 1) / 2 * ranges.to(device) + mins.to(device)
        gt_end_seq_raw = (full_seq_norm.squeeze(0)[:end_step] + 1) / 2 * ranges.to(device) + mins.to(device)
        
        def to_renderable(seq):
            if seq.shape[1] == 8: return torch.cat([seq, seq[:, 7].unsqueeze(1)], dim=1)
            return seq

        start_canvas = render_gaussians(to_renderable(gt_start_seq_raw), H, W, cfg["alpha_val"], cfg["threshold"])
        end_canvas_gt = render_gaussians(to_renderable(gt_end_seq_raw), H, W, cfg["alpha_val"], cfg["threshold"])
        end_canvas_gen = render_gaussians(to_renderable(final_gen_seq_raw), H, W, cfg["alpha_val"], cfg["threshold"])

        axes[i, 0].imshow(start_canvas.cpu().permute(1, 2, 0).clamp(0, 1)); axes[i, 0].set_title(f"GT (first {start_step} steps)"); axes[i, 0].axis("off")
        axes[i, 1].imshow(end_canvas_gt.cpu().permute(1, 2, 0).clamp(0, 1)); axes[i, 1].set_title(f"GT (first {end_step} steps)"); axes[i, 1].axis("off")
        axes[i, 2].imshow(end_canvas_gen.cpu().permute(1, 2, 0).clamp(0, 1)); axes[i, 2].set_title(f"Generated (to step {end_step})"); axes[i, 2].axis("off")
        
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"epoch{epoch:03d}_续写.png")); plt.close(fig)
    print(f"续写可视化结果已保存.")


def main():
    # ... (main函数保持不变，它是正确的)
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="config.yaml"); args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    outdir = get_unique_output_dir(prefix="mamba_mdn_run"); print(f"\nOutputs in: {outdir}")
    ckpt_dir, viz_dir = os.path.join(outdir, "checkpoints"), os.path.join(outdir, "viz"); os.makedirs(ckpt_dir, exist_ok=True); os.makedirs(viz_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(outdir, "config.yaml"))
    set_seed(cfg["seed"]); dev = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    stats = torch.load(cfg["stats_path"]); input_dim = cfg["model"]["input_dim"]; mins, maxs = stats["mins"][:input_dim], stats["maxs"][:input_dim]; ranges = maxs - mins; ranges[ranges==0] = 1.0
    n_all = len(pd.read_csv(cfg["metadata_csv"])); train_idx, val_idx = split_indices(n_all, 0.9)
    train_set = GaussianSequenceDataset(cfg["metadata_csv"], train_idx, cfg, cfg["stats_path"])
    val_set = GaussianSequenceDataset(cfg["metadata_csv"], val_idx, cfg, cfg["stats_path"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=True, collate_fn=collate_fn)
    model = MambaMDN(**cfg["model"]).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = len(train_loader) * cfg['epochs']
    scheduler = get_cosine_schedule_with_warmup(optim, cfg['scheduler']['warmup_steps'], total_steps)
    grad_clip_value = cfg.get("grad_clip_value", 1.0)
    best_val = float("inf")
    for epoch in range(1, cfg['epochs'] + 1):
        print(f"\n=== Epoch {epoch}/{cfg['epochs']} ===")
        train_one_epoch(model, train_loader, dev, optim, scheduler, grad_clip_value)
        val_loss = evaluate(model, val_loader, dev)
        print(f"Epoch {epoch} Summary: val_loss: {val_loss:.5f} | Best val_loss: {best_val:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict()}, os.path.join(ckpt_dir, "best.pt"))
        if "viz_eval_every" in cfg and epoch % cfg["viz_eval_every"] == 0:
            viz_generation(model, cfg, epoch, dev, outdir, mins, ranges) # viz_dir -> outdir

if __name__ == "__main__":
    main()