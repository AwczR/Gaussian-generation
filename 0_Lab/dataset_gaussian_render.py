#
# 文件: dataset_gaussian_render.py (为Mamba+MDN准备数据)
#
import json
import math
import random
import torch
import pandas as pd
from torch.utils.data import Dataset

class GaussianSequenceDataset(Dataset):
    """为Mamba+MDN准备高斯序列数据，并进行Min-Max归一化"""

    def __init__(self, meta_csv, indices, cfg, stats_path):
        self.df = pd.read_csv(meta_csv).iloc[indices].reset_index(drop=True)
        self.max_len = cfg["max_gaussians"]
        self.input_dim = cfg["model"]["input_dim"]
        
        # 加载用于Min-Max归一化的统计数据 (min和max)
        stats = torch.load(stats_path)
        self.mins = stats["mins"][:self.input_dim]
        self.maxs = stats["maxs"][:self.input_dim]
        self.ranges = self.maxs - self.mins
        self.ranges[self.ranges == 0] = 1.0 # 防止除以零

    def _load_seq(self, abs_path):
        with open(abs_path, "r") as f:
            data = json.load(f)
        seq = []
        for g in data[: self.max_len]:
            theta = g["theta"]
            # 根据input_dim决定加载哪些参数 (8维或9维)
            params = [g["mu_x"], g["mu_y"], g["sigma_x"], g["sigma_y"], math.sin(theta), math.cos(theta), g["amp"][0], g["amp"][1]]
            if self.input_dim == 9:
                params.append(g["amp"][2])
            seq.append(params)
        return torch.tensor(seq, dtype=torch.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        full_seq_raw = self._load_seq(self.df.loc[idx, "abs_path"])
        L = full_seq_raw.size(0)
        
        if L < 2: return None
        
        # Min-Max归一化到 [-1, 1]
        # 公式: 2 * (x - min) / (max - min) - 1
        full_seq_norm = 2 * (full_seq_raw - self.mins) / self.ranges - 1
        
        t = random.randint(1, L - 1)
        
        input_seq = full_seq_norm[:t]
        target = full_seq_norm[t]
        
        return input_seq, target