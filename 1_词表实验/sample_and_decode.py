import argparse, math, numpy as np, torch, torch.nn as nn, os
from tqdm import trange

class GPT(nn.Module):
    def __init__(self, vocab, d_model=512, n_layer=8, n_head=8, dropout=0.1, max_len=2048):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerDecoderLayer(d_model, n_head, dim_feedforward=4*d_model,
                                           dropout=dropout, activation="gelu", batch_first=True)
        self.dec = nn.TransformerDecoder(layer, num_layers=n_layer)
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab, bias=False)
        self.max_len = max_len
    def forward(self, x, attn_mask):
        B,T = x.size()
        pos = torch.arange(T, device=x.device)
        h = self.tok(x) + self.pos(pos).unsqueeze(0)
        causal = torch.triu(torch.ones(T,T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.dec(h, torch.zeros_like(h), tgt_mask=causal, tgt_key_padding_mask=~attn_mask)
        return self.out(h)

@torch.no_grad()
def topk_sample(logits, k, temperature):
    logits = logits / max(temperature, 1e-6)
    v, ix = torch.topk(logits, k)
    probs = torch.zeros_like(logits).scatter_(0, ix, torch.softmax(v, dim=0))
    return torch.multinomial(probs, 1).item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens_npz", required=True)
    ap.add_argument("--lm_ckpt", required=True)   # ./lm_k512/best.pt
    ap.add_argument("--centers_npy", required=True)  # k512_centers.npy (原始尺度)
    ap.add_argument("--out_dir", default="./samples_k512")
    ap.add_argument("--num_samples", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    z = np.load(args.tokens_npz)
    vocab, BOS, EOS, PAD = int(z["vocab"]), int(z["BOS"]), int(z["EOS"]), int(z["PAD"])

    ck = torch.load(args.lm_ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = GPT(vocab, d_model=cfg["d_model"], n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                dropout=cfg["dropout"], max_len=args.max_len)
    model.load_state_dict(ck["model"])
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()

    centers = np.load(args.centers_npy).astype(np.float32)   # [K, D] 原始尺度
    K, D = centers.shape

    for s in trange(args.num_samples, desc="sampling"):
        seq = [BOS]
        while len(seq) < args.max_len:
            x = torch.tensor(seq, dtype=torch.long, device=dev).unsqueeze(0)
            attn = torch.ones_like(x, dtype=torch.bool)
            logits = model(x, attn)[0, -1]  # [vocab]
            next_id = topk_sample(logits, k=args.topk, temperature=args.temperature)
            seq.append(next_id)
            if next_id == EOS:
                break
        # 去掉 BOS/EOS，只保留词表内 [0..K-1] 的 token
        toks = [t for t in seq[1:] if t < K]
        params = centers[toks] if toks else np.zeros((0, D), np.float32)
        np.save(os.path.join(args.out_dir, f"sample_{s:04d}.npy"), params)
    print(f"saved {args.num_samples} samples to {args.out_dir}")

if __name__ == "__main__":
    main()