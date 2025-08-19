# train_transformer_tokens.py
import argparse, math, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os

class PackedSeqDataset(Dataset):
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
        X[i,:x.size(0)] = x
        Y[i,:y.size(0)] = y
        attn[i,:x.size(0)] = True
    return X, Y, attn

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
        h = self.ln(h)
        return self.out(h)

def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens_npz", required=True)
    ap.add_argument("--out_dir", default="./lm_runs")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    z = np.load(args.tokens_npz)
    vocab, PAD = int(z["vocab"]), int(z["PAD"])
    tr = PackedSeqDataset(z["train_flat"], z["train_starts"], z["train_lens"], max_len=args.max_len)
    va = PackedSeqDataset(z["val_flat"],   z["val_starts"],   z["val_lens"],   max_len=args.max_len)

    train_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                              collate_fn=lambda b: collate(b, PAD))
    val_loader   = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                              collate_fn=lambda b: collate(b, PAD))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = GPT(vocab, args.d_model, args.n_layer, args.n_head, args.dropout, max_len=args.max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    def evaluate():
        model.eval(); total_nll=0; total_tok=0
        with torch.no_grad():
            for X,Y,attn in val_loader:
                X,Y,attn = X.to(device), Y.to(device), attn.to(device)
                logits = model(X, attn)  # [B,T,V]
                loss = loss_fn(logits.view(-1, vocab), Y.view(-1))
                n_tok = attn.sum().item()
                total_nll += loss.item() * n_tok
                total_tok += n_tok
        ppl = math.exp(total_nll / max(1,total_tok))
        return ppl

    best_ppl = 1e9
    for ep in range(1, args.epochs+1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {ep}")
        for X,Y,attn in pbar:
            X,Y,attn = X.to(device), Y.to(device), attn.to(device)
            logits = model(X, attn)
            loss = loss_fn(logits.view(-1, vocab), Y.view(-1))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        val_ppl = evaluate()
        print(f"Epoch {ep} | val PPL={val_ppl:.2f}")
        if val_ppl < best_ppl:
            best_ppl = val_ppl
            os.makedirs(args.out_dir, exist_ok=True)
            torch.save({"model": model.state_dict(), "cfg": vars(args), "vocab": vocab}, f"{args.out_dir}/best.pt")

if __name__ == "__main__":
    run()