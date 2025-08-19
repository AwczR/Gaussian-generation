# build_token_sequences.py
import argparse, json, math, numpy as np, pandas as pd

def count_per_file(json_path):
    with open(json_path, "r") as f: data = json.load(f)
    return len(data)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--labels_npy", required=True)   # 如 k512_labels.npy
    ap.add_argument("--K", type=int, required=True)  # 词表大小(如 512)
    ap.add_argument("--out_npz", default="tokens.npz")
    ap.add_argument("--train_ratio", type=float, default=0.9)
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata_csv)
    paths = meta["abs_path"].tolist()

    labels = np.load(args.labels_npy).astype(np.int64)  # [N_all]
    # 计算每个文件的高斯元数量，依次切 labels
    lens = [count_per_file(p) for p in paths]
    assert sum(lens) == labels.shape[0], "labels 与 JSON 逐文件计数不匹配"

    BOS, EOS, PAD = args.K, args.K+1, args.K+2
    vocab = args.K + 3

    seqs = []
    offset = 0
    for n in lens:
        if n == 0: 
            seqs.append(np.array([BOS, EOS], dtype=np.int64)); continue
        s = labels[offset:offset+n]
        offset += n
        seq = np.concatenate([[BOS], s, [EOS]]).astype(np.int64)
        seqs.append(seq)

    # 划分 train/val，保存为扁平化数组 + 索引
    idx = np.arange(len(seqs))
    rng = np.random.default_rng(42)
    rng.shuffle(idx)
    ntr = int(len(seqs) * args.train_ratio)
    tr_idx, va_idx = idx[:ntr], idx[ntr:]

    def pack(subidx):
        lengths = [len(seqs[i]) for i in subidx]
        starts = np.cumsum([0] + lengths[:-1]).astype(np.int64)
        flat = np.concatenate([seqs[i] for i in subidx]).astype(np.int64)
        return flat, starts, np.array(lengths, dtype=np.int64)

    tr_flat, tr_starts, tr_lens = pack(tr_idx)
    va_flat, va_starts, va_lens = pack(va_idx)

    np.savez_compressed(
        args.out_npz,
        vocab=np.int64(vocab), K=np.int64(args.K),
        BOS=np.int64(BOS), EOS=np.int64(EOS), PAD=np.int64(PAD),
        train_flat=tr_flat, train_starts=tr_starts, train_lens=tr_lens,
        val_flat=va_flat,   val_starts=va_starts,   val_lens=va_lens
    )
    print(f"saved {args.out_npz} | vocab={vocab} | train seqs={len(tr_lens)} | val seqs={len(va_lens)}")

if __name__ == "__main__":
    main()