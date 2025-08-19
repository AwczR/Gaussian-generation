python sample_and_decode.py \
  --tokens_npz tokens_k512.npz \
  --lm_ckpt ./lm_k512/best.pt \
  --centers_npy /openbayes/home/词表实验/kmeans_baseline/k512_centers.npy \
  --out_dir ./samples_k512 \
  --num_samples 16 --max_len 512 --temperature 0.9 --topk 50