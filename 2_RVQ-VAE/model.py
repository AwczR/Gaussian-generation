# model.py
import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_codebooks: int,
        codebook_size: int,
        beta: float = 0.25,
        ema: bool = False,
        ema_decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.dim = dim
        self.L = num_codebooks
        self.K = codebook_size
        self.beta = beta
        self.ema = ema
        self.eps = eps

        self.embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(self.K, dim) / math.sqrt(dim)) for _ in range(self.L)]
        )

        if self.ema:
            self.register_buffer("ema_cluster_size", torch.zeros(self.L, self.K))
            self.register_buffer("ema_embed", torch.zeros(self.L, self.K, dim))
            for l in range(self.L):
                with torch.no_grad():
                    self.ema_embed[l].copy_(self.embeddings[l].data)
            self.ema_decay = ema_decay

    @torch.no_grad()
    def _ema_update(self, level: int, enc: torch.Tensor, codes: torch.Tensor):
        one_hot = F.one_hot(codes, num_classes=self.K).type_as(enc)  # (N,K)
        cluster_size = one_hot.sum(0)                                # (K,)
        embed_sum = one_hot.transpose(0, 1) @ enc                    # (K,D)
        self.ema_cluster_size[level].mul_(self.ema_decay).add_(cluster_size, alpha=1 - self.ema_decay)
        self.ema_embed[level].mul_(self.ema_decay).add_(embed_sum, alpha=1 - self.ema_decay)
        n = self.ema_cluster_size[level].sum()
        cluster_size = (self.ema_cluster_size[level] + self.eps) / (n + self.K * self.eps) * n
        embed_normalized = self.ema_embed[level] / cluster_size.unsqueeze(1)
        self.embeddings[level].data.copy_(embed_normalized)

    def forward(self, z_e: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, T, D = z_e.shape
        if mask is None:
            mask = z_e.new_ones(B, T)

        flat_mask = mask.reshape(-1)
        residual = z_e.clone()
        z_q_sum = torch.zeros_like(z_e)
        all_indices = []
        vq_loss = z_e.new_zeros([])

        for l in range(self.L):
            codebook = self.embeddings[l]  # (K,D)
            flat_res = residual.reshape(-1, D)
            x2 = (flat_res ** 2).sum(dim=1, keepdim=True)
            e2 = (codebook ** 2).sum(dim=1)
            xe = flat_res @ codebook.t()
            dist = x2 + e2.unsqueeze(0) - 2 * xe
            dist = dist.masked_fill((flat_mask <= 0.0).unsqueeze(1), 0.0)

            codes = dist.argmin(dim=1)
            all_indices.append(codes.view(B, T))

            q = F.embedding(codes, codebook).view(B, T, D)

            vq_loss = vq_loss + F.mse_loss(q.detach(), residual, reduction="none").mul(mask.unsqueeze(-1)).mean()
            vq_loss = vq_loss + self.beta * F.mse_loss(q, residual.detach(), reduction="none").mul(mask.unsqueeze(-1)).mean()

            z_q_sum = z_q_sum + q
            residual = z_e - z_q_sum

            if self.training and self.ema:
                self._ema_update(l, flat_res, codes)

            z_q_sum = z_e + (z_q_sum - z_e).detach()

        codes = torch.stack(all_indices, dim=-1)  # (B,T,L)
        return {"z_q": z_q_sum, "codes": codes, "vq_loss": vq_loss}


class SeqEncoder(nn.Module):
    def __init__(self, d_in: int, d_model: int, n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        layers = [nn.Linear(d_in, d_model), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


class SeqDecoder(nn.Module):
    def __init__(self, d_model: int, d_out: int, n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        layers = []
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)]
        layers += [nn.Linear(d_model, d_out)]
        self.net = nn.Sequential(*layers)
    def forward(self, z_q): return self.net(z_q)


class RVQVAE(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_latent: int,
        num_codebooks: int,
        codebook_size: int,
        recon_loss: str = "l2",
        vq_beta: float = 0.25,
        ema: bool = False,
        ema_decay: float = 0.99,
        n_layers_enc: int = 4,
        n_layers_dec: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = SeqEncoder(d_in, d_latent, n_layers_enc, dropout)
        self.latent_to_model = nn.Linear(d_latent, d_model) if d_latent != d_model else nn.Identity()
        self.decoder = SeqDecoder(d_model, d_in, n_layers_dec, dropout)
        self.quantizer = ResidualVectorQuantizer(d_model, num_codebooks, codebook_size, vq_beta, ema, ema_decay)
        assert recon_loss in ["l1", "l2"]
        self.recon_loss_type = recon_loss

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        z_e = self.latent_to_model(self.encoder(x))
        q_out = self.quantizer(z_e, mask)
        x_hat = self.decoder(q_out["z_q"])
        if self.recon_loss_type == "l1":
            recon = torch.abs(x_hat - x)
        else:
            recon = (x_hat - x) ** 2
        if mask is not None:
            recon = recon.mul(mask.unsqueeze(-1))
        recon_loss = recon.mean()
        loss = recon_loss + q_out["vq_loss"]
        return {"loss": loss, "recon_loss": recon_loss, "vq_loss": q_out["vq_loss"], "x_hat": x_hat, "codes": q_out["codes"]}

    @torch.no_grad()
    def encode(self, x, mask=None): return self.quantizer(self.latent_to_model(self.encoder(x)), mask)["codes"]

    @torch.no_grad()
    def decode_from_codes(self, codes: torch.Tensor) -> torch.Tensor:
        B, T, L = codes.shape
        z_q_sum = torch.zeros(B, T, self.quantizer.dim, device=codes.device)
        for l in range(L):
            emb = self.quantizer.embeddings[l]
            z_q_sum = z_q_sum + F.embedding(codes[..., l], emb)
        return self.decoder(z_q_sum)