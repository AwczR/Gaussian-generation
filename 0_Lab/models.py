#
# 文件: models.py (Mamba + MDN 架构，最终稳定版)
#
import torch
import torch.nn as nn
from torch.distributions import Normal
from mamba_ssm import Mamba

class MambaMDN(nn.Module):
    def __init__(self, 
                 input_dim=8, 
                 hidden_dim=128, 
                 state_dim=64, 
                 n_layers=6, 
                 n_gaussians=5):
        super().__init__()
        self.input_dim, self.hidden_dim, self.n_gaussians = input_dim, hidden_dim, n_gaussians
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        # [FIX 1] 在Mamba层之间加入LayerNorm和残差连接，增强稳定性
        self.mamba_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.mamba_layers.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    Mamba(d_model=hidden_dim, d_state=state_dim, d_conv=4, expand=2)
                )
            )
        
        output_head_dim = n_gaussians + (n_gaussians * input_dim) * 2
        self.output_projection = nn.Linear(hidden_dim, output_head_dim)
        self.softplus = nn.Softplus()

    def forward(self, seq):
        x = self.input_projection(seq)
        
        for mamba_block in self.mamba_layers:
            # [FIX 1] 使用残差连接
            x = mamba_block(x) + x

        last_step_hidden = x[:, -1, :]
        mdn_params = self.output_projection(last_step_hidden)
        
        pi_logits = mdn_params[:, :self.n_gaussians]
        mu = mdn_params[:, self.n_gaussians : self.n_gaussians * (1 + self.input_dim)]
        mu = mu.view(-1, self.n_gaussians, self.input_dim)
        
        sigma_raw = mdn_params[:, self.n_gaussians * (1 + self.input_dim):]
        # [FIX 2] 限制sigma的最小值，防止分布过于尖锐
        sigma = self.softplus(sigma_raw) + 1e-4 
        sigma = sigma.view(-1, self.n_gaussians, self.input_dim)

        return pi_logits, mu, sigma

def mdn_loss_fn(pi_logits, mu, sigma, target):
    target = target.unsqueeze(1).expand_as(mu)
    normal_dist = Normal(mu, sigma)
    log_probs = normal_dist.log_prob(target).sum(dim=-1)
    pi_log_softmax = torch.log_softmax(pi_logits, dim=-1)
    log_likelihood = torch.logsumexp(pi_log_softmax + log_probs, dim=-1)
    return -log_likelihood.mean()