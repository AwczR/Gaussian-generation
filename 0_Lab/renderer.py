# renderer.py
import torch


def render_gaussians(gaussians, H, W, alpha_val=0.5, threshold=1 / 255):
    """
    gaussians: Tensor[K, 9] — (μx, μy, σx, σy, sinθ, cosθ, amp_r, amp_g, amp_b)
    return:    Tensor[3, H, W] — 值域 0–1
    """
    device = gaussians.device
    canvas = torch.zeros(3, H, W, device=device)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij",
    )  # (H,W)

    for g in gaussians:
        mu_x, mu_y, sig_x, sig_y, sin_t, cos_t, ar, ag, ab = g
        if sig_x <= 0 or sig_y <= 0:
            break

        dx = xx - mu_x
        dy = yy - mu_y
        x_r = dx * cos_t + dy * sin_t
        y_r = -dx * sin_t + dy * cos_t
        exp_term = -0.5 * ((x_r / sig_x) ** 2 + (y_r / sig_y) ** 2)
        g_val = torch.exp(exp_term)
        alpha = g_val * alpha_val
        mask = alpha > threshold
        if mask.sum() == 0:
            continue

        a = alpha[mask].unsqueeze(0)  # (1,M)
        color = torch.tensor([ar, ag, ab], device=device).unsqueeze(1)  # (3,1)
        canvas[:, mask] = canvas[:, mask] * (1 - a) + a * color

    return canvas.clamp(0, 1)