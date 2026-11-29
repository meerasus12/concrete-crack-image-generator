"""DDPM with optional input perturbation (DDPM-IP) and respaced ancestral sampling.

Baseline DDPM:   x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) * eps
DDPM-IP:         y_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) * (eps + gamma_t * xi),  xi ~ N(0, I)
Both models regress the same target eps. gamma = 0 gives the baseline exactly.

gamma_t schedules (all have average gamma over t):
    const: gamma_t = gamma                       (Ning et al., 2023)
    inc:   gamma_t = 2 * gamma * (t / T)         (extension: weaker at low noise, stronger at high noise)
    dec:   gamma_t = 2 * gamma * (1 - t / T)     (extension: the opposite)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianDiffusion(nn.Module):
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, gamma=0.0, schedule="const"):
        super().__init__()
        assert schedule in ("const", "inc", "dec"), schedule
        self.T, self.gamma, self.schedule = T, float(gamma), schedule
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        ac = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("sqrt_ac", ac.sqrt().float())
        self.register_buffer("sqrt_1m_ac", (1.0 - ac).sqrt().float())
        self.ac_list = ac.tolist()  # python floats, used in the sampler

    def gamma_t(self, t):
        """Perturbation strength for 0-based step indices t (LongTensor)."""
        if self.schedule == "const":
            return torch.full(t.shape, self.gamma, device=t.device)
        tt = (t.float() + 1.0) / self.T
        return 2 * self.gamma * tt if self.schedule == "inc" else 2 * self.gamma * (1.0 - tt)

    def q_sample(self, x0, t, eps):
        a = self.sqrt_ac[t].view(-1, 1, 1, 1)
        s = self.sqrt_1m_ac[t].view(-1, 1, 1, 1)
        return a * x0 + s * eps

    def training_loss(self, model, x0):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        eps = torch.randn_like(x0)
        xi = torch.randn_like(x0)  # always drawn, so random streams match across runs
        g = self.gamma_t(t).view(-1, 1, 1, 1)
        a = self.sqrt_ac[t].view(-1, 1, 1, 1)
        s = self.sqrt_1m_ac[t].view(-1, 1, 1, 1)
        y = a * x0 + s * (eps + g * xi)  # gamma = 0 -> plain x_t
        pred = model(y, t)
        return F.mse_loss(pred.float(), eps)

    @torch.no_grad()
    def sample(self, model, n, steps=None, img_size=64, device="cpu", track_eps=False, amp=True):
        """Ancestral DDPM sampling on `steps` evenly spaced timesteps (respaced chain).

        Returns (images in [-1, 1], stats). If track_eps is set, stats maps each visited step t to the
        mean squared value of the predicted noise on the generated input x_hat_t (used for the
        exposure-bias diagnostic).
        """
        device = torch.device(device)
        steps = steps or self.T
        ts = sorted(set(torch.linspace(0, self.T - 1, steps).round().long().tolist()))
        ac = self.ac_list
        x = torch.randn(n, 3, img_size, img_size, device=device)
        stats = {}
        use_amp = amp and device.type == "cuda"
        for i in reversed(range(len(ts))):
            t = ts[i]
            ab_t = ac[t]
            ab_prev = ac[ts[i - 1]] if i > 0 else 1.0
            alpha = ab_t / ab_prev
            beta = 1.0 - alpha
            tb = torch.full((n,), t, device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                eps = model(x, tb)
            eps = eps.float()
            if track_eps:
                stats[t] = eps.pow(2).mean().item()
            x0 = ((x - math.sqrt(1.0 - ab_t) * eps) / math.sqrt(ab_t)).clamp(-1, 1)
            coef0 = math.sqrt(ab_prev) * beta / (1.0 - ab_t)
            coeft = math.sqrt(alpha) * (1.0 - ab_prev) / (1.0 - ab_t)
            mean = coef0 * x0 + coeft * x
            if i > 0:
                var = beta * (1.0 - ab_prev) / (1.0 - ab_t)
                x = mean + math.sqrt(var) * torch.randn_like(x)
            else:
                x = mean
        return x.clamp(-1, 1), stats
