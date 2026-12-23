"""Conditional U-Net denoiser with EDM preconditioning (Karras et al. 2022), circular padding for the periodic domain."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2, padding_mode="circular")


class Emb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, 4 * dim))

    def forward(self, c_noise):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=c_noise.device) / half)
        x = c_noise[:, None] * freqs[None]
        return self.mlp(torch.cat([x.sin(), x.cos()], 1))


class ResBlock(nn.Module):
    def __init__(self, ci, co, edim, attn=False):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ci), conv(ci, co)
        self.e = nn.Linear(edim, 2 * co)
        self.n2, self.c2 = nn.GroupNorm(8, co), conv(co, co)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
        self.attn = nn.MultiheadAttention(co, 4, batch_first=True) if attn else None
        self.na = nn.GroupNorm(8, co) if attn else None

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        sc, sh = self.e(e)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + sc) + sh))
        h = h + self.skip(x)
        if self.attn is not None:
            b, c, hh, ww = h.shape
            q = self.na(h).flatten(2).transpose(1, 2)
            h = h + self.attn(q, q, q, need_weights=False)[0].transpose(1, 2).reshape(b, c, hh, ww)
        return h


class UNet(nn.Module):
    def __init__(self, cin=6, cout=2, widths=(64, 128, 256, 256), attn=(False, False, True, True)):
        super().__init__()
        edim = widths[0]
        self.emb = Emb(edim)
        self.inp = conv(cin, widths[0])
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = widths[0]
        for i, w in enumerate(widths):
            self.down.append(nn.ModuleList([ResBlock(c, w, 4 * edim, attn[i]), ResBlock(w, w, 4 * edim, attn[i])]))
            c = w
            self.pool.append(nn.AvgPool2d(2) if i < len(widths) - 1 else nn.Identity())
        self.mid = nn.ModuleList([ResBlock(c, c, 4 * edim, True), ResBlock(c, c, 4 * edim, False)])
        self.up = nn.ModuleList()
        for i, w in reversed(list(enumerate(widths))):
            self.up.append(nn.ModuleList([ResBlock(c + w, w, 4 * edim, attn[i]), ResBlock(w, w, 4 * edim, attn[i])]))
            c = w
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), conv(c, cout))
        self.n = len(widths)

    def forward(self, x, cond, c_noise):
        e = self.emb(c_noise)
        h = self.inp(torch.cat([x, cond], 1))
        skips = []
        for i in range(self.n):
            for blk in self.down[i]:
                h = blk(h, e)
            skips.append(h)
            h = self.pool[i](h)
        for blk in self.mid:
            h = blk(h, e)
        for j in range(self.n):
            i = self.n - 1 - j
            if i < self.n - 1:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = torch.cat([h, skips[i]], 1)
            for blk in self.up[j]:
                h = blk(h, e)
        return self.out(h)


class EDM(nn.Module):
    """D(x; sigma, cond) = c_skip x + c_out F(c_in x, cond, c_noise), sigma_data = 1 (targets are standardized)."""

    def __init__(self, net, sigma_data=1.0):
        super().__init__()
        self.net, self.sd = net, sigma_data

    def forward(self, x, sigma, cond):
        s = sigma.view(-1, 1, 1, 1)
        c_skip = self.sd ** 2 / (s ** 2 + self.sd ** 2)
        c_out = s * self.sd / (s ** 2 + self.sd ** 2).sqrt()
        c_in = 1 / (s ** 2 + self.sd ** 2).sqrt()
        return c_skip * x + c_out * self.net(c_in * x, cond, sigma.log() / 4)

    def loss(self, target, cond, p_mean=-1.2, p_std=1.2):
        sigma = (torch.randn(target.shape[0], device=target.device) * p_std + p_mean).exp()
        w = (sigma ** 2 + self.sd ** 2) / (sigma * self.sd) ** 2
        n = torch.randn_like(target) * sigma.view(-1, 1, 1, 1)
        return (w.view(-1, 1, 1, 1) * (self(target + n, sigma, cond) - target) ** 2).mean()

    @torch.no_grad()
    def sample(self, cond, steps, gen, smin=0.002, smax=80.0, rho=7.0):
        """EDM Heun sampler (deterministic ODE), one sample per row of cond; randomness only from the start noise."""
        i = torch.arange(steps, device=cond.device, dtype=torch.float64)
        t = (smax ** (1 / rho) + i / (steps - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        t = torch.cat([t, torch.zeros(1, device=cond.device, dtype=torch.float64)])
        x = torch.randn((cond.shape[0], 2) + cond.shape[2:], device=cond.device, generator=gen) * t[0]
        for k in range(steps):
            tc, tn = t[k].float(), t[k + 1].float()
            d = (x - self(x, tc.expand(x.shape[0]), cond)) / tc
            xn = x + (tn - tc) * d
            if k < steps - 1:
                d2 = (xn - self(xn, tn.expand(x.shape[0]), cond)) / tn
                xn = x + (tn - tc) * 0.5 * (d + d2)
            x = xn
        return x
