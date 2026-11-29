"""A small U-Net noise predictor for 32x32 or 64x64 images (about 6.5M parameters at base_ch=64)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    """Single-head self-attention over spatial positions."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)  # each (b, c, hw)
        q, k, v = (z.transpose(1, 2)[:, None] for z in (q, k, v))  # (b, 1, hw, c)
        out = F.scaled_dot_product_attention(q, k, v)[:, 0]  # (b, hw, c)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, base=64, mults=(1, 2, 2), n_res=2, attn_res=(16,), img_size=64, dropout=0.1):
        super().__init__()
        self.base = base
        tdim = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)

        self.downs = nn.ModuleList()
        chans, ch, res = [base], base, img_size
        for i, m in enumerate(mults):
            for _ in range(n_res):
                blk = [ResBlock(ch, base * m, tdim, dropout)]
                ch = base * m
                if res in attn_res:
                    blk.append(Attention(ch))
                self.downs.append(nn.ModuleList(blk))
                chans.append(ch)
            if i != len(mults) - 1:
                self.downs.append(Downsample(ch))
                chans.append(ch)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(ch, ch, tdim, dropout), Attention(ch), ResBlock(ch, ch, tdim, dropout)])

        self.ups = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for j in range(n_res + 1):
                blk = [ResBlock(ch + chans.pop(), base * m, tdim, dropout)]
                ch = base * m
                if res in attn_res:
                    blk.append(Attention(ch))
                if i != 0 and j == n_res:
                    blk.append(Upsample(ch))
                    res *= 2
                self.ups.append(nn.ModuleList(blk))

        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base))
        h = self.inc(x)
        hs = [h]
        for layer in self.downs:
            if isinstance(layer, Downsample):
                h = layer(h)
            else:
                h = layer[0](h, temb)
                for extra in layer[1:]:
                    h = extra(h)
            hs.append(h)
        h = self.mid[0](h, temb)
        h = self.mid[1](h)
        h = self.mid[2](h, temb)
        for layer in self.ups:
            h = torch.cat([h, hs.pop()], dim=1)
            h = layer[0](h, temb)
            for extra in layer[1:]:
                h = extra(h)
        return self.out(h)


def build_model(img_size=64, base_ch=64):
    return UNet(base=base_ch, img_size=img_size)
