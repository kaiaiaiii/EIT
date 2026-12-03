"""
tss.py - TSS-ConvNet for 3D EIT (after Ameen, Sack, Poeschel 2024, Physiol. Meas. 45 045006).

Paper (2D tank, 16 electrodes): 208 voltages arranged as a 16 x 13 field
    3 x Conv3x3 (stem) -> 7 TSS-Conv layers (scaling s = 1, 0.5, 1, 1, 2, 2, 2) -> 3 Deconv -> 64 x 64 image.
TSS-Conv layer (paper Fig. 1, Eq. 4-6): three paths, each starting with a scaling unit
(AvgPool for s < 1, Deconv for s > 1, followed by BN + ReLU):
    spatial    f_sptl : Conv3x3 -> BN, ReLU -> Conv1x1                     local receptive field
    spectral   f_spc  : FFT -> Conv1x1 in frequency space -> BN, ReLU -> iFFT -> Conv1x1
                                                                           global receptive field
    truncated  f_t    : like f_spc, but per feature map only the fraction r of Fourier modes with the
                        largest magnitude is kept (r = 1: no truncation)   global, de-noised
    exchange   X_sptl' = ReLU(BN(f_sptl + f_t)),  X_spc' = ReLU(BN(f_spc + f_t)),  X_t' = ReLU(BN(f_sptl + f_spc))

3D version implemented here:
    input      (B, nE, nM) difference-voltage matrix (rows = excitation channels in pattern order,
               columns = measurements) + a constant mask channel (1 = valid entry). Works for every
               protocol, incl. the 3D patterns; the matrix is zero-padded to a multiple of 4.
    stem       3 x Conv3x3 + BN + ReLU, the last with stride 2                 (nE x nM) / 2
    encoder    2D TSS-Conv layers in MEASUREMENT space (scales 1, 0.5, 1, 1)   (nE x nM) / 4
    lift       Conv3x3 over the concatenated three paths, AdaptiveAvgPool to 8 x 8, Linear ->
               latent volume C x (nz/8) x (ny/8) x (nx/8). The rows/columns of the measurement
               matrix are not spatial coordinates; this learned global map ("bottleneck") replaces
               the paper's Deconv path that maps 16 x 13 -> 64 x 64 in the same 2D space.
    decoder    3D TSS-Conv layers in VOLUME space with s = 2 (like the paper's last three TSS layers),
               3D FFT in the spectral paths -> global receptive field in the volume as well
    head       Conv3d 3x3x3 over the three paths + Conv1x1 -> sigmoid = gas volume fraction in [0, 1]

Spectral convolution mode
    'reim'      1x1 conv on stacked (Re, Im) - as in the Fast Fourier Convolution (Chi et al. 2020) the
                paper builds on; well-behaved (default)
    'ampphase'  separate 1x1 convs on magnitude and phase, each with BN + ReLU, as literally described
                in the paper (Sec. 2.1). Kept for comparison.
"""
import math

import torch
import torch.nn as nn

_CONV = {2: nn.Conv2d, 3: nn.Conv3d}
_DECONV = {2: nn.ConvTranspose2d, 3: nn.ConvTranspose3d}
_POOL = {2: nn.AvgPool2d, 3: nn.AvgPool3d}
_BN = {2: nn.BatchNorm2d, 3: nn.BatchNorm3d}


def bn_relu(c, dim):
    return nn.Sequential(_BN[dim](c), nn.ReLU(inplace=True))


class Rescale(nn.Module):
    """Scaling unit lambda_s (paper Eq. 3): AvgPool (s < 1), Deconv (s > 1), 1x1 conv (s = 1); BN, ReLU."""

    def __init__(self, cin, cout, scale, dim):
        super().__init__()
        if scale < 1:
            k = int(round(1 / scale))
            self.op = nn.Sequential(_POOL[dim](k), _CONV[dim](cin, cout, 1, bias=False))
        elif scale > 1:
            k = int(round(scale))
            self.op = _DECONV[dim](cin, cout, k, stride=k, bias=False)
        else:
            self.op = _CONV[dim](cin, cout, 1, bias=False)
        self.act = bn_relu(cout, dim)

    def forward(self, x):
        return self.act(self.op(x))


class SpectralUnit(nn.Module):
    """FFT -> (truncation) -> 1x1 conv in frequency space -> BN, ReLU -> iFFT -> 1x1 conv."""

    def __init__(self, c, dim, keep=1.0, mode="reim"):
        super().__init__()
        self.dim, self.keep, self.mode = dim, keep, mode
        if mode == "reim":
            self.freq = nn.Sequential(_CONV[dim](2 * c, 2 * c, 1, bias=False), bn_relu(2 * c, dim))
        elif mode == "ampphase":
            self.amp = nn.Sequential(_CONV[dim](c, c, 1, bias=False), bn_relu(c, dim))
            self.phase = nn.Sequential(_CONV[dim](c, c, 1, bias=False), bn_relu(c, dim))
        else:
            raise ValueError(mode)
        self.out = _CONV[dim](c, c, 1)

    def truncate(self, X):
        """Keep the round(keep * n_modes) modes of largest magnitude per (sample, channel) map."""
        mag = X.abs().flatten(2)
        k = max(1, int(round(self.keep * mag.shape[-1])))
        thr = mag.topk(k, dim=-1).values[..., -1:]
        keep = (mag >= thr).view_as(X)
        return X * keep

    def forward(self, x):
        dims = tuple(range(-self.dim, 0))
        size = x.shape[-self.dim:]
        X = torch.fft.rfftn(x.float(), dim=dims, norm="ortho")
        if self.keep < 1.0:
            X = self.truncate(X)
        if self.mode == "reim":
            re, im = self.freq(torch.cat([X.real, X.imag], dim=1)).chunk(2, dim=1)
            X = torch.complex(re, im)
        else:
            X = torch.polar(self.amp(X.abs()), self.phase(X.angle()))
        return self.out(torch.fft.irfftn(X, s=size, dim=dims, norm="ortho"))


class TSSLayer(nn.Module):
    """One TSS-Conv layer, dimension 2 (measurement space) or 3 (volume)."""

    def __init__(self, cin, cout, scale=1.0, keep=1.0, dim=2, mode="reim"):
        super().__init__()
        self.r_s, self.r_f, self.r_t = (Rescale(cin, cout, scale, dim) for _ in range(3))
        self.spatial = nn.Sequential(_CONV[dim](cout, cout, 3, padding=1, bias=False), bn_relu(cout, dim),
                                     _CONV[dim](cout, cout, 1))
        self.spectral = SpectralUnit(cout, dim, 1.0, mode)
        self.trunc = SpectralUnit(cout, dim, keep, mode)
        self.norm = nn.ModuleList(bn_relu(cout, dim) for _ in range(3))

    def forward(self, xs):
        s_in, f_in, t_in = xs
        s = self.spatial(self.r_s(s_in))
        f = self.spectral(self.r_f(f_in))
        t = self.trunc(self.r_t(t_in))
        return self.norm[0](s + t), self.norm[1](f + t), self.norm[2](s + f)      # Eq. 4, 5, 6


class TSSConvNet3D(nn.Module):
    """Difference voltages (B, nE, nM) -> gas volume fraction (B, nz, ny, nx).

    in_shape   (nE, nM) of the protocol           mask       (nE, nM) valid entries (tensor/array)
    out_shape  (nz, ny, nx), divisible by 2^len(dec)
    enc / dec  tuples (channels, keep ratio r, scale s) of the 2D / 3D TSS layers
    """

    def __init__(self, in_shape, out_shape=(32, 32, 32), mask=None, inside=None,
                 stem=(32, 32, 64),
                 enc=((64, 0.9, 1), (128, 1.0, 0.5), (64, 1.0, 1), (128, 0.9, 1)),
                 lift_ch=32, lift_hw=8, latent_ch=32,
                 dec=((48, 0.9, 2), (32, 0.9, 2), (16, 1.0, 2)),
                 mode="reim", dropout=0.1):
        super().__init__()
        self.in_shape, self.out_shape = tuple(in_shape), tuple(out_shape)
        down = 2 * math.prod(int(round(1 / s)) for _, _, s in enc if s < 1)
        self.pad = tuple((-n) % down for n in self.in_shape)                       # rows, cols
        m = torch.ones(self.in_shape) if mask is None else torch.as_tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", m)
        ins = torch.ones(self.out_shape) if inside is None else torch.as_tensor(inside, dtype=torch.float32)
        self.register_buffer("inside", (ins > 0).float())

        layers, c = [], 2
        for i, w in enumerate(stem):
            layers += [nn.Conv2d(c, w, 3, stride=2 if i == len(stem) - 1 else 1, padding=1, bias=False), bn_relu(w, 2)]
            c = w
        self.stem = nn.Sequential(*layers)
        self.enc = nn.ModuleList()
        for w, keep, s in enc:
            self.enc.append(TSSLayer(c, w, s, keep, dim=2, mode=mode))
            c = w
        self.fuse2 = nn.Sequential(nn.Conv2d(3 * c, lift_ch, 3, padding=1, bias=False), bn_relu(lift_ch, 2),
                                   nn.AdaptiveAvgPool2d(lift_hw))
        up = 2 ** sum(1 for _, _, s in dec if s > 1)
        if any(n % up for n in self.out_shape):
            raise ValueError(f"out_shape {self.out_shape} must be divisible by {up}")
        self.lat_shape = (latent_ch,) + tuple(n // up for n in self.out_shape)
        self.lift = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(lift_ch * lift_hw ** 2, math.prod(self.lat_shape)), nn.ReLU(inplace=True))
        self.dec, c = nn.ModuleList(), latent_ch
        for w, keep, s in dec:
            self.dec.append(TSSLayer(c, w, s, keep, dim=3, mode=mode))
            c = w
        self.head = nn.Sequential(nn.Conv3d(3 * c, c, 3, padding=1, bias=False), bn_relu(c, 3), nn.Conv3d(c, 1, 1))
        nn.init.constant_(self.head[-1].bias, -4.0)          # start near "no gas": sigmoid(-4) = 0.018

    def forward(self, x):
        B = x.shape[0]
        x = torch.stack([x * self.mask, self.mask.expand(B, -1, -1)], dim=1)
        x = nn.functional.pad(x, (0, self.pad[1], 0, self.pad[0]))
        x = self.stem(x)
        xs = (x, x, x)
        for layer in self.enc:
            xs = layer(xs)
        z = self.lift(self.fuse2(torch.cat(xs, dim=1))).view(B, *self.lat_shape)
        zs = (z, z, z)
        for layer in self.dec:
            zs = layer(zs)
        y = torch.sigmoid(self.head(torch.cat(zs, dim=1))).squeeze(1)
        return y * self.inside


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
