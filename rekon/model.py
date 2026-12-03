"""
model.py - TSS-ConvNet adapted to 3D EIT (after Ameen, Sack, Pöschel 2024, Physiol. Meas. 45 045006).

Paper (2D, 16 electrodes): 208 voltages as a 16 x 13 field -> 3x3 conv stem -> 7 TSS layers -> deconv -> 64 x 64 image.
Here (3D, 64 electrodes):  64 x 64 voltage matrix (excitation x measurement)
    stem       3 x Conv3x3 (2D), last with stride 2                    64 x 64 -> 32 x 32
    TSS stack  layers with three exchanging paths, first halves        32 -> 16 x 16
                 spatial    : Conv3x3 -> Conv1x1                      (local)
                 spectral   : FFT -> Conv1x1 on (Re, Im) -> iFFT -> Conv1x1   (global receptive field)
                 truncated  : like spectral, but only the strongest r-fraction of modes per map is kept
               exchange (paper Eq. 4-6): spatial <- spatial + trunc, spectral <- spectral + trunc,
                                         trunc <- spatial + spectral
    lift       Conv stride 2 (8 x 8) + Linear -> latent 3D volume C x 4 x 4 x 4   (the measurement index space
               is not geometric, so the 2D -> 3D map is a learned global map - the "bottleneck")
    decoder    3 x (ConvTranspose3d x2 + Conv3d)  -> 1 x 32 x 32 x 32, sigmoid -> gas fraction

Deviations from the paper (on purpose):
  - spectral paths mix (Re, Im) like the Fast Fourier Convolution (Chi et al. 2020, the paper's model)
    instead of separate amplitude / phase convolutions (ReLU on a phase is not meaningful)
  - much narrower channels (CPU training); widths are arguments
  - output = gas fraction in [0, 1] (sigmoid), not a per-sample normalised image, so void fraction
    and bubble volume can be read off directly
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def bn_relu(c, dim=2):
    return nn.Sequential(nn.BatchNorm2d(c) if dim == 2 else nn.BatchNorm3d(c), nn.ReLU(inplace=True))


class Rescale(nn.Module):
    """Scaling unit at the start of each path: AvgPool (s<1), Deconv (s>1), 1x1 conv (s=1)."""

    def __init__(self, cin, cout, scale):
        super().__init__()
        if scale < 1:
            k = int(round(1 / scale))
            self.op = nn.Sequential(nn.AvgPool2d(k), nn.Conv2d(cin, cout, 1, bias=False))
        elif scale > 1:
            k = int(round(scale))
            self.op = nn.ConvTranspose2d(cin, cout, k, stride=k, bias=False)
        else:
            self.op = nn.Conv2d(cin, cout, 1, bias=False)
        self.act = bn_relu(cout)

    def forward(self, x):
        return self.act(self.op(x))


class SpectralPath(nn.Module):
    """FFT -> 1x1 conv on stacked (Re, Im) -> BN, ReLU -> iFFT -> 1x1 conv. keep < 1: truncation."""

    def __init__(self, c, keep=1.0):
        super().__init__()
        self.keep = keep
        self.freq = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 1, bias=False), bn_relu(2 * c))
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        X = torch.fft.rfft2(x.float(), norm="ortho")                     # (B, C, H, W//2+1)
        if self.keep < 1.0:
            mag = X.abs().flatten(2)
            k = max(1, int(round(self.keep * mag.shape[-1])))
            thr = mag.topk(k, dim=-1).values[..., -1:]                    # k-th largest per map
            X = X * (X.abs() >= thr.unsqueeze(-1)).to(X.dtype)
        y = self.freq(torch.cat([X.real, X.imag], dim=1))
        re, im = y.chunk(2, dim=1)
        x = torch.fft.irfft2(torch.complex(re, im), s=(H, W), norm="ortho")
        return self.out(x)


class TSSLayer(nn.Module):
    def __init__(self, cin, cout, scale=1.0, keep=1.0):
        super().__init__()
        self.r_s, self.r_f, self.r_t = (Rescale(cin, cout, scale) for _ in range(3))
        self.spatial = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), bn_relu(cout),
                                     nn.Conv2d(cout, cout, 1))
        self.spectral = SpectralPath(cout, 1.0)
        self.trunc = SpectralPath(cout, keep)
        self.norm = nn.ModuleList(bn_relu(cout) for _ in range(3))

    def forward(self, xs):
        s_in, f_in, t_in = xs
        s = self.spatial(self.r_s(s_in))
        f = self.spectral(self.r_f(f_in))
        t = self.trunc(self.r_t(t_in))
        return (self.norm[0](s + t), self.norm[1](f + t), self.norm[2](s + f))


class TSSConvNet3D(nn.Module):
    def __init__(self, in_hw=(64, 64), out_shape=(32, 32, 32),
                 stem=(16, 32, 48),
                 tss=((48, 0.5, 1.0), (96, 1, 0.9), (48, 1, 0.9), (96, 1, 0.9), (48, 1, 1.0)),
                 lift_ch=32, latent_ch=32, dec=(48, 24, 12)):
        super().__init__()
        layers, c = [], 1
        for i, w in enumerate(stem):                 # last stem conv has stride 2: 64x64 -> 32x32
            st = 2 if i == len(stem) - 1 else 1
            layers += [nn.Conv2d(c, w, 3, stride=st, padding=1, bias=False), bn_relu(w)]
            c = w
        self.stem = nn.Sequential(*layers)
        self.tss = nn.ModuleList()
        h, w_ = in_hw[0] // 2, in_hw[1] // 2
        for cout, scale, keep in tss:
            self.tss.append(TSSLayer(c, cout, scale, keep))
            c = cout
            h, w_ = int(h * scale), int(w_ * scale)
        self.fuse = nn.Sequential(nn.Conv2d(3 * c, lift_ch, 3, stride=2, padding=1, bias=False), bn_relu(lift_ch))
        h, w_ = (h + 1) // 2, (w_ + 1) // 2
        n_up = len(dec)
        self.lat_shape = (latent_ch,) + tuple(s // 2 ** n_up for s in out_shape)
        n_lat = latent_ch * self.lat_shape[1] * self.lat_shape[2] * self.lat_shape[3]
        self.lift = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(lift_ch * h * w_, n_lat), nn.ReLU(inplace=True))
        blocks, c = [], latent_ch
        for w in dec:
            blocks += [nn.ConvTranspose3d(c, w, 2, stride=2, bias=False), bn_relu(w, 3),
                       nn.Conv3d(w, w, 3, padding=1, bias=False), bn_relu(w, 3)]
            c = w
        blocks += [nn.Conv3d(c, 1, 1)]
        nn.init.constant_(blocks[-1].bias, -4.0)       # start near "no gas" (sigmoid(-4) = 0.018)
        self.decoder = nn.Sequential(*blocks)

    def forward(self, x):
        """x: (B, 64, 64) normalised difference voltages -> (B, D, H, W) gas fraction."""
        x = self.stem(x.unsqueeze(1))
        xs = (x, x, x)
        for layer in self.tss:
            xs = layer(xs)
        z = self.lift(self.fuse(torch.cat(xs, dim=1)))
        z = z.view(-1, *self.lat_shape)
        return torch.sigmoid(self.decoder(z)).squeeze(1)


class ConvNet3D(nn.Module):
    """Plain CNN baseline (paper's 'ConvNet'): conv + maxpool encoder, same lift/decoder."""

    def __init__(self, out_shape=(32, 32, 32), enc=(16, 32, 64, 64), lift_ch=32, latent_ch=32, dec=(48, 24, 12)):
        super().__init__()
        layers, c = [], 1
        for w in enc:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), bn_relu(w), nn.MaxPool2d(2)]
            c = w
        layers += [nn.Conv2d(c, lift_ch, 1), bn_relu(lift_ch)]
        self.enc = nn.Sequential(*layers)
        n_up = len(dec)
        self.lat_shape = (latent_ch,) + tuple(s // 2 ** n_up for s in out_shape)
        n_lat = latent_ch * self.lat_shape[1] * self.lat_shape[2] * self.lat_shape[3]
        hw = 64 // 2 ** len(enc)
        self.lift = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(lift_ch * hw * hw, n_lat), nn.ReLU(inplace=True))
        blocks, c = [], latent_ch
        for w in dec:
            blocks += [nn.ConvTranspose3d(c, w, 2, stride=2, bias=False), bn_relu(w, 3),
                       nn.Conv3d(w, w, 3, padding=1, bias=False), bn_relu(w, 3)]
            c = w
        blocks += [nn.Conv3d(c, 1, 1)]
        nn.init.constant_(blocks[-1].bias, -4.0)       # start near "no gas" (sigmoid(-4) = 0.018)
        self.decoder = nn.Sequential(*blocks)

    def forward(self, x):
        z = self.lift(self.enc(x.unsqueeze(1))).view(-1, *self.lat_shape)
        return torch.sigmoid(self.decoder(z)).squeeze(1)


# ----------------------------------------------------------------------------- Fourier Neural Operator
class SpectralConv(nn.Module):
    """FNO kernel integral (Li et al. 2021): rFFT -> keep the lowest `modes` per axis -> complex
    channel mixing -> irFFT. Works for 2D and 3D (len(modes))."""

    def __init__(self, cin, cout, modes):
        super().__init__()
        self.modes, self.d = tuple(modes), len(modes)
        n_corner = 2 ** (self.d - 1)            # +/- frequencies on all but the last (rfft) axis
        scale = 1 / (cin * cout)
        self.w = nn.Parameter(scale * torch.randn(n_corner, cin, cout, *self.modes, 2))

    def forward(self, x):
        dims = tuple(range(-self.d, 0))
        X = torch.fft.rfftn(x, dim=dims, norm="ortho")
        out = torch.zeros(x.shape[0], self.w.shape[2], *X.shape[2:], dtype=X.dtype, device=x.device)
        w = torch.view_as_complex(self.w)
        m = self.modes
        B, ci, co = x.shape[0], w.shape[1], w.shape[2]
        for c in range(w.shape[0]):
            sl = [slice(-m[a], None) if (c >> a) & 1 else slice(0, m[a]) for a in range(self.d - 1)]
            idx = (slice(None), slice(None), *sl, slice(0, m[-1]))
            xin = X[idx].reshape(B, ci, -1).permute(2, 0, 1)                 # (modes, B, cin)
            y = torch.bmm(xin, w[c].reshape(ci, co, -1).permute(2, 0, 1))    # (modes, B, cout)
            out[idx] = y.permute(1, 2, 0).reshape(B, co, *m)
        return torch.fft.irfftn(out, s=x.shape[-self.d:], dim=dims, norm="ortho")


class FNOBlock(nn.Module):
    def __init__(self, c, modes, act=True):
        super().__init__()
        conv = nn.Conv2d if len(modes) == 2 else nn.Conv3d
        self.spec, self.skip, self.act = SpectralConv(c, c, modes), conv(c, c, 1), act

    def forward(self, x):
        y = self.spec(x) + self.skip(x)
        return F.gelu(y) if self.act else y


def _coords(shape, B, device):
    ax = [torch.linspace(-1, 1, n, device=device) for n in shape]
    g = torch.stack(torch.meshgrid(*ax, indexing="ij"))
    return g.unsqueeze(0).expand(B, *g.shape)


class FNO3D(nn.Module):
    """Neural operator for 3D EIT.
    measurement space (64 x 64, excitation x electrode): lift (+ coords) -> 4 FNO-2D blocks
    learned measurement -> volume map: avgpool 4 x 4 + Linear -> latent C x 8 x 8 x 8 (as the TSS lift)
    volume space: trilinear upsampling to the output grid (+ z,y,x coords) -> 4 FNO-3D blocks -> MLP -> sigmoid
    The FNO-3D part is resolution independent (spectral weights on the lowest modes only)."""

    def __init__(self, out_shape=(32, 32, 32), w2=32, modes2=(16, 16), n2=4, lat=(8, 8), pool=4, w3=16,
                 modes3=(6, 6, 6), n3=4):
        super().__init__()
        self.out_shape = tuple(out_shape)
        self.lift2 = nn.Conv2d(3, w2, 1)
        self.enc = nn.Sequential(*[FNOBlock(w2, modes2, act=i < n2 - 1) for i in range(n2)])
        c_lat, s_lat = lat
        self.lat_shape = (c_lat, s_lat, s_lat, s_lat)
        self.to3d = nn.Sequential(nn.AdaptiveAvgPool2d(pool), nn.Flatten(), nn.Dropout(0.1),
                                  nn.Linear(w2 * pool * pool, c_lat * s_lat ** 3), nn.GELU())
        self.lift3 = nn.Conv3d(c_lat + 3, w3, 1)
        self.dec = nn.Sequential(*[FNOBlock(w3, modes3, act=i < n3 - 1) for i in range(n3)])
        self.head = nn.Sequential(nn.Conv3d(w3, 32, 1), nn.GELU(), nn.Conv3d(32, 1, 1))
        nn.init.constant_(self.head[-1].bias, -4.0)

    def forward(self, x):
        B = x.shape[0]
        x = torch.cat([x.unsqueeze(1), _coords(x.shape[-2:], B, x.device)], 1)
        z = self.to3d(self.enc(self.lift2(x))).view(B, *self.lat_shape)
        z = F.interpolate(z, size=self.out_shape, mode="trilinear", align_corners=False)
        z = self.lift3(torch.cat([z, _coords(self.out_shape, B, x.device)], 1))
        return torch.sigmoid(self.head(self.dec(z))).squeeze(1)


# ----------------------------------------------------------------------------- U-Net post-processing
class UNet3D(nn.Module):
    """Post-processing network (FBPConvNet idea, Jin et al. 2017; for EIT Hamilton & Hauptmann 2018):
    input = linear one-step Tikhonov reconstruction (-ds/sigma_w, scaled) on the voxel grid + radius channel,
    output = gas fraction. 3 levels; the scaled input is added before the sigmoid (residual learning)."""
    input_kind = "recon"

    def __init__(self, out_shape=(32, 32, 32), base=16, levels=3):
        super().__init__()

        def block(ci, co):
            return nn.Sequential(nn.Conv3d(ci, co, 3, padding=1, bias=False), bn_relu(co, 3),
                                 nn.Conv3d(co, co, 3, padding=1, bias=False), bn_relu(co, 3))
        ch = [base * 2 ** i for i in range(levels + 1)]
        self.down = nn.ModuleList([block(2, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(levels)])
        self.up = nn.ModuleList(nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(levels)))
        self.dec = nn.ModuleList(block(2 * ch[i], ch[i]) for i in reversed(range(levels)))
        self.head = nn.Conv3d(ch[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.0)
        self.in_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        """x: (B, D, H, W) scaled linear reconstruction (gas positive)."""
        z = _coords(x.shape[-3:], x.shape[0], x.device)
        r = torch.hypot(z[:, 1], z[:, 2]).unsqueeze(1)          # radial position: wall vs. centre sensitivity
        h, skips = torch.cat([x.unsqueeze(1), r], 1), []
        for i, d in enumerate(self.down):
            h = d(h if i == 0 else F.max_pool3d(h, 2))
            skips.append(h)
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            h = dec(torch.cat([up(h), s], 1))
        return torch.sigmoid(self.head(h) + self.in_gain * x.unsqueeze(1)).squeeze(1)


MODELS = {"tss": TSSConvNet3D, "convnet": ConvNet3D, "fno": FNO3D, "unet": UNet3D}


def build_model(name, **kw):
    return MODELS[name](**kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
