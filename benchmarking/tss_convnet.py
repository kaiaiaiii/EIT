"""
TSS-ConvNet für EIT – Nachbau nach Ameen, Sack, Pöschel (2024),
Physiol. Meas. 45 045006, plus eine verbesserte Variante für Zweiphasenströmung.

    variant="orig"  : möglichst nah am Paper (Betrag/Phase-Spektralpfad,
                      16x13-Eingang, Zero-Padding, Normierung pro Sample)
    variant="plus"  : komplexer Spektralpfad (Re/Im + Gewichte pro Mode),
                      relative 16x16-Messanordnung mit zirkulärem Padding,
                      Zusatzausgang Gas-Maske + Void-Anteil

Annahmen, wo das Paper unklar ist (alle als Parameter änderbar):
  * r wird als Anteil der BEHALTENEN Moden gelesen (r_is_keep=True). Nur so
    passt Tabelle 1 (r=1 -> "keine Truncation") zum Text.
  * Wie die drei Pfade nach dem letzten TSS-Layer zusammengeführt werden,
    steht nicht im Text -> hier Summe.
  * Padding (1,2) im dritten Stem-Conv = asymmetrisches Auffüllen der
    13 Spalten auf 16 (links 1, rechts 2), danach normales 3x3-Conv.
  * Ausgabeauflösung: aus Tabelle 1 hochgerechnet 128x128.

Abhängigkeit: torch >= 2.0
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Tabelle 1: (Ausgangskanäle, r, Skalierungsfaktor s)
TABLE1 = [(256, 0.9, 1), (1024, 1.0, 0.5), (64, 1.0, 1), (1024, 1.0, 1),
          (256, 0.9, 2), (256, 0.9, 2), (64, 0.9, 2)]


# --------------------------------------------------------------------------
# Kleine Bausteine
# --------------------------------------------------------------------------
def bn_relu(c):
    return nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(inplace=True))


def conv_bn_relu(c_in, c_out, padding_mode="zeros"):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode=padding_mode),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class PadToSquare(nn.Module):
    """16x13 -> 16x16 (entspricht Padding (1,2) aus dem Paper)."""
    def __init__(self, h, w):
        super().__init__()
        n = max(h, w)
        dh, dw = n - h, n - w
        self.pad = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)

    def forward(self, x):
        return F.pad(x, self.pad)


class ScaleUnit(nn.Module):
    """lambda(X), Gl. 3: s>1 Deconv+BN+ReLU, s<1 AvgPool+BN+ReLU, s=1 Identität."""
    def __init__(self, c, s):
        super().__init__()
        if s > 1:
            k = int(round(s))
            self.op = nn.Sequential(nn.ConvTranspose2d(c, c, k, stride=k), bn_relu(c))
        elif s < 1:
            k = int(round(1 / s))
            self.op = nn.Sequential(nn.AvgPool2d(k), bn_relu(c))
        else:
            self.op = nn.Identity()

    def forward(self, x):
        return self.op(x)


def amplitude_topk_mask(Xf, keep):
    """Behält pro Feature-Map (Sample, Kanal) die Moden mit größter Amplitude.
    Xf: komplex (B,C,H,Wf). keep: Anteil der behaltenen Moden (0..1]."""
    if keep >= 1.0:
        return None
    B, C, H, Wf = Xf.shape
    n = H * Wf
    k = max(1, int(round(keep * n)))
    with torch.no_grad():
        amp = Xf.abs().reshape(B, C, n)
        thr = amp.topk(k, dim=-1).values[..., -1:]
        mask = (amp >= thr).reshape(B, C, H, Wf).to(amp.dtype)
    return mask


def safe_angle(Xf, eps=1e-8):
    """Phase ohne NaN-Gradienten bei |X| = 0."""
    re = torch.where(Xf.abs() < eps, torch.full_like(Xf.real, eps), Xf.real)
    return torch.atan2(Xf.imag, re)


# --------------------------------------------------------------------------
# Die drei Pfade
# --------------------------------------------------------------------------
class SpatialUnit(nn.Module):
    """lambda -> Conv3x3 -> BN -> ReLU -> Conv1x1"""
    def __init__(self, c_in, c_out, s, padding_mode="zeros", **_):
        super().__init__()
        self.scale = ScaleUnit(c_in, s)
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, padding=1, padding_mode=padding_mode), bn_relu(c_in),
            nn.Conv2d(c_in, c_out, 1))

    def forward(self, x):
        return self.body(self.scale(x))


class SpectralUnitOrig(nn.Module):
    """Wie im Paper: lambda -> FFT -> [Truncation] -> Conv1x1 auf |X| und auf
    Phase (je BN+ReLU) -> iFFT -> Conv1x1.
    Hinweis: ReLU/BN auf der Phase ist mathematisch fragwürdig (Periodizität,
    negative Phasen werden 0) – genau das adressiert SpectralUnitComplex."""
    def __init__(self, c_in, c_out, s, keep=1.0, **_):
        super().__init__()
        self.scale = ScaleUnit(c_in, s)
        self.keep = keep
        self.mag = nn.Sequential(nn.Conv2d(c_in, c_in, 1), bn_relu(c_in))
        self.pha = nn.Sequential(nn.Conv2d(c_in, c_in, 1), bn_relu(c_in))
        self.out = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        x = self.scale(x)
        H, W = x.shape[-2:]
        Xf = torch.fft.rfft2(x, norm="ortho")
        phase = safe_angle(Xf)                  # Phase vom ungekürzten Spektrum
        mask = amplitude_topk_mask(Xf, self.keep)
        mag = Xf.abs() if mask is None else Xf.abs() * mask
        Yf = torch.polar(self.mag(mag), self.pha(phase))
        y = torch.fft.irfft2(Yf, s=(H, W), norm="ortho")
        return self.out(y)


class SpectralUnitComplex(nn.Module):
    """Verbesserter Spektralpfad:
    lambda -> FFT -> [Truncation] -> [Re,Im] Conv1x1+BN+ReLU (FFC-Stil,
    sauber definierte Nichtlinearität im Frequenzraum)
    -> komplexes Gewicht PRO MODE und Kanal (FNO-Stil, echter globaler Filter)
    -> iFFT -> Conv1x1"""
    def __init__(self, c_in, c_out, s, keep=1.0, grid=None, **_):
        super().__init__()
        assert grid is not None, "grid (Rastergröße nach Skalierung) wird benötigt"
        self.scale = ScaleUnit(c_in, s)
        self.keep = keep
        self.mix = nn.Sequential(nn.Conv2d(2 * c_in, 2 * c_in, 1, bias=False), bn_relu(2 * c_in))
        wf = grid // 2 + 1
        w = torch.zeros(c_in, grid, wf, 2)
        w[..., 0] = 1.0                          # Start: Identitätsfilter
        self.w = nn.Parameter(w)
        self.out = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        x = self.scale(x)
        H, W = x.shape[-2:]
        Xf = torch.fft.rfft2(x, norm="ortho")
        mask = amplitude_topk_mask(Xf, self.keep)
        if mask is not None:
            Xf = Xf * mask
        z = self.mix(torch.cat([Xf.real, Xf.imag], dim=1))
        re, im = z.chunk(2, dim=1)
        Yf = torch.complex(re, im) * torch.view_as_complex(self.w)
        y = torch.fft.irfft2(Yf, s=(H, W), norm="ortho")
        return self.out(y)


# --------------------------------------------------------------------------
# TSS-Layer mit Querverbindungen (Gl. 4-6)
# --------------------------------------------------------------------------
class TSSLayer(nn.Module):
    """paths: Teilmenge von {"sptl","spc","t"} -> für Ablationsstudien."""
    def __init__(self, c_in, c_out, s, r, variant="orig", grid=None,
                 paths=("sptl", "spc", "t"), padding_mode="zeros", r_is_keep=True):
        super().__init__()
        keep = r if r_is_keep else (1.0 if r >= 1 else 1.0 - r)
        Spec = SpectralUnitOrig if variant == "orig" else SpectralUnitComplex
        kw = dict(grid=grid, padding_mode=padding_mode)
        units = {}
        if "sptl" in paths:
            units["sptl"] = SpatialUnit(c_in, c_out, s, **kw)
        if "spc" in paths:
            units["spc"] = Spec(c_in, c_out, s, keep=1.0, **kw)
        if "t" in paths:
            units["t"] = Spec(c_in, c_out, s, keep=keep, **kw)
        assert units, "mindestens ein Pfad nötig"
        self.units = nn.ModuleDict(units)
        self.post = nn.ModuleList([bn_relu(c_out) for _ in range(3)])

    def forward(self, xs):
        names = ("sptl", "spc", "t")
        outs = {n: self.units[n](x) for n, x in zip(names, xs) if n in self.units}
        ref = next(iter(outs.values()))
        a, b, c = (outs.get(n, torch.zeros_like(ref)) for n in names)
        return (self.post[0](a + c),    # X_sptl^{l+1} = σ(bn(f_sptl + f_t))
                self.post[1](b + c),    # X_spc^{l+1}  = σ(bn(f_spc  + f_t))
                self.post[2](a + b))    # X_t^{l+1}    = σ(bn(f_sptl + f_spc))


# --------------------------------------------------------------------------
# Gesamtmodell
# --------------------------------------------------------------------------
class TSSConvNet(nn.Module):
    """
    orig: Eingang (B,1,16,13), Ausgang (B,1,128,128)
    plus: Eingang (B,2,16,16) aus to_relative_grid(), Ausgang
          (B,2,128,128) [Kanal 0: Δlogσ (normiert), Kanal 1: Gas-Logit]
          + Void-Anteil (B,1)
    """
    def __init__(self, variant="orig", in_hw=None, table=TABLE1,
                 paths=("sptl", "spc", "t"), r_is_keep=True):
        super().__init__()
        self.variant = variant
        plus = variant == "plus"
        pm = "circular" if plus else "zeros"
        in_ch = 2 if plus else 1
        in_hw = in_hw or ((16, 16) if plus else (16, 13))
        n = max(in_hw)

        self.stem = nn.Sequential(
            conv_bn_relu(in_ch, 64, pm),
            conv_bn_relu(64, 64, pm),
            PadToSquare(*in_hw),
            conv_bn_relu(64, 256, pm))

        layers, c, g = [], 256, n
        for c_out, r, s in table:
            g_new = int(round(g * s))
            layers.append(TSSLayer(c, c_out, s, r, variant=variant, grid=g_new,
                                   paths=paths, padding_mode=pm, r_is_keep=r_is_keep))
            c, g = c_out, g_new
        self.tss = nn.ModuleList(layers)
        self.out_grid = g * 2  # Decoder verdoppelt einmal

        out_ch = 2 if plus else 1
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c, 64, 3, padding=1), bn_relu(64),
            nn.ConvTranspose2d(64, 8, 2, stride=2), bn_relu(8),
            nn.ConvTranspose2d(8, out_ch, 3, padding=1))       # ohne BN/Aktivierung

        self.void_head = nn.Sequential(nn.Linear(c, 32), nn.ReLU(inplace=True),
                                       nn.Linear(32, 1)) if plus else None

    def forward(self, x):
        h = self.stem(x)
        xs = (h, h, h)
        for layer in self.tss:
            xs = layer(xs)
        h = xs[0] + xs[1] + xs[2]           # Annahme: Summe der drei Pfade
        img = self.decoder(h)
        if self.void_head is None:
            return img
        void = torch.sigmoid(self.void_head(h.mean(dim=(-2, -1))))
        return img, void


# --------------------------------------------------------------------------
# Datenaufbereitung
# --------------------------------------------------------------------------
def measurement_index_table(n_el=16):
    """Benachbarte Anregung (k,k+1), differentielle Messung an Paar (j,j+1),
    Paare mit Anregungselektroden ausgelassen -> 16*13 = 208 Werte.
    ANNAHME zur Reihenfolge: k aufsteigend, innerhalb k das Paar j aufsteigend.
    Gegen die Reihenfolge eurer Daten (EIDORS meas_select / pyEIT) prüfen!
    Rückgabe: (k, (j-k) mod n_el) für jeden der 208 Werte."""
    rows, cols = [], []
    for k in range(n_el):
        exc = {k, (k + 1) % n_el}
        for j in range(n_el):
            if {j, (j + 1) % n_el} & exc:
                continue
            rows.append(k)
            cols.append((j - k) % n_el)
    return rows, cols


def to_relative_grid(u, n_el=16):
    """(B,208) -> (B,2,16,16): Kanal 0 Messwerte, Kanal 1 Maske (1 = gültig).
    Zeile = Anregung k, Spalte = Messpaar relativ zur Anregung.
    Drehung des Rohrinhalts um eine Elektrode = torch.roll(..., 1, dims=-2)."""
    rows, cols = measurement_index_table(n_el)
    rows = torch.as_tensor(rows, device=u.device)
    cols = torch.as_tensor(cols, device=u.device)
    grid = u.new_zeros(u.shape[0], 2, n_el, n_el)
    grid[:, 0, rows, cols] = u
    grid[:, 1, rows, cols] = 1.0
    return grid


def to_paper_grid(u, n_el=16):
    """(B,208) -> (B,1,16,13) wie im Paper."""
    return u.reshape(u.shape[0], 1, n_el, -1)


def rotate_images(img, angle_rad):
    """Dreht Bilder (B,C,H,W) um angle_rad (Tensor (B,)). Vorzeichen bzgl. der
    Elektrodennummerierung an einem simulierten Beispiel prüfen!"""
    cos, sin = torch.cos(angle_rad), torch.sin(angle_rad)
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos, -sin, zero], -1),
                         torch.stack([sin, cos, zero], -1)], 1)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def rotation_augment(grid_in, target, n_el=16):
    """Zufällige Drehung um m*360°/n_el: zyklische Verschiebung der Messungen,
    passende Drehung des Zielbilds."""
    B = grid_in.shape[0]
    m = torch.randint(0, n_el, (B,), device=grid_in.device)
    shifted = torch.stack([torch.roll(g, int(s), dims=-2) for g, s in zip(grid_in, m)])
    return shifted, rotate_images(target, m.float() * 2 * math.pi / n_el)


class GlobalNormalizer:
    """Normierung über den ganzen Datensatz statt pro Sample: Amplitude
    (~ Gasgehalt) bleibt erhalten, leeres Rohr ist definiert."""
    def fit(self, u):                       # u: (N,208)
        self.mean = u.mean(0, keepdim=True)
        self.std = u.std(0, keepdim=True).clamp_min(1e-12)
        return self

    def __call__(self, u):
        return (u - self.mean.to(u.device)) / self.std.to(u.device)


def add_measurement_noise(du, snr_db, u_ref=None):
    """Gaußsches Rauschen. snr_db: Tensor (B,) oder float.
    Mit u_ref bezieht sich das SNR auf die Absolutspannungen (realistischer,
    Rauschen sitzt auf U_s und U_ref, nicht auf der Differenz)."""
    base = u_ref if u_ref is not None else du
    snr = torch.as_tensor(snr_db, dtype=du.dtype, device=du.device).reshape(-1, 1)
    rms = base.pow(2).mean(-1, keepdim=True).sqrt()
    sigma = rms / 10 ** (snr / 20)
    if u_ref is not None:
        sigma = sigma * math.sqrt(2)        # Differenz zweier verrauschter Messungen
    return du + sigma * torch.randn_like(du)


def circle_mask(n, device=None):
    y, x = torch.meshgrid(torch.linspace(-1, 1, n, device=device),
                          torch.linspace(-1, 1, n, device=device), indexing="ij")
    return (x ** 2 + y ** 2 <= 1.0).float()


# --------------------------------------------------------------------------
# Loss für die plus-Variante
# --------------------------------------------------------------------------
class TwoPhaseLoss(nn.Module):
    """MSE auf Δlogσ + BCE/Dice auf Gas-Maske + Void-Anteil + Konsistenz
    (Fläche der Maske = vorhergesagter Void-Anteil). Nur Pixel im Rohr."""
    def __init__(self, n, w_mse=1.0, w_bce=0.5, w_dice=0.5, w_void=1.0, w_cons=0.1):
        super().__init__()
        self.register_buffer("dom", circle_mask(n)[None, None])
        self.w = (w_mse, w_bce, w_dice, w_void, w_cons)

    def forward(self, pred, void_pred, sigma_t, gas_t, void_t):
        """pred (B,2,n,n), sigma_t/gas_t (B,1,n,n), void_pred/void_t (B,1)"""
        d = self.dom
        area = d.sum()
        mse = ((pred[:, :1] - sigma_t) ** 2 * d).sum((-2, -1)).mean() / area
        logit = pred[:, 1:]
        bce = (F.binary_cross_entropy_with_logits(logit, gas_t, reduction="none") * d
               ).sum((-2, -1)).mean() / area
        p = torch.sigmoid(logit) * d
        inter = (p * gas_t).sum((-2, -1))
        dice = 1 - ((2 * inter + 1) / (p.sum((-2, -1)) + (gas_t * d).sum((-2, -1)) + 1)).mean()
        void = F.l1_loss(void_pred, void_t)
        cons = F.l1_loss(p.sum((-2, -1)) / area, void_pred)
        w = self.w
        return w[0] * mse + w[1] * bce + w[2] * dice + w[3] * void + w[4] * cons


# --------------------------------------------------------------------------
# Training wie im Paper (Adam, 5 Epochen Warm-up, Cosine 1e-3 -> 1e-6)
# --------------------------------------------------------------------------
def make_scheduler(opt, epochs=150, warmup=5, lr=1e-3, lr_min=1e-6):
    def f(ep):
        if ep < warmup:
            return 1.0
        t = (ep - warmup) / max(1, epochs - warmup)
        return (lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * t))) / lr
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# --------------------------------------------------------------------------
# Smoke-Test
# --------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B = 4
    u = torch.randn(B, 208)

    m1 = TSSConvNet("orig")
    y1 = m1(to_paper_grid(u))
    print("orig :", tuple(y1.shape), f"{sum(p.numel() for p in m1.parameters())/1e6:.1f} M Parameter")
    F.mse_loss(y1, torch.randn_like(y1)).backward()

    m2 = TSSConvNet("plus")
    g = to_relative_grid(add_measurement_noise(u, torch.full((B,), 30.0)))
    g, _ = rotation_augment(g, torch.zeros(B, 1, 128, 128))
    y2, v2 = m2(g)
    print("plus :", tuple(y2.shape), tuple(v2.shape),
          f"{sum(p.numel() for p in m2.parameters())/1e6:.1f} M Parameter")
    loss = TwoPhaseLoss(y2.shape[-1])(y2, v2, torch.randn(B, 1, 128, 128),
                                      (torch.rand(B, 1, 128, 128) > 0.8).float(),
                                      torch.rand(B, 1))
    loss.backward()
    print("loss :", float(loss))

    m3 = TSSConvNet("plus", paths=("sptl",))       # Ablation: nur räumlicher Pfad
    print("abl. :", tuple(m3(g)[0].shape))
    print("OK")
