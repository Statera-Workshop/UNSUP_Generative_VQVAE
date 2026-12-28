"""unsup_b.py - Phase 3 UNSUP B wave on Crop36: deep clustering, density / generative, industrial anomaly (S).

    python p3/unsup_b.py --model dcec   # dcec iic scan | nice realnvp maf pixelcnn vqvae | ganomaly cutpaste spade
Clustering: train crops, cluster the test crops; NMI with the 36 classes vs the same cluster sizes at random
  (deep_cluster.py rule: pass = loss decreased and NMI > chance + 0.05).
Density (NICE, RealNVP, MAF): crops 64 -> 16 px, [0, 1] + uniform dequantisation 1/256, 256 dims; metric test
  NLL (nats / dim); reference: per-pixel independent Gaussian fitted on the train crops. PixelCNN: 16 px crops
  quantised to 16 levels; reference: per-pixel independent categorical (train histogram, +1 smoothing).
  Pass: loss decreased and test NLL below the reference.
VQ-VAE: 64 px crops; metric test reconstruction MSE; reference: the mean train image. Pass: loss decreased and
  MSE below it.
Anomaly: Crop36 anomaly split (normal = Fashion classes; letters anomalous; as Phase 1 PatchCore). Metric test
  AUROC; pass AUROC >= 0.6 (+ loss decreased for trained models). SPADE has no training (S-fit).
Compact Workshop implementations; deviations in NOTES / result.json.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import (DATA, auroc, backbone, cluster_acc, common, crop36_anomaly_split, finish,  # noqa: E402
                      loss_decreased, make_run, nmi, nmi_chance, seed)
from semisl import ClsNet, strong_img, weak_img  # noqa: E402

NOTES = {
    "dcec": "DCEC (Guo et al. 2017): convolutional autoencoder (64 px, 10-d code), reconstruction pretraining, "
            "k-means init, then reconstruction + 0.1 KL(P || Q) (Student-t, target refreshed every 140 steps)",
    "iic": "IIC (Ji et al. 2019): CNN with a 36-way softmax head, maximise mutual information between the cluster "
           "assignments of a crop and its augmented view (joint distribution symmetrised), lambda 1",
    "scan": "SCAN (Van Gansbeke et al. 2020) clustering step: 20 nearest neighbours mined on frozen ImageNet "
            "ResNet-18 features (Workshop substitute for the SimCLR pretext), MLP head trained with the SCAN loss "
            "(neighbour consistency - 5 x entropy); no self-labelling step",
    "dec_da": "DEC-DA (Guo et al. 2018): DEC with data augmentation - autoencoder pretrained on augmented crops, "
              "clustering KL loss on augmented views with targets from the clean crops. Workshop: the convolutional "
              "autoencoder of DCEC (paper: MLP and conv variants)",
    "spectralnet": "SpectralNet (Shaham et al. 2018) on frozen ImageNet ResNet-18 features: MLP with an orthonormalisation "
                   "(Cholesky) output layer, loss sum_ij W_ij ||y_i - y_j||^2 with a Gaussian kNN affinity (k 10) per "
                   "batch of 512; k-means on the 36-d outputs. Workshop: no Siamese affinity network",
    "glow": "Glow (Kingma & Dhariwal 2018) on flattened 16 x 16 crops: 6 steps of actnorm (data init) + invertible "
            "linear map (orthogonal init, log|det| by slogdet) + affine coupling",
    "nice": "NICE (Dinh et al. 2014): 4 additive coupling layers (MLP 512 x 2, alternating halves) + diagonal "
            "scaling, logistic prior replaced by a standard Gaussian",
    "realnvp": "RealNVP (Dinh et al. 2017) on flattened pixels: 6 affine coupling layers (alternating checkerboard "
               "masks, MLP 512 x 2, tanh-bounded scales), standard Gaussian prior",
    "maf": "MAF (Papamakarios et al. 2017): 5 MADE layers (hidden 512, Gaussian conditionals) with order reversal",
    "pixelcnn": "PixelCNN (van den Oord et al. 2016): masked convolutions (A then 5 x B, 64 channels), 16-way "
                "softmax per pixel on 16 x 16 crops quantised to 16 levels",
    "vqvae": "VQ-VAE (van den Oord et al. 2017): conv encoder to 16 x 16 x 64, codebook 128, commitment 0.25, "
             "straight-through estimator, conv decoder",
    "ganomaly": "GANomaly (Akcay et al. 2018): encoder-decoder-encoder generator, discriminator feature matching; "
                "loss 1 adv + 50 L1 reconstruction + 1 latent; score ||z - z'||^2. Logged loss = generator loss",
    "cutpaste": "CutPaste (Li et al. 2021): CNN classifies normal vs CutPaste-augmented crops (patch 10-25 %% of "
                "the area pasted elsewhere), then a Gaussian density on the normal train features; score = "
                "Mahalanobis distance",
    "f_anogan": "f-AnoGAN (Schlegl et al. 2019): WGAN-GP (DCGAN 64 px, lambda 10, 5 critic steps) on normal crops, then "
                "an izi_f encoder (||x - G(E(x))||^2 + 1.0 x critic-feature residual); score = the same. Logged loss = "
                "encoder loss (GAN losses logged separately)",
    "skip_ganomaly": "Skip-GANomaly (Akcay et al. 2019): U-Net generator with skip connections, discriminator; loss 1 adv + "
                     "40 L1 reconstruction + 1 latent (discriminator features); score 0.9 recon + 0.1 latent",
    "riad": "RIAD (Zavrtanik et al. 2021): reconstruction by inpainting - random disjoint masks of grid size 2/4/8/16, "
            "U-Net inpaints, L2 loss; score = mean error of the image assembled from all masks (Workshop: L2 only, no "
            "MSGMS term)",
    "differnet": "DifferNet (Rudolph et al. 2021): normalizing flow (8 affine couplings) on concatenated pooled ImageNet "
                 "ResNet-18 layer 1-3 features (448-d) of normal crops with flips / rotations; score = mean NLL over 4 "
                 "transforms",
    "spade": "SPADE (Cohen & Hoshen 2020) image level: kNN (k 50) distance on frozen ImageNet ResNet-18 layer-3 "
             "pooled features of the normal train crops; no training",
}
CLU = ("dcec", "iic", "scan", "dec_da", "spectralnet")
FLOW = ("nice", "realnvp", "maf", "glow")
ANOM = ("ganomaly", "cutpaste", "spade", "f_anogan", "skip_ganomaly", "riad", "differnet")


# ------------------------------------------------------------------ flows (x: N x D)
class Coupling(nn.Module):
    def __init__(self, mask, d, affine):
        super().__init__()
        self.register_buffer("m", mask)
        self.affine = affine
        self.net = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, 2 * d if affine else d))

    def forward(self, x):                                   # x -> z, log|det|
        h = self.net(x * self.m)
        if self.affine:
            s, t = h.chunk(2, 1)
            s = torch.tanh(s) * (1 - self.m)
            z = x * self.m + (1 - self.m) * (x * s.exp() + t)
            return z, s.sum(1)
        return x + (1 - self.m) * h, torch.zeros(len(x), device=x.device)


class MADE(nn.Module):
    def __init__(self, d, h=512, reverse=False):
        super().__init__()
        din = (torch.arange(d) if not reverse else torch.arange(d).flip(0)) + 1      # input degrees 1..d
        hid = torch.randint(1, d, (h,), generator=torch.Generator().manual_seed(7))  # hidden degrees 1..d-1
        m1 = (hid[:, None] >= din[None]).float()
        m2 = (hid[:, None] >= hid[None, :]).float()
        m3 = (din[:, None] > hid[None]).float()
        self.l1, self.l2, self.l3 = nn.Linear(d, h), nn.Linear(h, h), nn.Linear(h, 2 * d)
        self.register_buffer("m1", m1)
        self.register_buffer("m2", m2)
        self.register_buffer("m3", torch.cat([m3, m3]))

    def forward(self, x):
        h = F.relu(F.linear(x, self.l1.weight * self.m1, self.l1.bias))
        h = F.relu(F.linear(h, self.l2.weight * self.m2, self.l2.bias))
        mu, la = F.linear(h, self.l3.weight * self.m3, self.l3.bias).chunk(2, 1)
        la = torch.tanh(la)
        return (x - mu) * torch.exp(-la), -la.sum(1)


class Flow(nn.Module):
    def __init__(self, kind, d):
        super().__init__()
        if kind == "maf":
            self.layers = nn.ModuleList([MADE(d, reverse=i % 2 == 1) for i in range(5)])
        elif kind == "glow":
            idx = torch.arange(d)
            lay = []
            for i in range(6):
                mk = (idx < d // 2).float() if i % 2 == 0 else (idx >= d // 2).float()
                lay += [ActNorm(d), InvLinear(d), Coupling(mk, d, True)]
            self.layers = nn.ModuleList(lay)
        else:
            n = 4 if kind == "nice" else 6
            idx = torch.arange(d)
            masks = []
            for i in range(n):
                if kind == "nice":
                    mk = (idx < d // 2).float() if i % 2 == 0 else (idx >= d // 2).float()
                else:
                    side = int(math.isqrt(d))
                    cb = ((idx // side + idx % side) % 2).float()
                    mk = cb if i % 2 == 0 else 1 - cb
                masks.append(mk)
            self.layers = nn.ModuleList([Coupling(mk, d, kind == "realnvp") for mk in masks])
        self.logs = nn.Parameter(torch.zeros(d)) if kind == "nice" else None

    def nll(self, x):
        ld = torch.zeros(len(x), device=x.device)
        z = x
        for layer in self.layers:
            z, l_ = layer(z)
            ld = ld + l_
        if self.logs is not None:
            z = z * self.logs.exp()
            ld = ld + self.logs.sum()
        logp = -0.5 * (z ** 2).sum(1) - 0.5 * z.shape[1] * math.log(2 * math.pi)
        return -(logp + ld) / x.shape[1]                      # nats / dim


class ActNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.b, self.logs = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.init = False

    def forward(self, x):
        if not self.init:
            with torch.no_grad():
                self.b.data = -x.mean(0)
                self.logs.data = -x.std(0).clamp_min(1e-3).log()
            self.init = True
        return (x + self.b) * self.logs.exp(), self.logs.sum().expand(len(x))


class InvLinear(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.W = nn.Parameter(torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(3)))[0])

    def forward(self, x):
        return x @ self.W.T, torch.linalg.slogdet(self.W)[1].expand(len(x))


class MaskedConv(nn.Conv2d):
    def __init__(self, kind, *a, **k):
        super().__init__(*a, **k)
        m = torch.ones_like(self.weight)
        _, _, h, w = m.shape
        m[:, :, h // 2, w // 2 + (kind == "B"):] = 0
        m[:, :, h // 2 + 1:] = 0
        self.register_buffer("mask", m)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


def to16(x):
    return F.avg_pool2d((x + 1) / 2, 4)                      # N 1 16 16 in [0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--pre-steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"unsb_{m}", "UNSUP_B", "S-fit" if m == "spade" else "S-train", a.max_min)
    notes = NOTES[m]
    step = 0

    def bidx(n, k=None):
        return torch.from_numpy(rng.choice(n, k or a.bs)).to(dev)

    def logl(step, loss, **kw):
        if step % 25 == 0:
            run.log(step, loss=float(loss), **kw)

    # ============================================================== anomaly
    if m in ANOM:
        xn, xte, lab = crop36_anomaly_split(dev)
        notes += f"; {len(xn)} normal train crops, test {len(xte)} ({int(lab.sum())} anomalous)"
        if m == "spade":
            bb = backbone(dev)
            feat = lambda x: torch.cat([F.adaptive_avg_pool2d(bb(x[i:i + 256])[2], 1).flatten(1)  # noqa: E731
                                        for i in range(0, len(x), 256)])
            ftr, fte = feat(xn), feat(xte)
            d = torch.cat([torch.cdist(fte[i:i + 512], ftr).topk(50, largest=False).values.mean(1)
                           for i in range(0, len(fte), 512)])
            val = auroc(d.cpu().numpy(), lab)
            ok = val >= 0.6
            return finish(run, "pass" if ok else "fail", "AUROC above 0.6" if ok else "AUROC below 0.6",
                          "AUROC", val, 0.5, notes)
        if m == "cutpaste":
            net = ClsNet(2).to(dev)
            opt = torch.optim.SGD(net.parameters(), 0.03, momentum=0.9, weight_decay=5e-5)

            def cutpaste(x):
                x = x.clone()
                n, _, h, w = x.shape
                for k in range(n):
                    area = float(np.random.default_rng(step * 1000 + k).uniform(0.10, 0.25)) * h * w
                    r = float(np.random.default_rng(k + 7 * step).uniform(0.3, 3.3))
                    ph, pw = int(min(h - 2, max(2, (area * r) ** 0.5))), int(min(w - 2, max(2, (area / r) ** 0.5)))
                    g = np.random.default_rng(step * 31 + k)
                    y0, x0 = g.integers(0, h - ph), g.integers(0, w - pw)
                    y1, x1 = g.integers(0, h - ph), g.integers(0, w - pw)
                    x[k, :, y1:y1 + ph, x1:x1 + pw] = x[k, :, y0:y0 + ph, x0:x0 + pw].clone() * 0.9
                return x
            for step in range(a.steps):
                x = weak_img(xn[bidx(len(xn))])
                xa = torch.cat([x, cutpaste(x)])
                y = torch.cat([torch.zeros(len(x)), torch.ones(len(x))]).long().to(dev)
                loss = F.cross_entropy(net(xa)[0], y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
                if run.out_of_time():
                    break
            net.eval()
            with torch.no_grad():
                f = lambda x: torch.cat([net.f(x[i:i + 512]) for i in range(0, len(x), 512)])  # noqa: E731
                ftr, fte = f(xn), f(xte)
                mu = ftr.mean(0)
                cov = torch.cov(ftr.T) + 0.01 * torch.eye(ftr.shape[1], device=dev)
                ic = torch.linalg.inv(cov)
                dd = fte - mu
                sc = (dd @ ic * dd).sum(1)
        elif m == "differnet":
            bb = backbone(dev)

            def fz(x):
                out = []
                for i in range(0, len(x), 256):
                    h1, h2, h3 = bb(x[i:i + 256])
                    out.append(torch.cat([F.adaptive_avg_pool2d(h, 1).flatten(1) for h in (h1, h2, h3)], 1))
                return torch.cat(out)
            tfs = [lambda x: x, lambda x: x.flip(-1), lambda x: torch.rot90(x, 1, (2, 3)), lambda x: x.flip(-2)]
            with torch.no_grad():
                ftr = torch.cat([fz(t(xn)) for t in tfs])
                fte = [fz(t(xte)) for t in tfs]
            mu_, sd_ = ftr.mean(0), ftr.std(0).clamp_min(1e-6)
            d = ftr.shape[1]
            idx = torch.arange(d)
            flow = nn.ModuleList([Coupling(((idx < d // 2) if k % 2 == 0 else (idx >= d // 2)).float(), d, True)
                                  for k in range(8)]).to(dev)
            opt = torch.optim.Adam(flow.parameters(), 2e-4, weight_decay=1e-5)

            def nll(v):
                z_, ld = (v - mu_) / sd_, 0
                for c in flow:
                    z_, l_ = c(z_)
                    ld = ld + l_
                return (0.5 * (z_ ** 2).sum(1) - ld) / d
            for step in range(a.steps):
                loss = nll(ftr[bidx(len(ftr), 256)]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
                if run.out_of_time():
                    break
            with torch.no_grad():
                sc = torch.stack([nll(f) for f in fte]).mean(0)
        elif m == "riad":
            def unet():
                class U(nn.Module):
                    def __init__(self):
                        super().__init__()
                        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),  # noqa: E731
                                                       nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o),
                                                       nn.ReLU())
                        self.e1, self.e2, self.e3 = c(1, 32), c(32, 64), c(64, 128)
                        self.d2, self.d1 = c(128 + 64, 64), c(64 + 32, 32)
                        self.out = nn.Conv2d(32, 1, 1)

                    def forward(self, x):
                        e1 = self.e1(x)
                        e2 = self.e2(F.max_pool2d(e1, 2))
                        e3 = self.e3(F.max_pool2d(e2, 2))
                        d2 = self.d2(torch.cat([F.interpolate(e3, scale_factor=2), e2], 1))
                        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
                        return torch.tanh(self.out(d1))
                return U().to(dev)
            net = unet()
            opt = torch.optim.Adam(net.parameters(), 1e-4)

            def masks(n, k):
                cells = torch.randint(0, 3, (n, 1, 64 // k, 64 // k), device=dev)
                cells = F.interpolate(cells.float(), scale_factor=k, mode="nearest")
                return [(cells == j).float() for j in range(3)]
            for step in range(a.steps):
                x = xn[bidx(len(xn), 64)]
                k = [2, 4, 8, 16][step % 4]
                mk = masks(len(x), k)[0]
                loss = F.mse_loss(net(x * (1 - mk)) * mk, x * mk) * 3
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
                if run.out_of_time():
                    break
            net.eval()
            with torch.no_grad():
                errs = []
                for i in range(0, len(xte), 256):
                    x = xte[i:i + 256]
                    e = torch.zeros(len(x), device=dev)
                    for k in (2, 4, 8, 16):
                        rec = torch.zeros_like(x)
                        for mk in masks(len(x), k):
                            rec = rec + net(x * (1 - mk)) * mk
                        e = e + ((rec - x) ** 2).flatten(1).mean(1)
                    errs.append(e / 4)
                sc = torch.cat(errs)
        elif m in ("f_anogan", "skip_ganomaly"):
            nz = 100
            conv_d = lambda: nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2),  # noqa: E731
                                           nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2),
                                           nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2)).to(dev)
            dfeat, dhead = conv_d(), nn.Conv2d(128, 1, 8).to(dev)
            od = torch.optim.Adam(list(dfeat.parameters()) + list(dhead.parameters()),
                                  1e-4 if m == "f_anogan" else 2e-4, betas=(0.5, 0.9 if m == "f_anogan" else 0.999))
            if m == "f_anogan":
                G = nn.Sequential(nn.ConvTranspose2d(nz, 128, 8), nn.BatchNorm2d(128), nn.ReLU(),
                                  nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                                  nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                                  nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
                og = torch.optim.Adam(G.parameters(), 1e-4, betas=(0.5, 0.9))
                gan_steps = a.steps // 2
                for k in range(gan_steps):
                    for _ in range(5):
                        x = xn[bidx(len(xn), 64)]
                        fake = G(torch.randn(len(x), nz, 1, 1, device=dev)).detach()
                        eps = torch.rand(len(x), 1, 1, 1, device=dev)
                        xi = (eps * x + (1 - eps) * fake).requires_grad_(True)
                        gr = torch.autograd.grad(dhead(dfeat(xi)).sum(), xi, create_graph=True)[0]
                        gp = ((gr.flatten(1).norm(dim=1) - 1) ** 2).mean()
                        dl = dhead(dfeat(fake)).mean() - dhead(dfeat(x)).mean() + 10 * gp
                        od.zero_grad()
                        dl.backward()
                        od.step()
                    gl = -dhead(dfeat(G(torch.randn(64, nz, 1, 1, device=dev)))).mean()
                    og.zero_grad()
                    gl.backward()
                    og.step()
                    if k % 25 == 0:
                        run.log(k, critic=dl.item(), gen=gl.item())
                    if run.out_of_time():
                        break
                G.eval()
                dfeat.eval()
                E = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),
                                  nn.BatchNorm2d(64), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1),
                                  nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Conv2d(128, nz, 8), nn.Tanh()).to(dev)
                oe = torch.optim.Adam(E.parameters(), 1e-4)
                for p_ in list(G.parameters()) + list(dfeat.parameters()):
                    p_.requires_grad_(False)

                def izif(x):
                    xr = G(E(x))
                    return ((xr - x) ** 2).flatten(1).mean(1) + ((dfeat(xr) - dfeat(x)) ** 2).flatten(1).mean(1)
                for k in range(a.steps - gan_steps):
                    loss = izif(xn[bidx(len(xn), 64)]).mean()
                    oe.zero_grad()
                    loss.backward()
                    oe.step()
                    logl(gan_steps + k, loss)
                    if run.out_of_time():
                        break
                E.eval()
                with torch.no_grad():
                    sc = torch.cat([izif(xte[i:i + 256]) for i in range(0, len(xte), 256)])
            else:                                                          # skip_ganomaly
                class UG(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.e1 = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2))
                        self.e2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
                        self.e3 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2))
                        self.d3 = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU())
                        self.d2 = nn.Sequential(nn.ConvTranspose2d(128, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU())
                        self.d1 = nn.Sequential(nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())

                    def forward(self, x):
                        e1 = self.e1(x)
                        e2 = self.e2(e1)
                        e3 = self.e3(e2)
                        d3 = self.d3(e3)
                        d2 = self.d2(torch.cat([d3, e2], 1))
                        return self.d1(torch.cat([d2, e1], 1))
                G = UG().to(dev)
                og = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
                for step in range(a.steps):
                    x = xn[bidx(len(xn), 64)]
                    xr = G(x)
                    fr, fx = dfeat(xr), dfeat(x)
                    ladv = F.mse_loss(fr.mean(0), fx.mean(0).detach())
                    gl = ladv + 40 * F.l1_loss(xr, x) + F.mse_loss(fr, fx.detach())
                    og.zero_grad()
                    gl.backward()
                    og.step()
                    dr, df = dhead(dfeat(x)).flatten(), dhead(dfeat(xr.detach())).flatten()
                    dl = F.binary_cross_entropy_with_logits(dr, torch.ones_like(dr)) + \
                        F.binary_cross_entropy_with_logits(df, torch.zeros_like(df))
                    od.zero_grad()
                    dl.backward()
                    od.step()
                    logl(step, gl, disc=dl.item())
                    if run.out_of_time():
                        break
                G.eval()
                dfeat.eval()
                with torch.no_grad():
                    sc = torch.cat([0.9 * ((G(x) - x).abs()).flatten(1).mean(1) +
                                    0.1 * ((dfeat(G(x)) - dfeat(x)) ** 2).flatten(1).mean(1)
                                    for x in xte.split(256)])
        else:                                                              # ganomaly
            nz = 100
            enc = lambda: nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2),  # noqa: E731
                                        nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
                                        nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
                                        nn.Conv2d(128, nz, 8)).to(dev)
            e1, e2 = enc(), enc()
            de = nn.Sequential(nn.ConvTranspose2d(nz, 128, 8), nn.BatchNorm2d(128), nn.ReLU(),
                               nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                               nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                               nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
            dfeat = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),
                                  nn.BatchNorm2d(64), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1),
                                  nn.BatchNorm2d(128), nn.LeakyReLU(0.2)).to(dev)
            dhead = nn.Conv2d(128, 1, 8).to(dev)
            og = torch.optim.Adam(list(e1.parameters()) + list(de.parameters()) + list(e2.parameters()), 2e-4,
                                  betas=(0.5, 0.999))
            od = torch.optim.Adam(list(dfeat.parameters()) + list(dhead.parameters()), 2e-4, betas=(0.5, 0.999))
            for step in range(a.steps):
                x = xn[bidx(len(xn), 64)]
                z = e1(x)
                xr = de(z)
                zr = e2(xr)
                ladv = F.mse_loss(dfeat(xr).mean(0), dfeat(x).mean(0).detach())
                lcon = F.l1_loss(xr, x)
                lenc = F.mse_loss(zr, z)
                gl = ladv + 50 * lcon + lenc
                og.zero_grad()
                gl.backward()
                og.step()
                dr = dhead(dfeat(x)).flatten()
                df = dhead(dfeat(xr.detach())).flatten()
                dl = F.binary_cross_entropy_with_logits(dr, torch.ones_like(dr)) + \
                    F.binary_cross_entropy_with_logits(df, torch.zeros_like(df))
                od.zero_grad()
                dl.backward()
                od.step()
                logl(step, gl, disc=dl.item())
                if run.out_of_time():
                    break
            for mod in (e1, e2, de):
                mod.eval()
            with torch.no_grad():
                sc = torch.cat([((e1(xte[i:i + 256]) - e2(de(e1(xte[i:i + 256])))) ** 2).flatten(1).mean(1)
                                for i in range(0, len(xte), 256)])
        val = auroc(sc.cpu().numpy(), lab)
        conv = loss_decreased(run)
        ok = conv and val >= 0.6
        reason = "converged, AUROC above 0.6" if ok else ("no loss decrease" if not conv else "AUROC below 0.6")
        return finish(run, "pass" if ok else "fail", reason, "AUROC", val, 0.5, notes + f"; {step + 1} steps")

    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]

    # ============================================================== clustering
    if m in CLU:
        yt = yte.cpu().numpy()
        if m == "scan":
            z = np.load(DATA / "crop36_r18.npz")
            ftr = F.normalize(torch.from_numpy(z["f_train"]).float().to(dev), dim=1)
            fte = F.normalize(torch.from_numpy(z["f_test"]).float().to(dev), dim=1)
            yt = z["y_test"]
            nb = torch.cat([(ftr[i:i + 1024] @ ftr.T).topk(21).indices[:, 1:] for i in range(0, len(ftr), 1024)])
            head = nn.Sequential(nn.Linear(ftr.shape[1], 512), nn.BatchNorm1d(512), nn.ReLU(),
                                 nn.Linear(512, 36)).to(dev)
            opt = torch.optim.Adam(head.parameters(), 1e-4, weight_decay=1e-4)
            for step in range(a.steps):
                i = bidx(len(ftr), 256)
                j = nb[i, torch.from_numpy(rng.integers(0, 20, len(i))).to(dev)]
                pa = F.softmax(head(ftr[i] + 0.02 * torch.randn_like(ftr[i])), 1)
                pb = F.softmax(head(ftr[j] + 0.02 * torch.randn_like(ftr[j])), 1)
                cons = -torch.log((pa * pb).sum(1).clamp_min(1e-8)).mean()
                pm = pa.mean(0)
                ent = -(pm * pm.clamp_min(1e-8).log()).sum()
                loss = cons - 5.0 * ent
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
                if run.out_of_time():
                    break
            head.eval()
            with torch.no_grad():
                pred = head(fte).argmax(1).cpu().numpy()
        elif m == "iic":
            net = ClsNet(36).to(dev)
            opt = torch.optim.Adam(net.parameters(), 1e-4)
            for step in range(a.steps):
                x = xtr[bidx(len(xtr), 256)]
                p1 = F.softmax(net(weak_img(x))[0], 1)
                p2 = F.softmax(net(strong_img(x))[0], 1)
                P = (p1.T @ p2) / len(x)
                P = ((P + P.T) / 2).clamp_min(1e-8)
                pi, pj = P.sum(1, keepdim=True), P.sum(0, keepdim=True)
                loss = -(P * (P.log() - pi.log() - pj.log())).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
                if run.out_of_time():
                    break
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net(xte[i:i + 512])[0].argmax(1) for i in range(0, len(xte), 512)]).cpu().numpy()
        elif m == "spectralnet":
            z = np.load(DATA / "crop36_r18.npz")
            ftr = torch.from_numpy(z["f_train"]).float().to(dev)
            fte = torch.from_numpy(z["f_test"]).float().to(dev)
            mu_, sd_ = ftr.mean(0), ftr.std(0).clamp_min(1e-6)
            ftr, fte = (ftr - mu_) / sd_, (fte - mu_) / sd_
            yt = z["y_test"]
            body = nn.Sequential(nn.Linear(ftr.shape[1], 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, 36)).to(dev)
            opt = torch.optim.Adam(body.parameters(), 1e-4)

            def ortho(yb):
                C = yb.T @ yb / len(yb)                         # fix2 (12-29): eps relative to the scale,
                eps = 1e-4 * C.diagonal().mean().detach()        # a fixed 1e-4 let the net shrink its output to 0
                L = torch.linalg.cholesky(C + eps * torch.eye(yb.shape[1], device=dev))
                return torch.linalg.inv(L).T
            R = None
            for step in range(a.steps):
                fb = ftr[bidx(len(ftr), 512)]
                with torch.no_grad():
                    d = torch.cdist(fb, fb) ** 2
                    kth = d.topk(11, largest=False).values[:, -1:]
                    W_ = torch.exp(-d / kth.median().clamp_min(1e-6))
                    W_ = W_ * (d <= kth).float()
                    W_ = 0.5 * (W_ + W_.T)
                yr = body(fb)
                R = ortho(yr)                                   # differentiable orthonormalisation (fix 12-28)
                yb = yr @ R
                loss = (W_ * torch.cdist(yb, yb) ** 2).sum() / len(fb) ** 2
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
                if run.out_of_time():
                    break
            from sklearn.cluster import KMeans
            with torch.no_grad():
                R = ortho(body(ftr[torch.from_numpy(rng.choice(len(ftr), 4096)).to(dev)]))
                ytr_ = torch.cat([body(ftr[i:i + 2048]) for i in range(0, len(ftr), 2048)]) @ R
                yte_ = body(fte) @ R
            km = KMeans(36, n_init=10, random_state=s).fit(ytr_.cpu().numpy())
            pred = km.predict(yte_.cpu().numpy())
        else:                                                              # dcec, dec_da
            aug = (lambda t: weak_img(t)) if m == "dec_da" else (lambda t: t)    # noqa: E731
            enc = nn.Sequential(nn.Conv2d(1, 32, 5, 2, 2), nn.ReLU(), nn.Conv2d(32, 64, 5, 2, 2), nn.ReLU(),
                                nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 8 * 8, 10)).to(dev)
            dec = nn.Sequential(nn.Linear(10, 128 * 8 * 8), nn.ReLU(), nn.Unflatten(1, (128, 8, 8)),
                                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1),
                                nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
            opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-3)
            for step in range(a.pre_steps):
                x = aug(xtr[bidx(len(xtr), 256)])
                loss = F.mse_loss(dec(enc(x)), x)
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(step, loss)
            from sklearn.cluster import KMeans
            with torch.no_grad():
                ztr = torch.cat([enc(xtr[i:i + 1024]) for i in range(0, len(xtr), 1024)])
            km = KMeans(36, n_init=10, random_state=s).fit(ztr.cpu().numpy())
            mu = nn.Parameter(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=dev))
            opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + [mu], 1e-4)

            def q_of(z):
                q = 1.0 / (1.0 + ((z[:, None] - mu[None]) ** 2).sum(2))
                return q / q.sum(1, keepdim=True)
            P = None
            for k in range(a.steps):
                if k % 140 == 0:
                    with torch.no_grad():
                        q = torch.cat([q_of(enc(xtr[i:i + 1024])) for i in range(0, len(xtr), 1024)])
                        w = q ** 2 / q.sum(0)
                        P = w / w.sum(1, keepdim=True)
                i = bidx(len(xtr), 256)
                xa = aug(xtr[i])
                z = enc(xa)
                loss = F.mse_loss(dec(z), xa) + 0.1 * F.kl_div(q_of(z).log(), P[i], reduction="batchmean")
                opt.zero_grad()
                loss.backward()
                opt.step()
                logl(a.pre_steps + k, loss)
                if run.out_of_time():
                    break
            with torch.no_grad():
                pred = torch.cat([q_of(enc(xte[i:i + 1024])).argmax(1) for i in range(0, len(xte), 1024)]).cpu().numpy()
        v, ch, acc = nmi(yt, pred), nmi_chance(yt, pred), cluster_acc(yt, pred)
        conv = loss_decreased(run)
        ok = conv and v > ch + 0.05
        reason = "converged, NMI above random assignment + 0.05" if ok else \
            ("no loss decrease" if not conv else "NMI not above random assignment + 0.05")
        return finish(run, "pass" if ok else "fail", reason, "NMI", v, ch,
                      notes + f"; ACC {acc:.3f}, {len(np.unique(pred))} clusters used")

    # ============================================================== VQ-VAE
    if m == "vqvae":
        enc = nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(),
                            nn.Conv2d(64, 64, 3, 1, 1)).to(dev)
        dec = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),
                            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh()).to(dev)
        cb = nn.Embedding(128, 64).to(dev)
        cb.weight.data.uniform_(-1 / 128, 1 / 128)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + list(cb.parameters()), 2e-4)

        def recon(x):
            ze = enc(x).permute(0, 2, 3, 1)
            d = (ze.reshape(-1, 64) ** 2).sum(1, keepdim=True) - 2 * ze.reshape(-1, 64) @ cb.weight.T + \
                (cb.weight ** 2).sum(1)[None]
            zq = cb(d.argmin(1)).view_as(ze)
            vq = F.mse_loss(zq, ze.detach()) + 0.25 * F.mse_loss(ze, zq.detach())
            zq = ze + (zq - ze).detach()
            return dec(zq.permute(0, 3, 1, 2)), vq
        for step in range(a.steps):
            x = xtr[bidx(len(xtr))]
            xr, vq = recon(x)
            rl = F.mse_loss(xr, x)
            loss = rl + vq
            opt.zero_grad()
            loss.backward()
            opt.step()
            logl(step, loss)
            if run.out_of_time():
                break
        with torch.no_grad():
            val = float(torch.cat([((recon(xte[i:i + 512])[0] - xte[i:i + 512]) ** 2).flatten(1).mean(1)
                                   for i in range(0, len(xte), 512)]).mean())
            ref = float(((xte - xtr.mean(0, keepdim=True)) ** 2).mean())
        metric = "test reconstruction MSE"
    # ============================================================== PixelCNN
    elif m == "pixelcnn":
        q = lambda x: (to16(x) * 15.999).long().clamp(0, 15)          # noqa: E731
        qtr, qte = q(xtr), q(xte)
        hist = torch.stack([torch.bincount(qtr[:, 0].flatten(1)[:, j], minlength=16) for j in range(256)]).float() + 1
        lp = (hist / hist.sum(1, keepdim=True)).log()
        ref = float(-lp.gather(1, qte[:, 0].flatten(1).T).mean())
        layers = [MaskedConv("A", 1, 64, 7, padding=3), nn.ReLU()]
        for _ in range(5):
            layers += [MaskedConv("B", 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()]
        net = nn.Sequential(*layers, nn.Conv2d(64, 16, 1)).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for step in range(a.steps):
            x = qtr[bidx(len(qtr))]
            loss = F.cross_entropy(net(x.float() / 15), x[:, 0])
            opt.zero_grad()
            loss.backward()
            opt.step()
            logl(step, loss)
            if run.out_of_time():
                break
        net.eval()
        with torch.no_grad():
            val = float(torch.cat([F.cross_entropy(net(qte[i:i + 512].float() / 15), qte[i:i + 512, 0],
                                                   reduction="none").flatten(1).mean(1)
                                   for i in range(0, len(qte), 512)]).mean())
        metric = "test NLL (nats / pixel, 16 levels)"
    # ============================================================== flows
    else:
        def prep(x, g=None):
            v = to16(x).flatten(1)
            return v + torch.rand(v.shape, device=v.device, generator=g) / 256
        g = torch.Generator(device=dev).manual_seed(1)
        vtr, vte = prep(xtr, g), prep(xte, g)
        mu, sd = vtr.mean(0), vtr.std(0).clamp_min(1e-3)
        ref = float((0.5 * ((vte - mu) / sd) ** 2 + sd.log() + 0.5 * math.log(2 * math.pi)).mean())
        flow = Flow(m, vtr.shape[1]).to(dev)
        opt = torch.optim.Adam(flow.parameters(), 1e-4 if m != "nice" else 1e-3)
        std = lambda v: (v - mu) / sd                                   # noqa: E731
        for step in range(a.steps):
            v = vtr[bidx(len(vtr))]
            loss = flow.nll(std(v)).mean() + float(sd.log().mean())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 10.0)
            opt.step()
            logl(step, loss)
            if run.out_of_time():
                break
        flow.eval()
        with torch.no_grad():
            val = float(torch.cat([flow.nll(std(vte[i:i + 1024])) for i in range(0, len(vte), 1024)]).mean()
                        + sd.log().mean())
        metric = "test NLL (nats / dim, 16 x 16 dequantised)"
        notes += "; inputs standardised with the train mean / std (the Jacobian is added back)"
    conv = loss_decreased(run)
    ok = conv and val < ref and math.isfinite(val)
    reason = "converged, below the independent-pixel reference" if ok else \
        ("no loss decrease" if not conv else "not below the independent-pixel reference")
    if m == "vqvae":
        reason = reason.replace("independent-pixel reference", "mean-image reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, notes + f"; {step + 1} steps")


if __name__ == "__main__":
    main()
