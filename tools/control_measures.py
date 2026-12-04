# Copyright (2026) Christophe Pallier <christophe@pallier.org>
# Licensed under the Apache License, Version 2.0 (see LICENSE.txt).

"""Control measures for the analysis notebook: low-level image change, and
representation distances layer by layer.

Low level (saliency/lowlevel.csv, one row per variant):
  pixel_de_total  sum over the image of the CIE Lab colour difference (Delta E
                  76) between the original and the variant: how much the
                  image changes, in pixels x perceptual colour units
  pixel_de_mean   mean Delta E inside the changed region (how strong the
                  change is where it happens)
  lpips           LPIPS perceptual distance (Zhang et al., 2018; AlexNet),
                  original vs variant, 224x224
  sr_saliency     spectral-residual saliency (Hou & Zhang, 2007) of the
                  original on the object: mean on the object / mean over the
                  image (a classic bottom-up saliency map, no learning)

Layer by layer (saliency/layerwise_feat_dist.csv): 1 - cosine similarity of
the features of the original and of the variant, flattened (every position or
token), at each stage of ResNet-50 (layer1-4, pooled), and after each of the
12 blocks of ViT-B/16 (supervised) and DINO (self-supervised). Images resized
to 224x224 as in model_saliency.py.

Usage (from the repository root; needs torch, torchvision, timm, lpips, opencv):
  python tools/control_measures.py
"""

import csv
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
from stim import variant_rgb  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIDE = 224


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def spectral_residual(rgb):
    g = cv2.cvtColor(cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    f = np.fft.fft2(g)
    amp, phase = np.log(np.abs(f) + 1e-9), np.angle(f)
    residual = amp - cv2.blur(amp, (3, 3))
    s = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    s = cv2.GaussianBlur(s, (0, 0), 3)
    return cv2.resize(s, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def tensor(rgb, mean, std):
    x = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(x).to(DEV).permute(2, 0, 1)[None].float() / 255
    return (x - torch.tensor(mean, device=DEV).view(1, 3, 1, 1)) / torch.tensor(std, device=DEV).view(1, 3, 1, 1)


class Layers:
    """Collect flattened features after each stage / block."""

    def __init__(self, name):
        self.feats = []
        if name == "resnet50":
            self.net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval().to(DEV)
            self.mean, self.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            self.names = ["layer1", "layer2", "layer3", "layer4", "pooled"]
            for m in (self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4, self.net.avgpool):
                m.register_forward_hook(lambda mod, i, o: self.feats.append(o.detach().flatten(1)))
        else:
            tname = {"vit": "vit_base_patch16_224.augreg2_in21k_ft_in1k", "dino": "vit_base_patch16_224.dino"}[name]
            self.net = timm.create_model(tname, pretrained=True).eval().to(DEV)
            cfg = self.net.pretrained_cfg
            self.mean, self.std = cfg["mean"], cfg["std"]
            self.names = [f"block{k + 1:02d}" for k in range(len(self.net.blocks))]
            for b in self.net.blocks:
                b.register_forward_hook(lambda mod, i, o: self.feats.append(o.detach().flatten(1)))

    @torch.no_grad()
    def __call__(self, rgb):
        self.feats = []
        self.net(tensor(rgb, self.mean, self.std))
        return list(self.feats)


def main():
    manifest = list(csv.DictReader(open(HERE / "stimuli/manifest.csv")))
    lp = lpips.LPIPS(net="alex", verbose=False).to(DEV)

    def lp_tensor(rgb):
        x = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(x).to(DEV).permute(2, 0, 1)[None].float() / 127.5 - 1

    models = {n: Layers(n) for n in ("resnet50", "vit", "dino")}
    low, layer_rows = [], []
    cur, orig, cache = None, None, {}
    for v in manifest:
        s = v["scene"]
        if s != cur:
            cur = s
            orig = cv2.cvtColor(cv2.imread(str(HERE / "stimuli" / s / "original.jpg")), cv2.COLOR_BGR2RGB)
            cache = {n: m(orig) for n, m in models.items()}
            orig_lab, orig_lp, sr = lab(orig), lp_tensor(orig), spectral_residual(orig)
        var = variant_rgb(s, v["variant"])
        de = np.linalg.norm(lab(var) - orig_lab, axis=2)
        region = cv2.imread(str(HERE / "stimuli" / s / f"{v['variant']}_region.png"), cv2.IMREAD_GRAYSCALE) < 128
        mask = cv2.imread(str(HERE / "stimuli" / s / f"{v['variant']}_mask.png"), cv2.IMREAD_GRAYSCALE) < 128
        with torch.no_grad():
            d_lp = float(lp(orig_lp, lp_tensor(var)))
        low.append({"scene": s, "variant": v["variant"],
                    "pixel_de_total": round(float(de.sum()), 1),
                    "pixel_de_mean": round(float(de[region].mean()), 4),
                    "lpips": round(d_lp, 6),
                    "sr_saliency": round(float(sr[mask].mean() / (sr.mean() + 1e-12)), 5)})
        for n, m in models.items():
            for lname, f0, f1 in zip(m.names, cache[n], m(var)):
                layer_rows.append({"scene": s, "variant": v["variant"], "model": n, "layer": lname,
                                   "feat_dist": round(float(1 - F.cosine_similarity(f0, f1)[0]), 7)})
    for path, rows in ((HERE / "saliency/lowlevel.csv", low), (HERE / "saliency/layerwise_feat_dist.csv", layer_rows)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
