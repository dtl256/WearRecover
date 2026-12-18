"""WearRecover network: within-day then between-day attention over 15-min patches of an incomplete week,
returning monotone quantiles of mean daily steps and peak 30-min cadence above their observed floors."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STEP_SCALE, CAD_SCALE = 1000.0, 10.0


class WearRecover(nn.Module):
    def __init__(self, n_patch_feat, n_scalar, n_q, d=128, heads=4, intra=4, inter=2, dropout=0.1):
        super().__init__()
        self.n_q = n_q
        self.inp = nn.Linear(n_patch_feat, d)
        self.tod = nn.Embedding(96, d)
        self.day = nn.Embedding(7, d)
        enc = lambda n: nn.TransformerEncoder(  # noqa: E731
            nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True), n)
        self.intra, self.inter = enc(intra), enc(inter)
        self.scal = nn.Sequential(nn.Linear(n_scalar, d), nn.GELU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, 2 * n_q))

    def forward(self, patches, scalars, floors):
        B, D, P, _ = patches.shape
        h = self.inp(patches) + self.tod.weight[None, None] + self.day.weight[None, :, None]
        h = self.intra(h.reshape(B * D, P, -1)).reshape(B, D, P, -1)
        h = self.inter(h.permute(0, 2, 1, 3).reshape(B * P, D, -1)).reshape(B, P, D, -1)
        z = torch.cat([h.mean((1, 2)), self.scal(scalars)], -1)
        raw = self.head(z).reshape(B, 2, self.n_q)
        inc = torch.cumsum(F.softplus(raw), -1)
        steps = floors[:, :1] + STEP_SCALE * inc[:, 0]
        cad = floors[:, 1:] + CAD_SCALE * inc[:, 1]
        return steps, cad


def pinball(pred, y, qs):
    e = y[:, None] - pred
    return torch.maximum(qs * e, (qs - 1) * e).mean()


@torch.no_grad()
def predict(model, patches, scalars, floors, device, batch=512):
    model.eval()
    S, C = [], []
    for a in range(0, len(patches), batch):
        t = [torch.as_tensor(v[a:a + batch], device=device) for v in (patches, scalars, floors)]
        s, c = model(*t)
        S.append(s.cpu().numpy())
        C.append(c.cpu().numpy())
    return np.concatenate(S), np.concatenate(C)
