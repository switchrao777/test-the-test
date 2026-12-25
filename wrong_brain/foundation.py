"""The wrong-driver test on a published EEG foundation model.

CBraMod (Wang et al., ICLR 2025) was pretrained on a large public hospital EEG corpus. Its weights stay frozen
here: it turns the 3 s of brain activity before each lane drift into 200 numbers, and nothing
about reaction times goes into that step.

Rules, fixed on 24 Dec 2026 before the model was run on any driver:
  1. Input as the authors describe: 200 Hz, 1 s patches, microvolts divided by 100, all 30 channels.
  2. The embedding is the output of the last transformer layer, averaged over channels and patches.
  3. The first 20 principal components replace the 20 band powers (fitted on the brain data of
     that session alone), and every other rule of wrong_driver.py and stress.py stays the same.
  4. As a check that the weights matter, the same network with random weights is run too.

    python foundation.py weights.pth windows_folder data      # writes data_cbramod/ and data_untrained/
    python stress.py --data data_cbramod
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
D = 200


class Layer(nn.Module):
    """One criss-cross layer: half the width attends across channels, half across time."""

    def __init__(self):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(D // 2, 4, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(D // 2, 4, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)

    def forward(self, x):
        b, c, p, _ = x.shape
        h = self.norm1(x)
        s = h[..., :D // 2].transpose(1, 2).reshape(b * p, c, D // 2)
        t = h[..., D // 2:].reshape(b * c, p, D // 2)
        s = self.self_attn_s(s, s, s, need_weights=False)[0].view(b, p, c, D // 2).transpose(1, 2)
        t = self.self_attn_t(t, t, t, need_weights=False)[0].view(b, c, p, D // 2)
        x = x + torch.cat((s, t), 3)
        return x + self.linear2(nn.functional.gelu(self.linear1(self.norm2(x))))


class Patches(nn.Module):
    def __init__(self):
        super().__init__()
        self.positional_encoding = nn.Sequential(nn.Conv2d(D, D, (19, 7), padding=(9, 3), groups=D))
        self.mask_encoding = nn.Parameter(torch.zeros(D), requires_grad=False)
        conv = lambda i, k, s, q: [nn.Conv2d(i, 25, (1, k), stride=(1, s), padding=(0, q)), nn.GroupNorm(5, 25), nn.GELU()]
        self.proj_in = nn.Sequential(*conv(1, 49, 25, 24), *conv(25, 3, 1, 1), *conv(25, 3, 1, 1))
        self.spectral_proj = nn.Sequential(nn.Linear(D // 2 + 1, D))

    def forward(self, x):
        b, c, p, n = x.shape
        e = self.proj_in(x.reshape(b, 1, c * p, n)).permute(0, 2, 1, 3).reshape(b, c, p, D)
        e = e + self.spectral_proj(torch.fft.rfft(x, dim=-1, norm="forward").abs())
        return e + self.positional_encoding(e.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class CBraMod(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = Patches()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(Layer() for _ in range(12))
        self.proj_out = nn.Sequential(nn.Linear(D, D))

    def forward(self, x):
        x = self.patch_embedding(x)
        for layer in self.encoder.layers:
            x = layer(x)
        return x


@torch.no_grad()
def embed(model, W, dev):
    out = []
    for k in range(0, len(W), 64):
        x = torch.tensor(W[k:k + 64].astype(np.float32) / 100, device=dev)
        out.append(model(x.reshape(len(x), x.shape[1], 3, D)).mean((1, 2)).float().cpu().numpy())
    return np.concatenate(out)


def save(name, turn, windows, table):
    """Every session's windows -> embeddings -> 20 principal components, in {table}_{name}/."""
    out = HERE / f"{table}_{name}"
    out.mkdir(exist_ok=True)
    for f in sorted(Path(windows).glob("*.npz")):
        w, d = np.load(f), dict(np.load(HERE / table / f.name))
        assert np.allclose(w["t"], d["t"])
        Z = turn(w["W"], [str(n) for n in w["names"]]).astype(float)
        assert np.isfinite(Z).all(), f.name
        U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        np.savez(out / f.name, regions=U[:, :20] * s[:20], t=d["t"], rt=d["rt"],
                 kept=(s[:20] ** 2).sum() / (s ** 2).sum())
    print(name, len(list(out.glob("*.npz"))), "sessions, variance kept by 20 components (median)",
          round(float(np.median([np.load(g)["kept"] for g in out.glob("*.npz")])), 2), flush=True)


def main(weights, windows, table):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    trained, blank = CBraMod(), CBraMod()
    trained.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    for name, model in (("cbramod", trained), ("untrained", blank)):
        model.eval().to(dev)
        save(name, lambda W, names: embed(model, W, dev), windows, table)


if __name__ == "__main__":
    main(*sys.argv[1:4])
