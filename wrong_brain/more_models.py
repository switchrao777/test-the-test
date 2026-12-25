"""The wrong-driver test on two more published EEG models, LaBraM and BIOT.

LaBraM (Jiang et al., ICLR 2024) and BIOT (Yang et al., NeurIPS 2023) were pretrained on large
EEG collections, and both are MIT licensed. Their weights stay frozen, as in foundation.py.

Rules, fixed on 24 Dec 2026 before either model was run on any driver:
  1. Input as the authors describe, at 200 Hz. LaBraM: 1 s patches, microvolts divided by 100,
     all 30 channels by name. BIOT: the 16 channel pairs it was trained on, each divided by the
     95th percentile of its absolute value in that window, in 1 s frames that overlap by half.
  2. The embedding is the output of the last transformer layer, averaged over all tokens
     (for LaBraM, all but its class token).
  3. Everything after that is foundation.py's: 20 principal components, then the same tests.
  4. Both are reported whatever they show. Prediction: the usual test is again far above 5%.

    python more_models.py labram labram-base.pth windows_folder data              # data_labram/
    python more_models.py biot EEG-PREST-16-channels.ckpt windows_folder data     # data_biot/
    python stress.py --data data_labram
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from foundation import save

# where LaBraM keeps each channel's position (0 is its class token)
SEAT = dict(FP1=1, FP2=3, F7=16, F3=18, FZ=20, F4=22, F8=24, FT7=27, FC3=29, FCZ=31, FC4=33, FT8=35, C3=40, CZ=42,
            C4=44, TP7=49, CP3=51, CPZ=53, CP4=55, TP8=57, P3=62, PZ=64, P4=66, O1=81, OZ=82, O2=83, T3=89, T5=90, T4=91, T6=92)
PAIRS = ("FP1-F7 F7-T3 T3-T5 T5-O1 FP2-F8 F8-T4 T4-T6 T6-O2 "          # T3, T4, T5 and T6 are the older
         "FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 C4-P4 P4-O2").split()  # names of T7, T8, P7 and P8


def parts(**kw):
    """Named parts, nested the way the published weights name them."""
    return nn.ModuleDict(kw)


class Labram(nn.Module):
    def __init__(self):
        super().__init__()
        norm = lambda n: nn.LayerNorm(n, eps=1e-6)
        self.cls_token, self.pos_embed, self.time_embed = (nn.Parameter(torch.zeros(1, n, 200)) for n in (1, 129, 16))
        self.patch_embed = parts(conv1=nn.Conv2d(1, 8, (1, 15), (1, 8), (0, 7)), norm1=nn.GroupNorm(4, 8),
                                 conv2=nn.Conv2d(8, 8, (1, 3), padding=(0, 1)), norm2=nn.GroupNorm(4, 8),
                                 conv3=nn.Conv2d(8, 8, (1, 3), padding=(0, 1)), norm3=nn.GroupNorm(4, 8))
        self.blocks = nn.ModuleList(parts(
            norm1=norm(200), norm2=norm(200), mlp=parts(fc1=nn.Linear(200, 800), fc2=nn.Linear(800, 200)),
            attn=parts(qkv=nn.Linear(200, 600, bias=False), q_norm=norm(20), k_norm=norm(20),
                       proj=nn.Linear(200, 200))) for _ in range(12))
        for b in self.blocks:
            b.gamma_1, b.gamma_2 = nn.Parameter(torch.ones(200)), nn.Parameter(torch.ones(200))

    def forward(self, x, seats):                 # windows x channels x patches x 200 samples
        b, c, p, n = x.shape
        x = x.reshape(b, 1, c * p, n)
        for k in "123":
            x = F.gelu(self.patch_embed["norm" + k](self.patch_embed["conv" + k](x)))
        x = x.permute(0, 2, 3, 1).reshape(b, c * p, 200)
        x = x + self.pos_embed[:, seats].repeat_interleave(p, 1) + self.time_embed[:, :p].repeat(1, c, 1)
        x = torch.cat([(self.cls_token + self.pos_embed[:, :1]).expand(b, -1, -1), x], 1)
        for m in self.blocks:
            a = m["attn"]
            q, k, v = a["qkv"](m["norm1"](x)).reshape(b, -1, 3, 10, 20).permute(2, 0, 3, 1, 4)
            h = F.scaled_dot_product_attention(a["q_norm"](q), a["k_norm"](k), v)
            x = x + m.gamma_1 * a["proj"](h.transpose(1, 2).reshape(b, -1, 200))
            x = x + m.gamma_2 * m["mlp"]["fc2"](F.gelu(m["mlp"]["fc1"](m["norm2"](x))))
        return x[:, 1:].mean(1)


class Biot(nn.Module):
    def __init__(self):
        super().__init__()
        line = lambda: nn.Linear(256, 256, bias=False)
        self.index = nn.Parameter(torch.arange(16), requires_grad=False)
        self.channel_tokens = nn.Embedding(16, 256)
        self.patch_embedding = parts(projection=nn.Linear(101, 256))
        self.positional_encoding = nn.Module()
        self.positional_encoding.register_buffer("pe", torch.zeros(1, 1000, 256))
        self.transformer = parts(layers=parts(layers=nn.ModuleList(nn.ModuleList([
            parts(norm=nn.LayerNorm(256), fn=parts(to_q=line(), to_k=line(), to_v=line(), to_out=nn.Linear(256, 256))),
            parts(norm=nn.LayerNorm(256), fn=parts(fn=parts(w1=nn.Linear(256, 1024), w2=nn.Linear(1024, 256))))])
            for _ in range(4))))

    def forward(self, x):                        # windows x 16 pairs x samples
        e = self.patch_embedding["projection"](torch.fft.rfft(x.unfold(2, 200, 100)).abs())
        e = e + self.channel_tokens(self.index)[None, :, None] + self.positional_encoding.pe[:, None, :e.shape[2]]
        x = e.flatten(1, 2)
        for attend, feed in self.transformer["layers"]["layers"]:
            h, f = attend["norm"](x), attend["fn"]
            q, k, v = (f[n](h).unflatten(2, (8, 32)).transpose(1, 2) for n in ("to_q", "to_k", "to_v"))
            h = q.softmax(-1) * 32 ** -0.5 @ (k.softmax(-2).transpose(2, 3) @ v)      # linear attention
            x = x + f["to_out"](h.transpose(1, 2).flatten(2))
            x = x + feed["fn"]["fn"]["w2"](F.gelu(feed["fn"]["fn"]["w1"](feed["norm"](x))))
        return x.mean(1)


def read(kind, path):
    """The published weights, loaded without running any code from the file. Every weight must fit."""
    if kind == "labram":
        scalar = (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")
        torch.serialization.add_safe_globals([argparse.Namespace, np.dtype, scalar, type(np.dtype("float64"))])
    W, model = torch.load(path, map_location="cpu", weights_only=True), Labram() if kind == "labram" else Biot()
    if kind == "labram":                         # drop what was only used during pretraining
        W = {k[8:]: v for k, v in W["model"].items() if k.startswith("student.")
             and not k.startswith(("student.mask_token", "student.norm.", "student.lm_head."))}
    model.load_state_dict(W, strict=True)
    return model.eval()


@torch.no_grad()
def embed(kind, model, W, names, dev):
    if kind == "labram":
        x, seats = W.astype(np.float32).reshape(*W.shape[:2], -1, 200) / 100, [SEAT[n] for n in names]
        go = lambda v: model(v, seats)
    else:
        a, b = zip(*(p.split("-") for p in PAIRS))
        x = W[:, [names.index(n) for n in a]].astype(np.float32) - W[:, [names.index(n) for n in b]].astype(np.float32)
        x, go = x / (np.quantile(np.abs(x), 0.95, axis=2, keepdims=True) + 1e-8), model
    return np.concatenate([go(torch.tensor(x[k:k + 64], device=dev, dtype=torch.float32)).cpu().numpy()
                           for k in range(0, len(x), 64)])


def main(kind, weights, windows, table):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = read(kind, weights).to(dev)
    save(kind, lambda W, names: embed(kind, model, W, names, dev), windows, table)


if __name__ == "__main__":
    main(*sys.argv[1:5])
