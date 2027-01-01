#!/usr/bin/env python3
"""model.py — mali Transformer text encoder + JEPA/EMA wrapper (BHS).

Arhitektura (default):
  token embedding 65536 x 384  (+ learned positional, max_len 160)
  6 x TransformerEncoderLayer (pre-norm, GELU, ffn 1536, heads 6, dropout 0.1)
  LayerNorm + mean pooling (bez paddinga) + L2 normalize
  ~ 35.9M parametara (bez tied weights; embedding 25.2M + 6 slojeva 10.6M)

Opcije: hidden=512, layers=8, heads=8, ffn=2048 -> ~58.8M parametara.
"""
from dataclasses import dataclass, asdict
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncoderConfig:
    vocab_size: int = 65536
    hidden: int = 384
    layers: int = 6
    heads: int = 6
    ffn: int = 1536
    max_len: int = 160
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class TextEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.hidden, padding_idx=0)
        self.pos = nn.Embedding(cfg.max_len, cfg.hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden, nhead=cfg.heads, dim_feedforward=cfg.ffn,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=cfg.layers,
                                         norm=nn.LayerNorm(cfg.hidden),
                                         enable_nested_tensor=False)
        self.apply(self._init_weights)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok.weight[0].zero_()
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids [B, T] (pad id = 0) -> L2-normalizovani embedding [B, H]."""
        B, T = input_ids.shape
        T = min(T, self.cfg.max_len)
        ids = input_ids[:, :T]
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.tok(ids) + self.pos(pos)
        pad_mask = ids.eq(0)
        # sigurnost: red koji je sav pad ne smije dati NaN u softmaxu
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        h = self.enc(x, src_key_padding_mask=pad_mask)
        keep = (~pad_mask).unsqueeze(-1).to(h.dtype)
        pooled = (h * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, p=2, dim=-1)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class JepaWrapper(nn.Module):
    """Online encoder + EMA target encoder + predictor (za --mode jepa)."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.online = TextEncoder(cfg)
        self.target = copy.deepcopy(self.online)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.hidden),
        )
        self.cfg = cfg

    def encode_online(self, ids, predict=False):
        z = self.online(ids)
        if predict:
            z = F.normalize(self.predictor(z), p=2, dim=-1)
        return z

    @torch.no_grad()
    def encode_target(self, ids):
        return self.target(ids)

    @torch.no_grad()
    def ema_update(self, decay: float):
        for pt, po in zip(self.target.parameters(), self.online.parameters()):
            pt.mul_(decay).add_(po.detach(), alpha=1.0 - decay)


def build_encoder_from_ckpt(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EncoderConfig.from_dict(ck["config"])
    enc = TextEncoder(cfg)
    state = ck.get("encoder") or ck.get("state_dict") or ck
    # podrzi slucaj da su kljucevi online.*
    if any(k.startswith("online.") for k in state.keys()):
        state = {k[len("online."):]: v for k, v in state.items() if k.startswith("online.")}
    missing, unexpected = enc.load_state_dict(state, strict=False)
    enc.to(device).eval()
    return enc, ck
