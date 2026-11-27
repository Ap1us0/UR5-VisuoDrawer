"""Native PyTorch Action Chunking with Transformers (ACT, Zhao et al. RSS 2023)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vision_encoder import DualCameraEncoder


@dataclass
class ACTConfig:
    proprio_dim: int = 14
    action_dim: int = 4
    chunk_size: int = 16
    image_size: int = 128
    d_model: int = 256
    nhead: int = 4
    num_enc_layers: int = 3
    num_dec_layers: int = 4
    dim_feedforward: int = 512
    latent_dim: int = 32
    kl_weight: float = 10.0
    dropout: float = 0.1


def _sinusoidal_pos_emb(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    emb = torch.zeros(length, dim, device=device, dtype=torch.float32)
    emb[:, 0::2] = torch.sin(pos * div)
    emb[:, 1::2] = torch.cos(pos * div)
    return emb


class ACTPolicy(nn.Module):
    """CVAE + Transformer Encoder-Decoder outputting K-step action chunks from dual RGB + proprio."""

    def __init__(self, cfg: ACTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.vision = DualCameraEncoder(feat_dim=d, image_size=cfg.image_size)
        self.proprio_proj = nn.Sequential(nn.Linear(cfg.proprio_dim, d), nn.LayerNorm(d), nn.SiLU())

        # CVAE posterior encoder: [CLS, proprio, a_1..a_K] -> (mu, logvar)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.cvae_action_proj = nn.Linear(cfg.action_dim, d)
        self.cvae_proprio_proj = nn.Linear(cfg.proprio_dim, d)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout, batch_first=True
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=2)
        self.latent_head = nn.Linear(d, cfg.latent_dim * 2)
        self.latent_to_d = nn.Linear(cfg.latent_dim, d)

        # Policy Transformer Encoder (tokens: [z, proprio, front_cam, wrist_cam])
        self.obs_pos_emb = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_enc_layers)

        # Policy Transformer Decoder (K learned action queries)
        self.query_embed = nn.Parameter(torch.randn(1, cfg.chunk_size, d) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_dec_layers)
        self.action_head = nn.Linear(d, cfg.action_dim)

    def _encode_latent(self, proprio: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, _ = actions.shape
        cls = self.cls_token.expand(b, -1, -1)
        p_tok = self.cvae_proprio_proj(proprio).unsqueeze(1)
        a_tok = self.cvae_action_proj(actions)
        seq = torch.cat([cls, p_tok, a_tok], dim=1)
        seq = seq + _sinusoidal_pos_emb(k + 2, self.cfg.d_model, seq.device).unsqueeze(0)
        h = self.cvae_encoder(seq)[:, 0]
        mu, logvar = self.latent_head(h).chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -6.0, 2.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar

    def forward(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        proprio: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        front_rgb, wrist_rgb: (B, 3, H, W) float in [0, 1]
        proprio: (B, proprio_dim) normalized
        actions: (B, K, action_dim) normalized (only during training)
        """
        b = proprio.shape[0]
        if actions is not None:
            z, mu, logvar = self._encode_latent(proprio, actions)
        else:
            z = torch.zeros(b, self.cfg.latent_dim, device=proprio.device, dtype=proprio.dtype)
            mu = logvar = None

        f_front, f_wrist = self.vision(front_rgb, wrist_rgb)
        tok_z = self.latent_to_d(z).unsqueeze(1)
        tok_p = self.proprio_proj(proprio).unsqueeze(1)
        tokens = torch.cat([tok_z, tok_p, f_front.unsqueeze(1), f_wrist.unsqueeze(1)], dim=1)
        tokens = tokens + self.obs_pos_emb
        memory = self.encoder(tokens)

        queries = self.query_embed.expand(b, -1, -1)
        dec_out = self.decoder(queries, memory)
        pred_actions = self.action_head(dec_out)

        out: dict[str, torch.Tensor] = {"pred_actions": pred_actions}
        if actions is not None and mu is not None and logvar is not None:
            l1_loss = F.l1_loss(pred_actions, actions)
            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            out["l1_loss"] = l1_loss
            out["kl_loss"] = kl_loss
            out["loss"] = l1_loss + self.cfg.kl_weight * kl_loss
        return out

    @torch.no_grad()
    def predict_chunk(self, front_rgb: torch.Tensor, wrist_rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.forward(front_rgb, wrist_rgb, proprio, actions=None)["pred_actions"]
