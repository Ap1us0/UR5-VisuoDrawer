"""Native PyTorch Language-Conditioned ACT (Dual RGB + Proprio + Natural Language Transformer)."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .act import _sinusoidal_pos_emb
from .vision_encoder import DualCameraEncoder


@dataclass
class LangACTConfig:
    proprio_dim: int = 14
    action_dim: int = 4
    chunk_size: int = 16
    image_size: int = 128
    vocab_size: int = 32
    max_text_len: int = 12
    d_model: int = 256
    nhead: int = 4
    num_enc_layers: int = 3
    num_dec_layers: int = 4
    dim_feedforward: int = 512
    latent_dim: int = 32
    kl_weight: float = 10.0
    dropout: float = 0.1


class TextTransformerEncoder(nn.Module):
    """Lightweight 2-layer Transformer text encoder producing a single language conditioning token."""

    def __init__(self, vocab_size: int, max_len: int, d_model: int, nhead: int = 4) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """text_tokens: (B, L) int64 -> pooled language embedding (B, d_model)."""
        pad_mask = text_tokens == 0
        x = self.token_emb(text_tokens) + self.pos_emb[:, : text_tokens.shape[1]]
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.norm(pooled)


class LangACTPolicy(nn.Module):
    """Language-Conditioned Action Chunking with Transformers."""

    def __init__(self, cfg: LangACTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.vision = DualCameraEncoder(feat_dim=d, image_size=cfg.image_size)
        self.text_encoder = TextTransformerEncoder(cfg.vocab_size, cfg.max_text_len, d, nhead=cfg.nhead)
        self.proprio_proj = nn.Sequential(nn.Linear(cfg.proprio_dim, d), nn.LayerNorm(d), nn.SiLU())

        # FiLM modulation of visual features by language embedding (strongly sharpens target object selection)
        self.lang_to_film = nn.Linear(d, d * 4)

        # CVAE posterior encoder
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.cvae_action_proj = nn.Linear(cfg.action_dim, d)
        self.cvae_proprio_proj = nn.Linear(cfg.proprio_dim, d)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout, batch_first=True
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=2)
        self.latent_head = nn.Linear(d, cfg.latent_dim * 2)
        self.latent_to_d = nn.Linear(cfg.latent_dim, d)

        # Policy Transformer Encoder: tokens [z, lang, proprio, front_cam, wrist_cam]
        self.obs_pos_emb = nn.Parameter(torch.randn(1, 5, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_enc_layers)

        # Policy Transformer Decoder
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
        text_tokens: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = proprio.shape[0]
        if actions is not None:
            z, mu, logvar = self._encode_latent(proprio, actions)
        else:
            z = torch.zeros(b, self.cfg.latent_dim, device=proprio.device, dtype=proprio.dtype)
            mu = logvar = None

        f_front, f_wrist = self.vision(front_rgb, wrist_rgb)
        lang_emb = self.text_encoder(text_tokens)

        # Apply FiLM language modulation to visual tokens
        sf, bf, sw, bw = self.lang_to_film(lang_emb).chunk(4, dim=-1)
        f_front = f_front * (1.0 + sf) + bf
        f_wrist = f_wrist * (1.0 + sw) + bw

        tok_z = self.latent_to_d(z).unsqueeze(1)
        tok_l = lang_emb.unsqueeze(1)
        tok_p = self.proprio_proj(proprio).unsqueeze(1)
        tokens = torch.cat([tok_z, tok_l, tok_p, f_front.unsqueeze(1), f_wrist.unsqueeze(1)], dim=1)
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
    def predict_chunk(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        proprio: torch.Tensor,
        text_tokens: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(front_rgb, wrist_rgb, proprio, text_tokens, actions=None)["pred_actions"]
