"""Pretrained Open-Vocabulary CLIP-VLA Policy (Frozen CLIP-ViT-B/32 Text VLM + FiLM Dual-Cam SpatialSoftmax + Action Chunking Expert)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer

from .act import _sinusoidal_pos_emb
from .vision_encoder import DualCameraEncoder


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HF_CACHE_DIR = PROJECT_ROOT / ".hf_cache"


@dataclass
class CLIPVLAConfig:
    clip_model_name: str = "openai/clip-vit-base-patch32"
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


def load_clip_text_components(model_name: str = "openai/clip-vit-base-patch32") -> tuple[CLIPTokenizer, CLIPTextModel]:
    """Load pretrained CLIP tokenizer & text encoder from local D: cache (with hf-mirror fallback)."""
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    try:
        tokenizer = CLIPTokenizer.from_pretrained(model_name, cache_dir=str(HF_CACHE_DIR))
        text_model = CLIPTextModel.from_pretrained(model_name, cache_dir=str(HF_CACHE_DIR))
    except Exception:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        tokenizer = CLIPTokenizer.from_pretrained(model_name, cache_dir=str(HF_CACHE_DIR))
        text_model = CLIPTextModel.from_pretrained(model_name, cache_dir=str(HF_CACHE_DIR))
    return tokenizer, text_model


class CLIPVLAPolicy(nn.Module):
    """Open-vocabulary Vision-Language-Action policy:
    - Frozen pretrained CLIP text backbone (512-D semantic space trained on 400M image-text pairs)
    - FiLM visual modulation + Dual-camera GroupNorm ResNet18 + SpatialSoftmax
    - CVAE + Transformer Action Chunking Expert (K=16)
    """

    def __init__(self, cfg: CLIPVLAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.vision = DualCameraEncoder(feat_dim=d, image_size=cfg.image_size)
        self.proprio_proj = nn.Sequential(nn.Linear(cfg.proprio_dim, d), nn.LayerNorm(d), nn.SiLU())

        # Project 512-D normalized CLIP text embedding -> d_model + FiLM visual modulation
        self.lang_proj = nn.Sequential(
            nn.Linear(512, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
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
        clip_text_emb: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        clip_text_emb: (B, 512) L2-normalized pretrained CLIP text embedding
        """
        b = proprio.shape[0]
        if actions is not None:
            z, mu, logvar = self._encode_latent(proprio, actions)
        else:
            z = torch.zeros(b, self.cfg.latent_dim, device=proprio.device, dtype=proprio.dtype)
            mu = logvar = None

        f_front, f_wrist = self.vision(front_rgb, wrist_rgb)
        lang_emb = self.lang_proj(clip_text_emb)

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
        clip_text_emb: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(front_rgb, wrist_rgb, proprio, clip_text_emb, actions=None)["pred_actions"]


class CLIPTextEmbedder:
    """Fast cached helper turning arbitrary open-vocabulary English strings into L2-normalized 512-D CLIP embeddings."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: torch.device | str = "cuda:0") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer, self.text_model = load_clip_text_components(model_name)
        self.text_model = self.text_model.to(self.device).eval()
        for p in self.text_model.parameters():
            p.requires_grad_(False)
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        key = text.strip().lower()
        if key not in self._cache:
            inputs = self.tokenizer([key], padding=True, truncation=True, return_tensors="pt").to(self.device)
            out = self.text_model(**inputs).pooler_output
            emb = F.normalize(out.float(), dim=-1)[0].cpu()
            self._cache[key] = emb
        return self._cache[key]
