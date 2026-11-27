"""Native PyTorch Visuomotor Diffusion Policy (Chi et al. RSS 2023) with 1D Conditional U-Net & DDIM sampling."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vision_encoder import DualCameraEncoder


@dataclass
class DiffusionConfig:
    proprio_dim: int = 14
    action_dim: int = 4
    obs_horizon: int = 2
    pred_horizon: int = 16
    image_size: int = 128
    vision_feat_dim: int = 128
    down_dims: tuple[int, int, int] = (128, 256, 384)
    diffusion_step_embed_dim: int = 128
    num_train_timesteps: int = 100
    num_inference_steps: int = 12


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000.0) / (half - 1)
        emb = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -emb)
        emb = x.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels: int, out_channels: int, kernel_size: int = 3, n_groups: int = 8) -> None:
        super().__init__()
        g = min(n_groups, out_channels)
        while out_channels % g != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(g, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                Conv1dBlock(in_channels, out_channels, kernel_size),
                Conv1dBlock(out_channels, out_channels, kernel_size),
            ]
        )
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_channels * 2))
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        scale, bias = self.cond_encoder(cond).unsqueeze(-1).chunk(2, dim=1)
        out = out * (1.0 + scale) + bias
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """1D U-Net denoising action sequences conditioned on global observation & diffusion timestep."""

    def __init__(self, input_dim: int, global_cond_dim: int, diffusion_step_embed_dim: int = 128, down_dims: tuple[int, int, int] = (128, 256, 384)) -> None:
        super().__init__()
        self.step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 2),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 2, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + global_cond_dim
        all_dims = [input_dim, *down_dims]

        self.down_modules = nn.ModuleList()
        for idx, (d_in, d_out) in enumerate(zip(all_dims[:-1], all_dims[1:])):
            is_last = idx == len(down_dims) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(d_in, d_out, cond_dim),
                        ConditionalResidualBlock1D(d_out, d_out, cond_dim),
                        nn.Conv1d(d_out, d_out, 3, stride=2, padding=1) if not is_last else nn.Identity(),
                    ]
                )
            )

        mid_dim = down_dims[-1]
        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim),
                ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim),
            ]
        )

        self.up_modules = nn.ModuleList()
        for idx, (d_in, d_out) in enumerate(zip(reversed(down_dims[1:]), reversed(down_dims[:-1]))):
            self.up_modules.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose1d(d_in, d_out, 4, stride=2, padding=1),
                        ConditionalResidualBlock1D(d_out * 2, d_out, cond_dim),
                        ConditionalResidualBlock1D(d_out, d_out, cond_dim),
                    ]
                )
            )

        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0]),
            nn.Conv1d(down_dims[0], input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        """sample: (B, T, action_dim) -> predicted noise (B, T, action_dim)."""
        x = sample.transpose(1, 2)  # (B, C, T)
        t_emb = self.step_encoder(timestep)
        cond = torch.cat([t_emb, global_cond], dim=-1)

        skips = []
        for res1, res2, down in self.down_modules:
            x = res1(x, cond)
            x = res2(x, cond)
            skips.append(x)
            x = down(x)

        for mid in self.mid_modules:
            x = mid(x, cond)

        # Pop deepest skip (not downsampled) before upsampling loop
        deep_skip = skips.pop()
        x = x + deep_skip
        for up, res1, res2 in self.up_modules:
            x = up(x)
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = res1(x, cond)
            x = res2(x, cond)

        x = self.final_conv(x)
        return x.transpose(1, 2)


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999).float()


class DiffusionPolicy(nn.Module):
    """End-to-end visuomotor Diffusion Policy with DDPM training and fast DDIM inference."""

    def __init__(self, cfg: DiffusionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision = DualCameraEncoder(feat_dim=cfg.vision_feat_dim, image_size=cfg.image_size)
        per_step_cond = self.vision.out_dim + cfg.proprio_dim
        global_cond_dim = per_step_cond * cfg.obs_horizon

        self.noise_pred_net = ConditionalUnet1D(
            input_dim=cfg.action_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=cfg.diffusion_step_embed_dim,
            down_dims=cfg.down_dims,
        )

        betas = _cosine_beta_schedule(cfg.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def _encode_obs(self, front_rgb: torch.Tensor, wrist_rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """
        front_rgb, wrist_rgb: (B, To, 3, H, W)
        proprio: (B, To, proprio_dim)
        """
        b, to, c, h, w = front_rgb.shape
        f_front, f_wrist = self.vision(front_rgb.reshape(b * to, c, h, w), wrist_rgb.reshape(b * to, c, h, w))
        vis = torch.cat([f_front, f_wrist], dim=-1).reshape(b, to, -1)
        cond = torch.cat([vis, proprio], dim=-1).reshape(b, -1)
        return cond

    def compute_loss(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        proprio: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b = actions.shape[0]
        cond = self._encode_obs(front_rgb, wrist_rgb, proprio)
        noise = torch.randn_like(actions)
        t = torch.randint(0, self.cfg.num_train_timesteps, (b,), device=actions.device, dtype=torch.long)

        s_a = self.sqrt_alphas_cumprod[t].view(b, 1, 1)
        s_om = self.sqrt_one_minus_alphas_cumprod[t].view(b, 1, 1)
        noisy_actions = s_a * actions + s_om * noise

        pred_noise = self.noise_pred_net(noisy_actions, t, cond)
        loss = F.mse_loss(pred_noise, noise)
        return {"loss": loss}

    @torch.no_grad()
    def predict_chunk(self, front_rgb: torch.Tensor, wrist_rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Deterministic DDIM sampling from pure Gaussian noise -> (B, pred_horizon, action_dim)."""
        b = proprio.shape[0]
        device = proprio.device
        cond = self._encode_obs(front_rgb, wrist_rgb, proprio)

        x = torch.randn(b, self.cfg.pred_horizon, self.cfg.action_dim, device=device)
        step_indices = torch.linspace(
            self.cfg.num_train_timesteps - 1, 0, self.cfg.num_inference_steps, device=device
        ).long()

        for i, t_val in enumerate(step_indices):
            t_batch = torch.full((b,), int(t_val.item()), device=device, dtype=torch.long)
            eps = self.noise_pred_net(x, t_batch, cond)

            alpha_t = self.alphas_cumprod[t_val]
            x0_pred = (x - torch.sqrt(1.0 - alpha_t) * eps) / torch.sqrt(alpha_t)
            x0_pred = torch.clamp(x0_pred, -4.0, 4.0)

            if i == len(step_indices) - 1:
                x = x0_pred
            else:
                t_prev = step_indices[i + 1]
                alpha_prev = self.alphas_cumprod[t_prev]
                x = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1.0 - alpha_prev) * eps

        return x
