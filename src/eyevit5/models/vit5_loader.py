"""ViT-5 Small backbone loader with import fallbacks for modern timm.

Adapted from https://github.com/wangf3014/ViT-5 (commit b7b0796)
Original model logic is UNCHANGED; only imports are patched for
compatibility with timm >= 0.9.x / 1.x.

Known issues handled:
- F.dropout not imported in original (use drop_rate=0)
- timm.models.layers → timm.layers fallback
- rope.py .cuda() → device-agnostic
- register_model decorator removed (not needed)

Deviation from proposal: logged in DEVIATIONS.md
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from functools import partial

# --- timm import fallbacks for compatibility ---
try:
    from timm.models.vision_transformer import Mlp, PatchEmbed, _cfg
except ImportError:
    from timm.layers import Mlp, PatchEmbed
    _cfg = None

try:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:
    from timm.layers import DropPath, to_2tuple, trunc_normal_

# --- RoPE (device-agnostic version) ---
from math import pi
import math
import numpy as np
from einops import rearrange, repeat
import torch.nn.functional as F


def broadcat(freqss, dim=-1):
    num_freqss = len(freqss)
    shape_lens = set(list(map(lambda t: len(t.shape), freqss)))
    assert len(shape_lens) == 1
    shape_len = list(shape_lens)[0]
    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*map(lambda t: list(t.shape), freqss)))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]
    assert all([*map(lambda t: len(set(t[1])) <= 2, expandable_dims)])
    max_dims = list(map(lambda t: (t[0], max(t[1])), expandable_dims))
    expanded_dims = list(map(lambda t: (t[0], (t[1],) * num_freqss), max_dims))
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*map(lambda t: t[1], expanded_dims)))
    freqss = list(map(lambda t: t[0].expand(*t[1]), zip(freqss, expandable_shapes)))
    return torch.cat(freqss, dim=dim)


def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, '... d r -> ... (d r)')


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim, pt_seq_len=14, custom_freqs=None, freqs_for='lang',
                 theta=10000, max_freq=10, num_freqs=1):
        super().__init__()
        if custom_freqs:
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')
        self.pt_seq_len = pt_seq_len
        self.register_buffer("freqs", freqs)

    def forward(self, x):
        ft_seq_len = int(np.sqrt(x.shape[1]))
        # Device-agnostic: use x.device instead of .cuda()
        t = torch.arange(ft_seq_len, device=x.device, dtype=x.dtype) / ft_seq_len * self.pt_seq_len
        freqs = torch.einsum('..., f -> ... f', t, self.freqs)
        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
        freqs_cos = freqs.cos().view(-1, 1, freqs.shape[-1])
        freqs_sin = freqs.sin().view(-1, 1, freqs.shape[-1])
        return x * freqs_cos + rotate_half(x) * freqs_sin


# --- Model classes (logic unchanged from original repo) ---

class Attention(nn.Module):
    """Multi-head attention with optional RoPE and QK-norm.
    Original: https://github.com/wangf3014/ViT-5/blob/main/models_vit5.py
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0., flash=True,
                 rope_size=0, rope_reg_size=0, num_registers=0,
                 reg_theta=10000, qk_norm=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.flash = flash
        self.num_registers = num_registers
        self.rope = VisionRotaryEmbedding(head_dim // 2, rope_size) if rope_size > 0 else None
        self.rope_reg = VisionRotaryEmbedding(head_dim // 2, rope_reg_size, theta=reg_theta) if rope_reg_size > 0 else None
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)

    def forward(self, x):
        B, N, C = x.shape
        reg_idx = N - self.num_registers
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.unbind(dim=2)
        if self.qk_norm:
            qk_dtype = q.dtype
            q = self.q_norm(q).to(qk_dtype)
            k = self.k_norm(k).to(qk_dtype)
        if self.rope is not None:
            q = torch.cat((q[:, :1], self.rope(q[:, 1:reg_idx]), q[:, reg_idx:]), dim=1)
            k = torch.cat((k[:, :1], self.rope(k[:, 1:reg_idx]), k[:, reg_idx:]), dim=1)
        if self.rope_reg is not None:
            q = torch.cat((q[:, :1], q[:, 1:reg_idx], self.rope_reg(q[:, reg_idx:])), dim=1)
            k = torch.cat((k[:, :1], k[:, 1:reg_idx], self.rope_reg(k[:, reg_idx:])), dim=1)
        # Always use eager attention (flash=False for this project)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, Attention_block=Attention, Mlp_block=Mlp,
                 init_values=1e-4, flash=True, rope_size=0, rope_reg_size=0,
                 reg_theta=10000, num_registers=0, qk_norm=False, layer_scale=True):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_block(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, flash=flash,
            rope_size=rope_size, rope_reg_size=rope_reg_size,
            num_registers=num_registers, qk_norm=qk_norm, reg_theta=reg_theta)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp_block(in_features=dim, hidden_features=mlp_hidden_dim,
                             act_layer=act_layer, drop=drop)
        self.layer_scale = layer_scale
        if layer_scale:
            self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
            self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        if self.layer_scale:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class vit_models(nn.Module):
    """Vision Transformer with LayerScale.
    Adapted from ViT-5 repo (commit b7b0796).
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.,
                 qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, ape=True,
                 block_layers=Block, Patch_layer=PatchEmbed, act_layer=nn.GELU,
                 Attention_block=Attention, Mlp_block=Mlp, init_scale=1e-4,
                 flash=True, rope=False, num_registers=0, qk_norm=False,
                 reg_theta=10000, layer_scale=True, **kwargs):
        super().__init__()
        self.dropout_rate = drop_rate
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.num_registers = num_registers
        self.patch_embed = Patch_layer(
            img_size=img_size, patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_registers, embed_dim)) if num_registers > 0 else None
        rope_reg_size = int(num_registers ** 0.5)
        assert rope_reg_size ** 2 == num_registers, "num_registers must be a square number"
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim)) if ape else None
        dpr = [drop_path_rate for i in range(depth)]
        self.blocks = nn.ModuleList([
            block_layers(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=0.0, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, act_layer=act_layer,
                Attention_block=Attention_block, Mlp_block=Mlp_block,
                init_values=init_scale, flash=flash,
                rope_size=kwargs.get("pt_seq_len", 14) if rope else 0,
                rope_reg_size=rope_reg_size, num_registers=num_registers,
                qk_norm=qk_norm, reg_theta=reg_theta, layer_scale=layer_scale)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.feature_info = [dict(num_chs=embed_dim, reduction=0, module='head')]
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.cls_token, std=.02)
        if ape:
            trunc_normal_(self.pos_embed, std=.02)
        if num_registers > 0:
            trunc_normal_(self.reg_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'reg_token'}

    def get_classifier(self):
        return self.head

    def get_num_layers(self):
        return len(self.blocks)

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        registers = self.reg_token.expand(B, -1, -1) if self.reg_token is not None else None
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = torch.cat((cls_tokens, x), dim=1)
        if registers is not None:
            x = torch.cat((x, registers), dim=1)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
        x = self.norm(x)
        return x[:, 0]

    def forward(self, x):
        x = self.forward_features(x)
        # NOTE: original uses F.dropout here but never imports F.
        # We set drop_rate=0 so this path is never taken.
        if self.dropout_rate:
            x = F.dropout(x, p=float(self.dropout_rate), training=self.training)
        x = self.head(x)
        return x


def vit5_small(img_size=224, **kwargs):
    """Create ViT-5 Small model.
    Config: patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4,
            qkv_bias=False, num_registers=4, RMSNorm, RoPE, qk_norm=True.
    """
    model = vit_models(
        img_size=img_size, patch_size=16, embed_dim=384, depth=12,
        num_heads=6, mlp_ratio=4, qkv_bias=False, num_registers=4,
        flash=False, norm_layer=partial(RMSNorm, eps=1e-6),
        block_layers=Block, rope=True, qk_norm=True, reg_theta=100,
        **kwargs)
    return model


def vit5_base(img_size=224, **kwargs):
    """Create ViT-5 Base (regular) model.
    Config: patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
            qkv_bias=False, num_registers=4, RMSNorm, RoPE, qk_norm=True (~87M params).
    """
    return vit_models(
        img_size=img_size, patch_size=16, embed_dim=768, depth=12,
        num_heads=12, mlp_ratio=4, qkv_bias=False, num_registers=4,
        flash=False, norm_layer=partial(RMSNorm, eps=1e-6),
        block_layers=Block, rope=True, qk_norm=True, reg_theta=100,
        **kwargs,
    )


PRETRAINED_URLS = {
    "vit5_small": (
        "vit5_small_patch16_224.pth",
        "https://huggingface.co/FengWang3211/ViT-5/resolve/main/vit5_small_patch16_224.pth",
    ),
    "vit5_base": (
        "vit5_base_patch16_224.pth",
        "https://huggingface.co/FengWang3211/ViT-5/resolve/main/vit5_base_patch16_224.pth",
    ),
}


def ensure_pretrained_weights(
    model_name: str,
    weights_path: str | Path,
) -> Optional[Path]:
    """Return weights_path if present, otherwise download from HuggingFace FengWang3211/ViT-5."""
    weights_path = Path(weights_path)
    if weights_path.exists() and weights_path.stat().st_size > 0:
        return weights_path

    if model_name not in PRETRAINED_URLS:
        logger.warning("No known pretrained URL for model '%s'.", model_name)
        return None

    hf_filename, url = PRETRAINED_URLS[model_name]
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading pretrained weights for '%s' to %s...", model_name, weights_path)

    try:
        import shutil
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id="FengWang3211/ViT-5", filename=hf_filename)
        shutil.copy2(downloaded, weights_path)
        logger.info("Downloaded weights via huggingface_hub to %s", weights_path)
        return weights_path
    except Exception as e:
        logger.warning("huggingface_hub download failed (%s), trying direct URL %s...", e, url)

    try:
        import urllib.request

        urllib.request.urlretrieve(url, str(weights_path))
        logger.info("Downloaded weights via URL to %s", weights_path)
        return weights_path
    except Exception as e:
        logger.warning("Failed to download pretrained weights for '%s': %s", model_name, e)
        return None


logger = logging.getLogger(__name__)


def load_pretrained_weights(
    backbone: vit_models,
    checkpoint_path: str | Path,
) -> tuple[list, list]:
    """Load pre-trained ViT-5 weights following AGENTS.md §2 procedure.

    Parameters
    ----------
    backbone : instantiated vit_models (with num_classes=0 for feature extraction)
    checkpoint_path : path to .pth file

    Returns
    -------
    (missing_keys, unexpected_keys)
    """
    checkpoint_path = Path(checkpoint_path)
    logger.info("Loading checkpoint from %s", checkpoint_path)

    # Try safe loading first
    try:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        logger.info("Loaded checkpoint with weights_only=True")
    except Exception as e:
        logger.warning(
            "weights_only=True failed (%s), falling back to weights_only=False "
            "(ONLY acceptable for official ViT-5 checkpoint from HuggingFace)", e
        )
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)

    # Inspect top-level keys
    if isinstance(ckpt, dict):
        logger.info("Checkpoint top-level keys: %s", list(ckpt.keys()))

    # Extract state dict: prefer model_ema, then model, then raw dict
    if isinstance(ckpt, dict):
        if "model_ema" in ckpt:
            sd = ckpt["model_ema"]
            logger.info("Using 'model_ema' key from checkpoint")
        elif "model" in ckpt:
            sd = ckpt["model"]
            logger.info("Using 'model' key from checkpoint")
        else:
            sd = ckpt
            logger.info("Using raw checkpoint dict as state_dict")
    else:
        sd = ckpt
        logger.info("Checkpoint is not a dict, using as-is")

    # Drop original classification head (1000 classes)
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    logger.info("Filtered out head.* keys; remaining: %d parameters", len(sd))

    # Dynamic Resolution pos_embed bicubic interpolation (official ViT-5 repo main.py)
    if "pos_embed" in sd and backbone.pos_embed is not None:
        pos_embed_ckpt = sd["pos_embed"]
        if pos_embed_ckpt.shape != backbone.pos_embed.shape:
            logger.info(
                "Dynamic Resolution: Interpolating pos_embed from %s to %s via bicubic mode",
                pos_embed_ckpt.shape, backbone.pos_embed.shape
            )
            embedding_dim = pos_embed_ckpt.shape[-1]
            num_patches = backbone.patch_embed.num_patches
            orig_size = int(pos_embed_ckpt.shape[1] ** 0.5)
            new_size = int(num_patches ** 0.5)
            pos_tokens = pos_embed_ckpt.reshape(1, orig_size, orig_size, embedding_dim).permute(0, 3, 1, 2)
            pos_tokens = F.interpolate(pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            sd["pos_embed"] = pos_tokens

    missing, unexpected = backbone.load_state_dict(sd, strict=False)

    logger.info("Missing keys: %s", missing)
    logger.info("Unexpected keys: %s", unexpected)

    # Validate
    assert len(unexpected) == 0, f"Unexpected keys in checkpoint: {unexpected}"
    assert all(
        k.startswith("head.") for k in missing
    ), f"Missing keys beyond head.*: {[k for k in missing if not k.startswith('head.')]}"

    return missing, unexpected
