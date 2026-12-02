#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clip_core.py - Self-contained CLIP backbone used by the TCM experiments.

Only the components required by ``new_method/train_hybrid_improved.py`` are kept:
    - MLP                : simple MLP / FFN block
    - GRL                : gradient reversal layer (adversarial training)
    - CGGM               : cross-modal gated modulation (visual + text fusion)
    - SimpleML_CLIP_VG   : frozen CLIP ViT-B/32 + CGGM + dual classification heads

The frozen CLIP encoder comes from the official ``clip`` package
(``pip install git+https://github.com/openai/CLIP.git``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """A very simple multi-layer perceptron (also called FFN)."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# ============================================================
# GRL (Gradient Reversal Layer) for adversarial training
# ============================================================
class GRL(torch.autograd.Function):
    """Gradient reversal: identity in forward, negated (scaled) gradient in backward."""

    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_val * grad_output, None


# ============================================================
# CGGM: Cross-Modal Gated Modulation
# ============================================================
class CGGM(nn.Module):
    """Adaptive gated fusion of visual and textual features."""

    def __init__(self, feature_dim):
        super().__init__()
        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, image_features, text_features):
        combined = torch.cat([image_features, text_features], dim=-1)
        gate = self.gate_network(combined)
        fused = gate * image_features + (1 - gate) * text_features
        return fused, gate


# ============================================================
# Simple ML_CLIP_VG with CGGM
# ============================================================
class SimpleML_CLIP_VG(nn.Module):
    """Frozen CLIP image/text encoders + CGGM fusion + dual classification heads.

    Outputs ``(state_logits, embedding, gate)`` where ``state_logits`` are the
    processing-degree logits and the extra head predicts the herb species.
    """

    def __init__(self, args):
        super().__init__()
        import clip

        clip_model, _ = clip.load(args.model, device='cpu')
        self.image_encoder = clip_model.visual
        self.text_encoder = clip_model.token_embedding

        feature_dim = clip_model.visual.output_dim  # 512 for ViT-B/32
        embedding_dim = getattr(args, 'embedding_dim', 256)
        num_classes = getattr(args, 'num_classes', 4)

        self.cggm = CGGM(feature_dim)
        self.shared_embedding = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.state_head = nn.Linear(embedding_dim, num_classes)
        num_species = getattr(args, 'num_species', 12)
        self.species_head = nn.Linear(embedding_dim, num_species)

        self.clip_model = clip_model

        # Freeze the CLIP encoders; only the fusion/heads are trained.
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        for param in self.clip_model.token_embedding.parameters():
            param.requires_grad = False
        for param in self.clip_model.transformer.parameters():
            param.requires_grad = False
        for param in self.clip_model.ln_final.parameters():
            param.requires_grad = False

    def encode_text(self, text_data):
        """Encode token ids with the frozen CLIP text tower."""
        if isinstance(text_data, list):
            text_data = text_data[0] if isinstance(text_data[0], torch.Tensor) else text_data[0]
        if isinstance(text_data, torch.Tensor) and text_data.dtype in (
            torch.long, torch.int, torch.int32, torch.int64
        ):
            text_data = text_data.long()
            x = self.clip_model.token_embedding(text_data)
            x = x + self.clip_model.positional_embedding
            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.clip_model.transformer(x)
            x = x.permute(1, 0, 2)  # LND -> NLD
            x = self.clip_model.ln_final(x)
            x = x[torch.arange(x.shape[0]), text_data.argmax(dim=-1)]
            text_features = x @ self.clip_model.text_projection
            text_features = text_features.to(text_data.device)
        else:
            text_features = text_data.float()
        return text_features

    def forward(self, img_data, text_data):
        image_features = self.image_encoder(img_data).float()
        text_features = self.encode_text(text_data)

        if image_features.dim() > 2:
            image_features = image_features.mean(dim=1)
        if text_features.dim() > 2:
            text_features = text_features.mean(dim=1)

        fused_features, gate = self.cggm(image_features, text_features)
        embedding = self.shared_embedding(fused_features)
        state_logits = self.state_head(embedding)

        return state_logits, embedding, gate
