#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pacs_models.py - PACS 跨域实验模型定义

包含：
- CLIP ViT-B/32 加载与冻结策略（top-4 微调 / 全冻结 / 全参微调）
- CFDNet（Ours）: CAMFN(TPIG+PGR) + FIDM(GRL+PSC+FNC) + DTCM(RSC)
- 7 个对比基线: Simple Fusion / DANN / MP-DistillFormer / LDC-CLIP /
  CLIP Fine-tuning / MMA / MHFN

所有模型统一接口:
    forward(images, token_ids) -> dict
固定输出键: 'logits'(7类), 以及可选 'domain_logits'/'extra_loss'
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

import clip
from torchvision.models import resnet50, ResNet50_Weights

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'new_method'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _cgcam_modules import CAMFN, FIDM, DTCM, GradReverseFunc  # noqa: E402
from pacs_dataset import CLASSES  # noqa: E402

NUM_CLASSES = 7      # PACS 类别数
NUM_DOMAINS = 4      # PACS 风格域数


# ============================================================
# CLIP 加载与冻结策略
# ============================================================
def load_clip(device='cuda', finetune='top4'):
    """
    加载 CLIP ViT-B/32（openai 权重，本地缓存）。

    Args:
        finetune: 'none' 全冻结 | 'top4' 微调顶部4层 | 'full' 全参微调
    Returns:
        clip_model (float32)
    """
    model, _ = clip.load('ViT-B/32', device=device)
    model = model.float()

    if finetune == 'none':
        for p in model.parameters():
            p.requires_grad = False
    elif finetune == 'full':
        for p in model.parameters():
            p.requires_grad = True
    elif finetune.startswith('top'):
        n_top = int(finetune[3:])
        for p in model.parameters():
            p.requires_grad = False
        # 视觉编码器顶层 n 层 + 末端投影
        v_blocks = model.visual.transformer.resblocks
        for blk in list(v_blocks)[-n_top:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in model.visual.ln_post.parameters():
            p.requires_grad = True
        if model.visual.proj is not None:
            model.visual.proj.requires_grad = True
        # 文本编码器顶层 n 层 + 末端
        t_blocks = model.transformer.resblocks
        for blk in list(t_blocks)[-n_top:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in model.ln_final.parameters():
            p.requires_grad = True
        model.text_projection.requires_grad = True
    else:
        raise ValueError(f'unknown finetune mode: {finetune}')

    return model


def encode_image(clip_model, images):
    """[B,3,224,224] -> [B,512] (L2 归一化)"""
    v = clip_model.visual(images)
    return F.normalize(v, dim=-1)


def encode_text(clip_model, token_ids):
    """[B,77] -> [B,512] (L2 归一化)"""
    u = clip_model.encode_text(token_ids)
    return F.normalize(u, dim=-1)


# ============================================================
# Ours: CFDNet
# ============================================================
class CFDNet(nn.Module):
    """CFDNet = CLIP(top-4) + CAMFN + FIDM + DTCM

    use_fidm=False 时去掉 FIDM 域对抗（消融）。
    vision='clip'|'resnet50' 选择视觉编码器。
    """
    def __init__(self, clip_model, use_fidm=True, vision='clip', lambda_val=0.05, use_pgr=True, fusion='camfn',
                 num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.use_fidm = use_fidm
        self.vision = vision
        self.fusion = fusion
        if vision == 'resnet50':
            self.vis_encoder = ResNet50Encoder(out_dim=512)
        if fusion == 'camfn':
            self.camfn = CAMFN(dim=512, hidden_dim=256, num_classes=num_classes, use_pgr=use_pgr)
        else:
            self.fuse = nn.Sequential(nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.2))
        self.fidm = FIDM(dim=512, num_species=NUM_DOMAINS, lambda_val=lambda_val, max_norm=10.0) if use_fidm else None
        self.dtcm = DTCM(dim=512, num_classes=num_classes)

    def _encode_visual(self, images):
        if self.vision == 'resnet50':
            return self.vis_encoder(images)
        return encode_image(self.clip_model, images)

    def forward(self, images, token_ids):
        v = self._encode_visual(images)
        u = encode_text(self.clip_model, token_ids)

        if self.fusion == 'camfn':
            fused, gate, proto_w = self.camfn(v, u)      # [B,512]
        else:
            fused = self.fuse(torch.cat([v, u], dim=-1))  # concat 融合
        class_logits = self.dtcm(fused)                   # [B,7]
        out = {'logits': class_logits}
        if self.fidm is not None:
            domain_logits, lam, norm_loss = self.fidm(fused)
            out['domain_logits'] = domain_logits
            out['norm_loss'] = norm_loss
        return out


class CFDNetNoText(nn.Module):
    """纯视觉变体（无文本融合）：视觉编码器 + (可选 FIDM) + DTCM

    用于 V2：切断文本后，检验 FIDM 域不变性的纯净贡献。
    use_fidm=True -> ours_no_text; use_fidm=False -> ours_no_fidm_no_text
    """
    def __init__(self, clip_model, use_fidm=True, vision='clip', num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.use_fidm = use_fidm
        self.vision = vision
        if vision == 'resnet50':
            self.vis_encoder = ResNet50Encoder(out_dim=512)
        self.dtcm = DTCM(dim=512, num_classes=num_classes)
        if use_fidm:
            self.fidm = FIDM(dim=512, num_species=NUM_DOMAINS, lambda_val=0.05, max_norm=10.0)
        else:
            self.fidm = None

    def _encode_visual(self, images):
        if self.vision == 'resnet50':
            return self.vis_encoder(images)
        return encode_image(self.clip_model, images)

    def forward(self, images, token_ids):
        fused = self._encode_visual(images)
        out = {'logits': self.dtcm(fused)}
        if self.fidm is not None:
            domain_logits, lam, norm_loss = self.fidm(fused)
            out['domain_logits'] = domain_logits
            out['norm_loss'] = norm_loss
        return out


def cfdnet_loss(out, y, d, beta=0.01):
    """L_total = L_state + L_species + beta * L_norm（无 FIDM 时仅 L_state）"""
    l_state = F.cross_entropy(out['logits'], y)
    if 'domain_logits' not in out:
        return l_state, {'l_state': l_state.item()}
    l_species = F.cross_entropy(out['domain_logits'], d)
    l_norm = out['norm_loss']
    total = l_state + l_species + beta * l_norm
    return total, {'l_state': l_state.item(), 'l_species': l_species.item(),
                   'l_norm': float(l_norm)}


# ============================================================
# 基线 1: Simple Fusion
# ============================================================
class SimpleFusion(nn.Module):
    def __init__(self, clip_model, num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.v_proj = nn.Linear(512, 512)
        self.u_proj = nn.Linear(512, 512)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        u = encode_text(self.clip_model, token_ids)
        fused = 0.5 * (self.v_proj(v) + self.u_proj(u))
        return {'logits': self.classifier(fused)}


# ============================================================
# 基线 2: DANN
# ============================================================
class DANN(nn.Module):
    def __init__(self, clip_model, lambda_grl=0.05, num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.lambda_grl = lambda_grl
        self.fuse = nn.Linear(1024, 512)
        self.classifier = nn.Linear(512, num_classes)
        self.domain_classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, NUM_DOMAINS),
        )

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        u = encode_text(self.clip_model, token_ids)
        fused = self.fuse(torch.cat([v, u], dim=-1))
        logits = self.classifier(fused)
        f_adv = GradReverseFunc.apply(fused, self.lambda_grl)
        domain_logits = self.domain_classifier(f_adv)
        return {'logits': logits, 'domain_logits': domain_logits}


def dann_loss(out, y, d):
    l_task = F.cross_entropy(out['logits'], y)
    l_domain = F.cross_entropy(out['domain_logits'], d)
    return l_task + l_domain, {'l_state': l_task.item(), 'l_species': l_domain.item()}


# ============================================================
# 基线 3: MP-DistillFormer
# ============================================================
class MPDistillFormer(nn.Module):
    """多模态原型蒸馏 + 自监督Transformer（CLIP 特征版）"""
    def __init__(self, clip_model, num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        # 学生轻量 Transformer（跨模态整合）
        self.fuse_layer = nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=1024, dropout=0.1, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, num_classes))
        self.rotation_head = nn.Linear(512, 4)
        self.num_classes = num_classes

    def _features(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        u = encode_text(self.clip_model, token_ids)
        seq = torch.stack([v, u], dim=1)              # [B,2,512]
        seq = self.fuse_layer(seq)
        return seq[:, 0], seq[:, 1]                    # v', u'

    def forward(self, images, token_ids, rotate_images=None):
        v, u = self._features(images, token_ids)
        concat = torch.cat([v, u], dim=-1)
        logits = self.classifier(concat)
        out = {'logits': logits, 'v': v, 'u': u}
        if rotate_images is not None:
            rv, _ = self._features(rotate_images, token_ids)
            out['rot_logits'] = self.rotation_head(rv)
        return out

    def compute_distill_loss(self, v, u, labels):
        """batch 内原型蒸馏：学生特征与教师(冻结CLIP)原型相似度对齐"""
        with torch.no_grad():
            teacher_feat = torch.cat([
                F.normalize(v, dim=-1),
                F.normalize(u, dim=-1)], dim=-1)
        student_feat = torch.cat([v, u], dim=-1)
        # 每类原型
        protos = []
        for k in range(self.num_classes):
            m = labels == k
            if m.sum() > 0:
                protos.append(teacher_feat[m].mean(0))
        if len(protos) < 2:
            return torch.tensor(0.0, device=v.device)
        protos = F.normalize(torch.stack(protos), dim=-1)
        s = F.normalize(student_feat, dim=-1) @ protos.t()
        t = teacher_feat @ protos.t()
        return F.mse_loss(s, t.detach())


# ============================================================
# 基线 4: LDC-CLIP
# ============================================================
class LDCClip(nn.Module):
    """语言驱动分类：可学习文本提示(软提示) + CLIP 图文对齐"""
    def __init__(self, clip_model, n_ctx=16, prompts=None, class_names=CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.n_ctx = n_ctx
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.ctx = nn.Parameter(torch.empty(n_ctx, 512))
        nn.init.normal_(self.ctx, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(4.6052))  # log(100)

        if prompts is None:
            prompts = {c: c for c in self.class_names}
        SOT, EOT = 49406, 49407
        seqs, eot_pos = [], []
        for cls_name in self.class_names:
            txt = prompts.get(cls_name, cls_name)
            ids = clip.tokenize(txt)[0].tolist()
            core = [t for t in ids if t not in (0, SOT, EOT)]
            # 软提示占位插在 SOT 与类名之间，避免覆盖类名/EOT
            seq = [SOT] + [0] * n_ctx + core + [EOT]
            seq = seq[:77]
            seqs.append(seq)
            eot_pos.append(len(seq) - 1)
        padded = torch.zeros(self.num_classes, 77, dtype=torch.long)
        for i, s in enumerate(seqs):
            padded[i, :len(s)] = torch.tensor(s)
        self.register_buffer('class_ids', padded)
        self.register_buffer('eot_pos', torch.tensor(eot_pos))

    def _text_features(self):
        device = self.class_ids.device
        ids = self.class_ids
        x = self.clip_model.token_embedding(ids)          # [7,77,512]
        x = x.clone()
        x[:, 1:1 + self.n_ctx, :] = self.ctx.unsqueeze(0)  # 软提示
        x = x + self.clip_model.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.clip_model.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.clip_model.ln_final(x)
        u = x[torch.arange(x.shape[0]), self.eot_pos] @ self.clip_model.text_projection
        return F.normalize(u, dim=-1)                      # [7,512]

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)          # [B,512]
        u = self._text_features().to(v.dtype)              # [7,512]
        # 标准 CLIP 做法：logit_scale 上限 clamp 到 log(100)，防止爆炸过拟合
        scale = self.logit_scale.clamp(max=4.6052).exp()
        logits = scale * (v @ u.t())                       # [B,7]
        return {'logits': logits}


# ============================================================
# 基线 5: CLIP Fine-tuning（全参微调）
# ============================================================
class CLIPFinetune(nn.Module):
    def __init__(self, clip_model, num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        u = encode_text(self.clip_model, token_ids)
        logits = self.classifier(torch.cat([v, u], dim=-1))
        return {'logits': logits}


# ============================================================
# 基线 6: MMA（共享权重线性适配器）
# ============================================================
class MMA(nn.Module):
    def __init__(self, clip_model, adapter_dim=64, num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        # 图像/文本共享权重的瓶颈适配器
        self.down = nn.Linear(512, adapter_dim)
        self.up = nn.Linear(adapter_dim, 512)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def _adapter(self, x):
        return self.up(F.gelu(self.down(x)))

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        u = encode_text(self.clip_model, token_ids)
        v = v + self._adapter(v)   # 共享权重适配器
        u = u + self._adapter(u)
        logits = self.classifier(torch.cat([v, u], dim=-1))
        return {'logits': logits}


# ============================================================
# 基线 7: MHFN（多头超图融合）
# ============================================================
class MHFN(nn.Module):
    def __init__(self, clip_model, num_heads=4, num_hyperedges=8, num_classes=NUM_CLASSES):
        super().__init__()
        self.clip_model = clip_model
        self.num_hyperedges = num_hyperedges
        # 超边表示
        self.hyperedge = nn.Parameter(torch.randn(num_hyperedges, 512) * 0.02)
        self.attn = nn.MultiheadAttention(512, num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        u = encode_text(self.clip_model, token_ids)
        B = v.shape[0]
        he = self.hyperedge.unsqueeze(0).expand(B, -1, -1)     # [B,H,512]
        nodes = torch.stack([v, u], dim=1)                     # [B,2,512]
        # 超边聚合节点信息
        h_agg, _ = self.attn(he, nodes, nodes)                # [B,H,512]
        fused = self.norm(nodes.mean(1) + h_agg.mean(1))      # [B,512]
        logits = self.classifier(fused)
        return {'logits': logits}


# ============================================================
# 诊断模型：ResNet50 弱 backbone / 零样本 CLIP
# ============================================================
class ResNet50Encoder(nn.Module):
    """ImageNet 预训练 ResNet50 -> 512 维视觉特征（无 CLIP，弱 backbone）"""
    def __init__(self, out_dim=512):
        super().__init__()
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(*list(r.children())[:-1])  # -> [B,2048,1,1]
        # 冻结 stem+layer1+layer2，微调 layer3+layer4
        for n, p in self.body.named_parameters():
            p.requires_grad = n.split('.')[0] in ('6', '7')
        self.proj = nn.Linear(2048, out_dim)

    def forward(self, x):
        f = self.body(x).flatten(1)
        return F.normalize(self.proj(f), dim=-1)


class ClfResNet50(nn.Module):
    """纯图像 ResNet50 朴素分类（无文本、无 CLIP 的弱 backbone 对照）"""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(*list(r.children())[:-1])
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, images, token_ids):
        f = self.body(images).flatten(1)
        return {'logits': self.classifier(f)}


class ClipZeroShot(nn.Module):
    """CLIP 零样本：完全不训练，用类别名 prompt 的图文对齐分类（记忆上界）"""
    def __init__(self, clip_model, prompts, class_names=CLASSES):
        super().__init__()
        self.clip_model = clip_model
        dev = next(clip_model.parameters()).device
        toks = torch.cat([clip.tokenize(prompts[c]) for c in class_names], dim=0).to(dev)
        with torch.no_grad():
            u = clip_model.encode_text(toks)
        self.register_buffer('text_feats', F.normalize(u, dim=-1))

    def forward(self, images, token_ids):
        v = encode_image(self.clip_model, images)
        scale = self.clip_model.logit_scale.exp()
        return {'logits': scale * (v @ self.text_feats.t())}


# ============================================================
# 工厂
# ============================================================
def build_model(name, device='cuda', clip_freeze='top4', backbone='clip', prompts=None, lambda_grl=0.05,
                num_classes=NUM_CLASSES, class_names=CLASSES):
    """
    构建模型。返回 (model, finetune_tag)。
    clip_freeze: 'top4' | 'all'（all=CLIP 全冻结）
    backbone: 'clip' | 'resnet50'
    prompts: {class_name: prompt}，仅 clip_zero_shot / ldc_clip 需要
    lambda_grl: FIDM 的 GRL 对抗强度
    num_classes / class_names: 数据集类别数/类名（默认 PACS 7 类，OfficeHome 传 65）
    """
    name = name.lower()
    ft = 'none' if clip_freeze == 'all' else clip_freeze

    if name in ('ours', 'cfdnet'):
        return CFDNet(load_clip(device, ft), use_fidm=True, vision=backbone, lambda_val=lambda_grl,
                      num_classes=num_classes), ft
    if name in ('ours_no_fidm', 'oursnofidm'):
        return CFDNet(load_clip(device, ft), use_fidm=False, vision=backbone,
                      num_classes=num_classes), ft
    if name == 'ours_simple':
        return CFDNet(load_clip(device, ft), use_fidm=True, vision=backbone,
                      lambda_val=lambda_grl, use_pgr=False, num_classes=num_classes), ft
    if name == 'ours_concat':
        return CFDNet(load_clip(device, ft), use_fidm=True, vision=backbone,
                      lambda_val=lambda_grl, fusion='concat', num_classes=num_classes), ft
    if name == 'ours_no_text':
        return CFDNetNoText(load_clip(device, ft), use_fidm=True, vision=backbone,
                            num_classes=num_classes), ft
    if name == 'ours_no_fidm_no_text':
        return CFDNetNoText(load_clip(device, ft), use_fidm=False, vision=backbone,
                            num_classes=num_classes), ft
    if name == 'clip_zero_shot':
        return ClipZeroShot(load_clip(device, 'none'), prompts, class_names=class_names), 'none'
    if name == 'clf_resnet50':
        return ClfResNet50(num_classes=num_classes), 'r50'
    if name in ('simple_fusion', 'simplefusion'):
        return SimpleFusion(load_clip(device, ft), num_classes=num_classes), ft
    if name == 'dann':
        return DANN(load_clip(device, ft), num_classes=num_classes), ft
    if name in ('mp_distillformer', 'mpdistillformer'):
        return MPDistillFormer(load_clip(device, ft), num_classes=num_classes), ft
    if name == 'ldc_clip':
        return LDCClip(load_clip(device, ft), prompts=prompts, class_names=class_names), ft
    if name in ('clip_finetune', 'clip_finetuning'):
        return CLIPFinetune(load_clip(device, 'full'), num_classes=num_classes), 'full'
    if name == 'mma':
        return MMA(load_clip(device, ft), num_classes=num_classes), ft
    if name == 'mhfn':
        return MHFN(load_clip(device, ft), num_classes=num_classes), ft
    raise ValueError(f'unknown model: {name}')


MODEL_NAMES = ['simple_fusion', 'dann', 'mp_distillformer',
               'ldc_clip', 'clip_finetune', 'mma', 'mhfn', 'ours',
               'ours_no_fidm', 'clip_zero_shot', 'clf_resnet50',
               'ours_no_text', 'ours_no_fidm_no_text', 'ours_simple', 'ours_concat']
