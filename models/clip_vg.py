import torch
import torch.nn as nn
import torch.nn.functional as F
from .vl_transformer import build_vl_transformer
from .modality_modulation import ModalityModulation

from .clip import *
from torchvision.transforms import Resize
from utils.misc import (NestedTensor, nested_tensor_from_tensor_list)
from collections import OrderedDict


class MultiLevel_Transformer(nn.Module):
    def __init__(self, clip_vit, extract_layer):
        super().__init__()
        heads = clip_vit.width // 64
        self.width = clip_vit.width
        self.layers = clip_vit.layers
        self.resblocks = clip_vit.resblocks
        self.extract_layer = extract_layer

    def forward(self, x: torch.Tensor):
        ml_feature = []
        for i in range(max(self.extract_layer)+1):
            x = self.resblocks[i](x)
            if i in self.extract_layer:
                ml_feature.append(x)
        return ml_feature


class MultiLevel_ImageEncoder_modified(nn.Module):
    def __init__(self, clip_visu_model, extract_layer):
        super().__init__()
        self.input_resolution = clip_visu_model.input_resolution
        self.output_dim = clip_visu_model.output_dim
        self.conv1 = clip_visu_model.conv1
        self.class_embedding = clip_visu_model.class_embedding
        self.positional_embedding = clip_visu_model.positional_embedding
        self.ln_pre = clip_visu_model.ln_pre
        self.transformer = MultiLevel_Transformer(clip_visu_model.transformer, extract_layer)
        self.ln_post = clip_visu_model.ln_post
        self.proj = clip_visu_model.proj
        self.positional_embedding.requires_grad_(True)

    def forward(self, x):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1],
                       dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND, B L H -> L B H
        ml_x = self.transformer(x)
        x = torch.cat(ml_x, dim=2)
        x = x.permute(1, 0, 2)  # LND -> NLD, L B H -> B 4*L H
        return x


class MutiLevel_TextEncoder_modified(nn.Module):
    def __init__(self, clip_model, extract_layer):
        super().__init__()
        self.transformer = MultiLevel_Transformer(clip_model.transformer, extract_layer)
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.token_embedding = clip_model.token_embedding

    def forward(self, x):
        x = self.token_embedding(x).type(self.dtype)  # [batch_size, n_ctx, d_model]
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        ml_x = self.transformer(x)
        x = torch.cat(ml_x, dim=2)
        x = x.permute(1, 0, 2)  # LND -> NLD
        return x


class ImageEncoder_modified(nn.Module):
    def __init__(self, clip_visu_model):
        super().__init__()
        self.input_resolution = clip_visu_model.input_resolution
        self.output_dim = clip_visu_model.output_dim
        self.conv1 = clip_visu_model.conv1
        self.class_embedding = clip_visu_model.class_embedding
        self.positional_embedding = clip_visu_model.positional_embedding
        self.ln_pre = clip_visu_model.ln_pre
        self.transformer = clip_visu_model.transformer
        self.ln_post = clip_visu_model.ln_post
        self.proj = clip_visu_model.proj

    def forward(self, x):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        # TODO: ModifiedCLIP
        # x = self.ln_post(x[:, 0, :])
        x = self.ln_post(x)
        if self.proj is not None:
            x = x @ self.proj

        return x


class TextEncoder_modified(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.token_embedding = clip_model.token_embedding

    def forward(self, x):
        x = self.token_embedding(x).type(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        # TODO: ModifiedCLIP
        # x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        x = x @ self.text_projection

        return x


class ML_CLIP_VG(nn.Module):
    def __init__(self, args):
        super(ML_CLIP_VG, self).__init__()
        print("This is the ML_CLIP_VG model.")
        # CLIP Model name: ['ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
        if (args.model == "ViT-L/14"):
            print("init ViT-L/14")
            self.clip, _ = clip.load("ViT-L/14", device=args.device)
            self.extract_layer = [0, 7, 15, 23]
            self.patch_size = 14
        elif (args.model == "ViT-B/32"):
            print("init ViT-B/32")
            self.clip, _ = clip.load("ViT-B/32", device=args.device)
            self.extract_layer = [0, 3, 7, 11]
            self.patch_size = 32
        else:  # default
            print("init ViT-B/16")
            self.clip, _ = clip.load("ViT-B/16", device=args.device)
            self.extract_layer = [0, 3, 7, 11]
            self.patch_size = 16

        for parameter in self.clip.parameters():
            parameter.requires_grad_(False)

        hidden_dim = self.clip.transformer.width
        self.visu_proj = nn.Linear(512, hidden_dim)
        self.text_proj = nn.Linear(self.clip.transformer.width, hidden_dim)
        self.reg_token = nn.Embedding(1, hidden_dim)
        self.imsize = args.imsize
        self.num_visu_token = int((self.imsize / self.patch_size) ** 2)
        self.num_text_token = args.max_query_len
        # 考虑多语义输入（外观、炮制、功效），所以文本token数量是原来的3倍
        num_text_inputs = 3
        num_total = self.num_visu_token + 1 + (self.num_text_token * num_text_inputs) + 1  # VISU token + [cls] + TEXT token (3个) + [REG]token
        self.vl_pos_embed = nn.Embedding(num_total, hidden_dim)

        self.vl_transformer = build_vl_transformer(args)

        self.image_encoder_clip_vg = MultiLevel_ImageEncoder_modified(self.clip.visual, self.extract_layer)
        self.text_encoder_clip_vg = TextEncoder_modified(self.clip)
        # 将定位头替换成分类头
        self.num_classes = getattr(args, 'num_classes', 12)  # 12类中医药炮制分类
        self.classification_head = MLP(hidden_dim, hidden_dim, self.num_classes, 3)
        self.ml_visu_proj = nn.Linear(len(self.extract_layer) * self.clip.visual.transformer.width, hidden_dim)
        
        # 整合模态调制模块
        self.use_modulation = getattr(args, 'use_modulation', False)
        if self.use_modulation:
            self.modality_modulation = ModalityModulation(
                input_dim=hidden_dim,
                num_modalities=3,  # 外观、炮制、功效
                output_dim=getattr(args, 'num_classes', 12)
            )

    def tensorize_inputs(self, images: NestedTensor, texts):
        """
        扩展 tensorize_inputs 方法，支持多语义文本输入
        texts: 可以是 [appearance_text, processing_text, effect_text] 列表，也可以是单个 NestedTensor
        """
        image_tensors = images.tensors
        text_tensors = []
        
        # 处理不同类型的文本输入
        if isinstance(texts, list):
            # 如果是列表，假设包含多个文本输入
            for text in texts:
                if hasattr(text, 'tensors'):
                    text_tensors.append(text.tensors)
                else:
                    text_tensors.append(text)
        elif hasattr(texts, 'tensors'):
            # 如果是单个 NestedTensor，假设是单语义输入
            # 为了兼容多语义处理，我们将其复制三次
            text_tensor = texts.tensors
            text_tensors = [text_tensor, text_tensor, text_tensor]
        else:
            # 其他情况，直接返回
            text_tensors = [texts]
        
        return image_tensors, text_tensors

    def get_masks(self, images: NestedTensor, texts):
        """
        扩展 get_masks 方法，支持多语义文本输入
        texts: 可以是 [appearance_text, processing_text, effect_text] 列表，也可以是单个 NestedTensor
        """
        torch_resize = Resize([int(self.imsize / self.patch_size), int(self.imsize / self.patch_size)])
        visu_masks = torch_resize(images.mask)  # 14 * 14 = 196， or， 16 * 16 = 256
        visu_masks = visu_masks.to(torch.bool)
        visu_masks = visu_masks.flatten(1)  # visu_mask：B*L, torch.Size([B, 196])
        
        text_masks = []
        
        # 处理不同类型的文本输入
        if isinstance(texts, list):
            # 如果是列表，假设包含多个文本输入
            for text in texts:
                if hasattr(text, 'mask'):
                    mask = text.mask.to(torch.bool)
                    mask = ~mask
                    mask = mask.flatten(1)  # text_mask：B*L, torch.Size([B, 77])
                    text_masks.append(mask)
        elif hasattr(texts, 'mask'):
            # 如果是单个 NestedTensor，假设是单语义输入
            # 为了兼容多语义处理，我们将其复制三次
            mask = texts.mask.to(torch.bool)
            mask = ~mask
            mask = mask.flatten(1)  # text_mask：B*L, torch.Size([B, 77])
            text_masks = [mask, mask, mask]
        
        # 如果没有文本掩码，返回空列表
        if not text_masks:
            # 创建默认掩码
            batch_size = images.tensors.shape[0]
            default_mask = torch.ones(batch_size, self.num_text_token, device=images.tensors.device)
            text_masks = [default_mask, default_mask, default_mask]
        
        return visu_masks, text_masks

    def forward(self, img_data, text_data):
        """
        扩展 forward 方法，支持多语义文本输入
        text_data: [appearance_text, processing_text, effect_text]
        """
        batch_size = img_data.tensors.shape[0]
        image_tensors, text_tensors = self.tensorize_inputs(img_data, text_data)
        
        # 提取图像特征
        image_features = self.image_encoder_clip_vg(image_tensors.type(self.clip.dtype))  # B * 197 * 512
        visu_src = self.ml_visu_proj(image_features.float())  # L B 4H -> L B H
        visu_src = visu_src.permute(1, 0, 2)  # 197 * 4 * 512
        
        # 提取多语义文本特征
        text_features = []
        text_srcs = []
        for i, text_tensor in enumerate(text_tensors):
            text_feat = self.text_encoder_clip_vg(text_tensor)
            text_features.append(text_feat)
            text_src = self.text_proj(text_feat.float())
            text_src = text_src.permute(1, 0, 2)  # 77 * 4 * 512
            text_srcs.append(text_src)
        
        # 融合多语义文本特征
        # 简单拼接，实际应用中可能需要更复杂的融合策略
        combined_text_src = torch.cat(text_srcs, dim=0)
        
        # target regression token
        tgt_src = self.reg_token.weight.unsqueeze(1).repeat(1, batch_size, 1)  # 1 * B * hidden_dim
        
        # 拼接所有特征
        vl_src = torch.cat([tgt_src, combined_text_src, visu_src], dim=0)
        
        # 获取掩码
        visu_mask, text_masks = self.get_masks(img_data, text_data)
        tgt_mask = torch.zeros((batch_size, 1)).to(tgt_src.device).to(torch.bool)
        cls_mask = torch.zeros((batch_size, 1)).to(tgt_src.device).to(torch.bool)
        
        # 融合文本掩码
        combined_text_mask = torch.cat(text_masks, dim=1)
        vl_mask = torch.cat([tgt_mask, combined_text_mask, cls_mask, visu_mask], dim=1)
        
        # 位置编码
        num_text_inputs = len(text_tensors)
        num_total = self.num_visu_token + 1 + (self.num_text_token * num_text_inputs) + 1  # 根据实际文本输入数量计算
        if num_total != self.vl_pos_embed.num_embeddings:
            # 动态调整位置编码
            self.vl_pos_embed = nn.Embedding(num_total, self.vl_pos_embed.embedding_dim).to(vl_src.device)
        
        vl_pos = self.vl_pos_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)
        
        #  transformer 前向传播
        vg_hs = self.vl_transformer(vl_src, vl_mask, vl_pos)  # (1+L+N)xBxC
        vg_hs = vg_hs[0]
        # 将定位预测改为分类预测
        pred_class = self.classification_head(vg_hs)
        
        # 如果启用模态调制，返回多模态特征用于调制
        if self.use_modulation:
            # 提取各模态的特征用于调制
            modality_features = []
            # 图像模态特征
            img_feat = vg_hs
            modality_features.append(img_feat)
            # 文本模态特征
            for text_feat in text_features:
                text_feat_avg = torch.mean(text_feat, dim=1)
                modality_features.append(text_feat_avg)
            
            return pred_class, modality_features
        else:
            return pred_class


# TODO: Add learnable prompt for ML_CLIP_VG, benefit for the following researchers.
#  It's observed that has several performance gains on RefCOCOg.
class ML_CLIP_VG_PROMPT(nn.Module):
    def __init__(self, args):
        super(ML_CLIP_VG_PROMPT, self).__init__()
        print("This is the ML_CLIP_VG_PROMPT model.")
        if (args.model == "ViT-L/14"):
            print("init ViT-L/14")
            self.clip, _ = clip.load("ViT-L/14", device=args.device)
            self.extract_layer = [0, 7, 15, 23]
            self.patch_size = 14
        elif (args.model == "ViT-B/32"):
            print("init ViT-B/32")
            self.clip, _ = clip.load("ViT-B/32", device=args.device)
            self.extract_layer = [0, 3, 7, 11]
            self.patch_size = 32
        else:  # default
            print("init ViT-B/16")
            self.clip, _ = clip.load("ViT-B/16", device=args.device)
            self.extract_layer = [0, 3, 7, 11]
            self.patch_size = 16

        for parameter in self.clip.parameters():
            parameter.requires_grad_(False)

        hidden_dim = self.clip.transformer.width
        self.visu_proj = nn.Linear(512, hidden_dim)
        self.text_proj = nn.Linear(self.clip.transformer.width, hidden_dim)
        self.reg_token = nn.Embedding(1, hidden_dim)

        self.prompt_length = 6  # 1 + 5
        prompt_init_vector = [49406, 3797,  4341,   851, 17436,   531]  # "fine region corresponds to" initial
        language_prompt = torch.Tensor(prompt_init_vector).to(args.device)
        self.language_prompt = nn.Parameter(language_prompt)
        self.language_prompt.requires_grad_(True)

        self.imsize = args.imsize
        self.num_visu_token = int((self.imsize / self.patch_size) ** 2)
        self.num_text_token = args.max_query_len
        num_total = self.num_visu_token + 1 + self.num_text_token + 1  # visu token + [cls] + text token + [REG]token
        self.vl_pos_embed = nn.Embedding(num_total, hidden_dim)

        self.vl_transformer = build_vl_transformer(args)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.image_encoder_clip_vg = MultiLevel_ImageEncoder_modified(self.clip.visual, self.extract_layer)
        self.text_encoder_clip_vg = TextEncoder_modified(self.clip)
        self.ml_visu_proj = nn.Linear(len(self.extract_layer) * self.clip.visual.transformer.width, hidden_dim)

    def tensorize_inputs(self, images: NestedTensor, texts: NestedTensor):
        image_tensors = images.tensors
        texts_tensors = texts.tensors

        return image_tensors, texts_tensors

    def get_masks(self, images: NestedTensor, texts: NestedTensor):
        torch_resize = Resize([int(self.imsize / self.patch_size), int(self.imsize / self.patch_size)])
        visu_masks = torch_resize(images.mask)
        visu_masks = visu_masks.to(torch.bool)
        visu_masks = visu_masks.flatten(1)  # visu_mask：B*L, torch.Size([B, 196])
        # support learnable prompt
        batch_size = texts.tensors.shape[0]
        prompt_mask = torch.ones((batch_size, self.prompt_length)).to(texts.tensors.device)
        text_masks = torch.cat([prompt_mask, texts.mask], dim=1)[:, :self.num_text_token]
        text_masks = text_masks.to(torch.bool)
        text_masks = ~text_masks
        text_masks = text_masks.flatten(1)
        assert text_masks is not None

        return visu_masks, text_masks

    def forward(self, img_data, text_data):
        batch_size = img_data.tensors.shape[0]  # 得到batch_size
        image_tensors, text_tokens = self.tensorize_inputs(img_data, text_data)
        image_features = self.image_encoder_clip_vg(image_tensors.type(self.clip.dtype))  # B * 197 * 512
        text_prompt = self.language_prompt.repeat(batch_size, 1).long()  # B * 5 * hidden_dim
        text_tokens = torch.cat([text_prompt, text_tokens], dim=1)[:, :self.num_text_token]
        text_features = self.text_encoder_clip_vg(text_tokens)  # B * 77 * 512

        visu_src = self.ml_visu_proj(image_features.float())  # L B 4H -> L B H
        text_src = self.text_proj(text_features.float())
        visu_src = visu_src.permute(1, 0, 2)  # 197 * 4 * 512
        text_src = text_src.permute(1, 0, 2)  # 77 * 4 * 512
        tgt_src = self.reg_token.weight.unsqueeze(1).repeat(1, batch_size, 1)  # 1 * B * hidden_dim
        vl_src = torch.cat([tgt_src, text_src, visu_src], dim=0)
        visu_mask, text_mask = self.get_masks(img_data, text_data)

        tgt_mask = torch.zeros((batch_size, 1)).to(tgt_src.device).to(torch.bool)
        cls_mask = torch.zeros((batch_size, 1)).to(tgt_src.device).to(torch.bool)
        vl_mask = torch.cat([tgt_mask, text_mask, cls_mask, visu_mask], dim=1)
        vl_pos = self.vl_pos_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)
        vg_hs = self.vl_transformer(vl_src, vl_mask, vl_pos)  # (1+L+N)xBxC
        vg_hs = vg_hs[0]
        pred_box = self.bbox_embed(vg_hs).sigmoid()

        return pred_box


# TODO: We provide the last layer feature version benefit for the following researchers to perform ablation study.
class CLIP_VG(nn.Module):
    def __init__(self, args):
        super(CLIP_VG, self).__init__()
        self.clip, _ = clip.load("ViT-B/16", device=args.device)
        for parameter in self.clip.parameters():
            parameter.requires_grad_(False)
        hidden_dim = args.vl_hidden_dim
        self.visu_proj = nn.Linear(512, hidden_dim)
        self.text_proj = nn.Linear(512, hidden_dim)
        self.reg_token = nn.Embedding(1, hidden_dim)

        divisor = 16
        self.num_visu_token = int((args.imsize / divisor) ** 2)
        self.num_text_token = args.max_query_len
        num_total = self.num_visu_token + 1 + self.num_text_token + 1  # visu token + [cls] + text token + [REG]token
        self.vl_pos_embed = nn.Embedding(num_total, hidden_dim)
        self.vl_transformer = build_vl_transformer(args)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

    def tensorize_inputs(self, images: NestedTensor, texts: NestedTensor):
        image_tensors = images.tensors
        texts_tensors = texts.tensors

        return image_tensors, texts_tensors

    def get_masks(self, images: NestedTensor, texts: NestedTensor):
        torch_resize = Resize([14, 14])
        visu_masks = torch_resize(images.mask)
        visu_masks = visu_masks.to(torch.bool)
        visu_masks = visu_masks.flatten(1)
        text_masks = texts.mask.to(torch.bool)
        text_masks = ~text_masks
        text_masks = text_masks.flatten(1)
        assert text_masks is not None

        return visu_masks, text_masks

    def forward(self, img_data, text_data):
        batch_size = img_data.tensors.shape[0]
        image_tensors, text_tensors = self.tensorize_inputs(img_data, text_data)
        image_features = self.clip.encode_image(image_tensors)  # B * 197 * 512
        text_features = self.clip.encode_text(text_tensors)  # B * 77 * 512
        visu_src = self.visu_proj(image_features.float())
        text_src = self.text_proj(text_features.float())
        visu_src = visu_src.permute(1, 0, 2)  # 197 * 4 * 512
        text_src = text_src.permute(1, 0, 2)  # 77 * 4 * 512
        tgt_src = self.reg_token.weight.unsqueeze(1).repeat(1, batch_size, 1)  # 1 * B * hidden_dim
        vl_src = torch.cat([tgt_src, text_src, visu_src], dim=0)
        visu_mask, text_mask = self.get_masks(img_data, text_data)
        tgt_mask = torch.zeros((batch_size, 1)).to(tgt_src.device).to(torch.bool)
        cls_mask = torch.zeros((batch_size, 1)).to(tgt_src.device).to(torch.bool)
        vl_mask = torch.cat([tgt_mask, text_mask, cls_mask, visu_mask], dim=1)
        vl_pos = self.vl_pos_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)

        vg_hs = self.vl_transformer(vl_src, vl_mask, vl_pos)  # (1+L+N)xBxC
        vg_hs = vg_hs[0]
        pred_box = self.bbox_embed(vg_hs).sigmoid()

        return pred_box


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# ============================================================
# GRL (Gradient Reversal Layer) for adversarial training
# ============================================================
class GRL(torch.autograd.Function):
    """梯度反转层：前向传播不变，反向传播时梯度取反并乘以lambda"""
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
    """自适应多模态融合门控网络"""
    def __init__(self, feature_dim):
        super().__init__()
        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, image_features, text_features):
        combined = torch.cat([image_features, text_features], dim=-1)
        gate = self.gate_network(combined)
        fused = gate * image_features + (1 - gate) * text_features
        return fused, gate


# ============================================================
# Simple ML_CLIP_VG with CGGM for ablation studies
# ============================================================
class SimpleML_CLIP_VG(nn.Module):
    """简单的多模态分类模型，带CGGM融合和GRL对抗训练"""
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
            nn.Dropout(0.2)
        )
        self.state_head = nn.Linear(embedding_dim, num_classes)
        num_species = getattr(args, 'num_species', 12)
        self.species_head = nn.Linear(embedding_dim, num_species)

        self.clip_model = clip_model

        # 冻结CLIP编码器，只训练CGGM、分类头等
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        for param in self.clip_model.token_embedding.parameters():
            param.requires_grad = False
        for param in self.clip_model.transformer.parameters():
            param.requires_grad = False
        for param in self.clip_model.ln_final.parameters():
            param.requires_grad = False

    def encode_text(self, text_data):
        """编码文本输入"""
        if isinstance(text_data, list):
            text_data = text_data[0] if isinstance(text_data[0], torch.Tensor) else text_data[0]
        # 检查是否为整数token IDs (int32 or int64)
        if isinstance(text_data, torch.Tensor) and text_data.dtype in (torch.long, torch.int, torch.int32, torch.int64):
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
        """前向传播"""
        # 图像编码
        image_features = self.image_encoder(img_data).float()

        # 文本编码
        text_features = self.encode_text(text_data)

        # 确保维度匹配
        if image_features.dim() > 2:
            image_features = image_features.mean(dim=1)
        if text_features.dim() > 2:
            text_features = text_features.mean(dim=1)

        # CGGM融合
        fused_features, gate = self.cggm(image_features, text_features)

        # 共享嵌入
        embedding = self.shared_embedding(fused_features)

        # 分类
        state_logits = self.state_head(embedding)

        return state_logits, embedding, gate
