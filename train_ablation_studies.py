import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import os
import argparse
import json
from collections import defaultdict

from datasets.multimodal_dataset import MultiModalDataset
from models.clip_vg import SimpleML_CLIP_VG, GRL
from utils.misc import MetricLogger, SmoothedValue

# ============================================================
# 新增对比方法的融合模块
# ============================================================

class MultiHeadFusion(nn.Module):
    """
    MHFN: Multi-Head Fusion Network
    多头注意力融合，比简单拼接和单头注意力更强
    """
    def __init__(self, embed_dim=512, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # 多头注意力投影
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # 门控融合
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, image_features, text_features):
        batch_size = image_features.shape[0]
        
        # 多头注意力：文本作为Query，图像作为Key/Value
        Q = self.q_proj(text_features).view(batch_size, self.num_heads, self.head_dim)
        K = self.k_proj(image_features).view(batch_size, self.num_heads, self.head_dim)
        V = self.v_proj(image_features).view(batch_size, self.num_heads, self.head_dim)
        
        # 计算注意力
        attn = (Q * K).sum(dim=-1) / (self.head_dim ** 0.5)  # [batch, num_heads]
        attn = F.softmax(attn, dim=-1)  # [batch, num_heads]
        
        # 加权聚合
        weighted = (attn.unsqueeze(-1) * V).view(batch_size, -1)  # [batch, embed_dim]
        cross_features = self.out_proj(weighted)
        
        # 门控融合
        gate = self.gate(torch.cat([image_features, cross_features], dim=-1))
        fused = gate * image_features + (1 - gate) * cross_features
        
        return self.norm(fused), gate.mean(dim=-1)


class ConditionalDomainDiscriminator(nn.Module):
    """
    CDAN: Conditional Domain Adversarial Network
    条件领域对抗，结合分类预测信息
    """
    def __init__(self, embed_dim=512, num_classes=4, num_species=13):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
        # 条件域判别器：输入为 特征⊗分类预测 的外积
        self.domain_classifier = nn.Sequential(
            nn.Linear(embed_dim * num_classes, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_species)  # 域分类：预测品种（13类）
        )
        
    def forward(self, features, class_logits):
        """
        features: [batch, embed_dim]
        class_logits: [batch, num_classes]
        """
        # 条件外积：特征与softmax预测的外积
        softmax_output = F.softmax(class_logits, dim=-1)  # [batch, num_classes]
        # 外积: [batch, embed_dim, num_classes] -> [batch, embed_dim * num_classes]
        batch_size = features.shape[0]
        outer_product = torch.bmm(
            features.unsqueeze(2),  # [batch, embed_dim, 1]
            softmax_output.unsqueeze(1)  # [batch, 1, num_classes]
        ).view(batch_size, -1)  # [batch, embed_dim * num_classes]
        
        domain_output = self.domain_classifier(outer_product)
        return domain_output


class CLIPAdapter(nn.Module):
    """
    CLIP Adapter: 轻量级适配器模块
    冻结CLIP主体，只训练adapter
    """
    def __init__(self, embed_dim=512, adapter_dim=128, reduction=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.adapter_dim = adapter_dim
        
        # 图像适配器（两层MLP + 残差连接）
        self.image_adapter = nn.Sequential(
            nn.Linear(embed_dim, adapter_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(adapter_dim, embed_dim)
        )
        
        # 文本适配器
        self.text_adapter = nn.Sequential(
            nn.Linear(embed_dim, adapter_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(adapter_dim, embed_dim)
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # 缩放因子（可学习）
        self.scale = nn.Parameter(torch.tensor(0.5))
        
    def adapt_image(self, image_features):
        adapted = self.image_adapter(image_features)
        return image_features + self.scale * adapted
    
    def adapt_text(self, text_features):
        adapted = self.text_adapter(text_features)
        return text_features + self.scale * adapted
    
    def forward(self, image_features, text_features):
        adapted_img = self.adapt_image(image_features)
        adapted_txt = self.adapt_text(text_features)
        # 拼接融合
        fused = self.fusion(torch.cat([adapted_img, adapted_txt], dim=1))
        return fused, self.scale


class DANNFeatureExtractor(nn.Module):
    """
    DANN: Domain Adversarial Neural Network (简化版)
    使用CGGM融合 + 域对齐损失，不使用GRL
    """
    def __init__(self, embed_dim=256, num_species=13):
        super().__init__()
        # 域分类器（用于域对齐损失）
        self.domain_classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_species)
        )
    
    def forward(self, x):
        return self.feature_extractor(x)


class CoOpModel(nn.Module):
    """
    CoOp: Context Optimization
    学习可连续优化的提示词向量
    """
    def __init__(self, embed_dim=512, num_classes=4, prompt_length=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.prompt_length = prompt_length
        
        # 可学习的提示词向量
        self.prompt_vectors = nn.Parameter(
            torch.randn(num_classes, prompt_length, embed_dim) * 0.02
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def get_text_features(self, class_idx):
        """获取特定类别的提示词特征"""
        return self.prompt_vectors[class_idx].mean(dim=0)  # [embed_dim]
    
    def forward(self, image_features, text_features):
        # 使用可学习提示词增强文本特征
        batch_size = image_features.shape[0]
        
        # 计算与每个类别提示词的相似度
        prompt_features = self.prompt_vectors.mean(dim=1)  # [num_classes, embed_dim]
        
        # 用余弦相似度加权
        similarity = F.cosine_similarity(
            image_features.unsqueeze(1),  # [batch, 1, embed_dim]
            prompt_features.unsqueeze(0),  # [1, num_classes, embed_dim]
            dim=2
        )  # [batch, num_classes]
        
        # 加权融合
        weights = F.softmax(similarity, dim=1)  # [batch, num_classes]
        weighted_text = torch.zeros_like(image_features)
        for i in range(self.num_classes):
            weighted_text += weights[:, i:i+1] * prompt_features[i]
        
        # 融合图像和加权文本
        fused = self.fusion(torch.cat([image_features, weighted_text], dim=1))
        return fused


class CORALAlignment(nn.Module):
    """
    CORAL: CORrelation ALignment for Domain Adaptation
    通过对齐特征协方差矩阵实现领域适应，比对抗方法更稳定
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        # 特征变换矩阵
        self.transform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def coral_loss(self, source, target):
        """计算CORAL损失：对齐源域和目标域的协方差矩阵"""
        batch_size = source.shape[0]
        
        # 源域协方差
        source_centered = source - source.mean(dim=0, keepdim=True)
        source_cov = (source_centered.T @ source_centered) / (batch_size - 1)
        
        # 目标域协方差
        target_centered = target - target.mean(dim=0, keepdim=True)
        target_cov = (target_centered.T @ target_centered) / (batch_size - 1)
        
        # Frobenius范数
        coral = torch.norm(source_cov - target_cov, 'fro') ** 2
        return coral / (4 * self.embed_dim ** 2)
    
    def forward(self, features):
        return self.transform(features)


class TipAdapter(nn.Module):
    """
    Tip-Adapter: Training-free CLIP Adaptation
    使用训练样本作为缓存键，通过最近邻匹配进行分类
    """
    def __init__(self, embed_dim=256, num_classes=4, cache_size=48):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
        # 缓存键值对（训练时填充）
        self.register_buffer('cache_keys', torch.zeros(cache_size, embed_dim))
        self.register_buffer('cache_values', torch.zeros(cache_size, num_classes))
        
        # 可学习的适配器权重
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        
    def update_cache(self, features, labels):
        """用训练样本更新缓存"""
        with torch.no_grad():
            self.cache_keys = features.detach()
            # One-hot编码
            cache_values = torch.zeros(features.shape[0], self.num_classes, device=features.device)
            cache_values.scatter_(1, labels.unsqueeze(1), 1)
            self.cache_values = cache_values
    
    def forward(self, query_features):
        """基于缓存的最近邻分类"""
        # 计算查询与缓存键的相似度
        similarity = query_features @ self.cache_keys.T  # [batch, cache_size]
        
        # 自适应权重
        affinity = (-1 * (1 - similarity) * self.beta).exp()  # [batch, cache_size]
        
        # 加权投票
        logits = affinity @ self.cache_values.float()  # [batch, num_classes]
        
        return logits * self.alpha


class AblationTrainer:
    """
    消融实验训练器：支持CGGM、GRL、多模态等消融配置
    """
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        
    def load_data(self):
        """
        加载数据并按品种分割
        """
        metadata_path = getattr(self.args, 'metadata_path', None)
        dataset_root = getattr(self.args, 'dataset_root', './multimodal_dataset')
        dataset = MultiModalDataset(self.args, metadata_path=metadata_path, dataset_root=dataset_root)
        
        # 按品种分割数据
        species_data = defaultdict(list)
        for idx, item in enumerate(dataset.data):
            if len(item) == 5:
                img_path, _, bbox, phrase, attri = item
                herb_name = None
                for key, value in attri:
                    if key == 'herb':
                        herb_name = value[0]
                        break
                if herb_name:
                    species_data[herb_name].append(idx)
        
        return dataset, species_data
    
    def select_1shot_samples(self, train_indices, dataset, k_shot):
        """
        从训练集中选择k-shot样本
        """
        train_samples = []
        for idx in train_indices:
            item = dataset.data[idx]
            if len(item) == 5:
                attri = item[4]
                state_name = None
                herb_name = None
                for key, value in attri:
                    if key == 'process':
                        state_name = value[0]
                    elif key == 'herb':
                        herb_name = value[0]
                if state_name is not None and herb_name is not None:
                    state_id = dataset.label_mapping.get(state_name)
                    species_id = dataset.species_mapping.get(herb_name)
                    if state_id is not None and species_id is not None:
                        train_samples.append((idx, state_id, species_id))
        
        # 按(品种, 状态)分组
        species_state_groups = {}
        for idx, state_id, species_id in train_samples:
            key = (species_id, state_id)
            if key not in species_state_groups:
                species_state_groups[key] = []
            species_state_groups[key].append(idx)
        
        # 为每个品种的每个状态选择k_shot个样本
        selected_indices = []
        np.random.seed(42)
        
        for key, indices in species_state_groups.items():
            species_id, state_id = key
            if len(indices) >= k_shot:
                selected = np.random.choice(indices, k_shot, replace=False)
                selected_indices.extend(selected)
            else:
                selected_indices.extend(indices)
        
        print(f"1-shot selection: {len(train_indices)} -> {len(selected_indices)} samples")
        return selected_indices
    
    def create_model(self):
        """
        根据消融配置创建模型（2x2设计）
        """
        model = SimpleML_CLIP_VG(self.args)
        
        # 2x2消融设计
        if self.args.ablation_type == 'no_cggm_no_grl':
            # 实验1: 无CGGM + 无GRL（基准）
            print("[Ablation] Baseline: No CGGM + No GRL")
            print("  - Fusion: Simple average (0.5:0.5)")
            print("  - GRL: Disabled (lambda=0.0)")
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'no_cggm_with_grl':
            # 实验2: 无CGGM + 有GRL（仅GRL）
            print("[Ablation] Only GRL: No CGGM + GRL")
            print("  - Fusion: Simple average (0.5:0.5)")
            print(f"  - GRL: Enabled (lambda={self.args.species_lambda})")
        elif self.args.ablation_type == 'with_cggm_no_grl':
            # 实验3: 有CGGM + 无GRL（仅CGGM）
            print("[Ablation] Only CGGM: CGGM + No GRL")
            print("  - Fusion: CGGM adaptive fusion")
            print("  - GRL: Disabled (lambda=0.0)")
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'mhfn':
            print("[Comparison] MHFN: Multi-Head Fusion Network")
            print("  - Fusion: Multi-head cross-attention")
            print(f"  - GRL: Enabled (lambda={self.args.species_lambda})")
            self.mhfn_fusion = MultiHeadFusion(embed_dim=512, num_heads=4).to(self.device)
        elif self.args.ablation_type == 'cdan':
            print("[Comparison] CDAN: Conditional Domain Adversarial Network")
            print("  - Fusion: CGGM (same as ours)")
            print("  - CDAN conditional domain discriminator replaces GRL")
            self.cdan_discriminator = ConditionalDomainDiscriminator(
                embed_dim=256, num_classes=4, num_species=self.args.num_species
            ).to(self.device)
            self.cdan_optimizer = optim.Adam(
                self.cdan_discriminator.parameters(), lr=self.args.lr * 0.1
            )
            # CDAN用域判别器替代GRL，但保持CGGM融合
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'clip_adapter':
            print("[Comparison] CLIP Adapter: Lightweight adapter tuning")
            print("  - Fusion: Adapter-based fusion")
            print(f"  - GRL: Enabled (lambda={self.args.species_lambda})")
            self.clip_adapter = CLIPAdapter(embed_dim=512, adapter_dim=64).to(self.device)
            for param in model.image_encoder.parameters():
                param.requires_grad = False
            for param in model.text_encoder.parameters():
                param.requires_grad = False
        elif self.args.ablation_type == 'coral':
            print("[Comparison] CORAL: CORrelation ALignment")
            print("  - Fusion: CGGM (same as ours)")
            print("  - CORAL domain alignment replaces GRL")
            self.coral_alignment = CORALAlignment(embed_dim=256).to(self.device)
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'tip_adapter':
            print("[Comparison] Tip-Adapter: Training-free CLIP Adaptation")
            print("  - Fusion: Cache-based nearest neighbor")
            print("  - No gradient to CLIP encoders")
            self.tip_adapter = TipAdapter(embed_dim=256, num_classes=4, cache_size=48).to(self.device)
            for param in model.image_encoder.parameters():
                param.requires_grad = False
            for param in model.text_encoder.parameters():
                param.requires_grad = False
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'dann':
            print("[Comparison] DANN: Domain Adversarial Neural Network")
            print("  - Fusion: CGGM (same as ours)")
            print("  - Domain alignment loss (no GRL)")
            self.dann_extractor = DANNFeatureExtractor(embed_dim=256, num_species=self.args.num_species).to(self.device)
            for param in model.image_encoder.parameters():
                param.requires_grad = False
            for param in model.text_encoder.parameters():
                param.requires_grad = False
            self.args.species_lambda = 0.0  # 无GRL
        elif self.args.ablation_type == 'linear_probe':
            print("[Comparison] Linear Probe: Frozen CLIP + Linear Classifier")
            print("  - Fusion: Average fusion (no CGGM)")
            print("  - GRL: Disabled")
            for param in model.image_encoder.parameters():
                param.requires_grad = False
            for param in model.text_encoder.parameters():
                param.requires_grad = False
            for param in model.cggm.parameters():
                param.requires_grad = False
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'coop':
            print("[Comparison] CoOp: Context Optimization")
            print("  - Fusion: Learnable prompt-based fusion")
            print("  - GRL: Disabled")
            self.coop_model = CoOpModel(embed_dim=512, num_classes=4, prompt_length=4).to(self.device)
            for param in model.image_encoder.parameters():
                param.requires_grad = False
            for param in model.text_encoder.parameters():
                param.requires_grad = False
            self.args.species_lambda = 0.0
        elif self.args.ablation_type == 'bitfit':
            print("[Comparison] BitFit: Only train bias parameters")
            print("  - Fusion: CGGM (same as ours)")
            print("  - Only bias terms are trainable in CLIP encoders")
            # 冻结所有参数
            for param in model.image_encoder.parameters():
                param.requires_grad = False
            for param in model.text_encoder.parameters():
                param.requires_grad = False
            # 只解冻bias参数
            for name, param in model.image_encoder.named_parameters():
                if 'bias' in name:
                    param.requires_grad = True
            for name, param in model.text_encoder.named_parameters():
                if 'bias' in name:
                    param.requires_grad = True
            self.args.species_lambda = 0.05
        else:
            # 实验4: 有CGGM + 有GRL（完整模型）
            print("[Ablation] Full Model: CGGM + GRL")
            print("  - Fusion: CGGM adaptive fusion")
            print(f"  - GRL: Enabled (lambda={self.args.species_lambda})")
        
        return model
    
    def forward_with_ablation(self, model, img_data, text_data):
        """
        根据消融配置执行前向传播（2x2设计 + 对比方法）
        """
        # 编码图像和文本
        image_features = model.image_encoder(img_data)
        text_features = model.encode_text(text_data)
        
        # 融合策略
        if self.args.ablation_type == 'mhfn':
            # MHFN: 多头注意力融合
            fused_features, gate = self.mhfn_fusion(image_features, text_features)
        elif self.args.ablation_type == 'clip_adapter':
            # CLIP Adapter: 适配器融合
            fused_features, gate = self.clip_adapter(image_features, text_features)
            gate = gate.expand(fused_features.shape[0])
        elif self.args.ablation_type == 'coral':
            # CORAL: CGGM融合 + CORAL域对齐
            fused_features, gate = model.cggm(image_features, text_features)
            # CORAL变换
            fused_features = self.coral_alignment(fused_features)
        elif self.args.ablation_type == 'tip_adapter':
            # Tip-Adapter: 平均融合 + 缓存分类
            fused_features = 0.5 * image_features + 0.5 * text_features
            gate = torch.tensor(0.5, device=self.device)
        elif self.args.ablation_type == 'dann':
            # DANN: CGGM融合 + 域对齐损失（无GRL）
            fused_features, gate = model.cggm(image_features, text_features)
        elif self.args.ablation_type == 'linear_probe':
            # Linear Probe: 平均融合，冻结CGGM
            fused_features = 0.5 * image_features + 0.5 * text_features
            gate = torch.tensor(0.5, device=self.device)
        elif self.args.ablation_type == 'coop':
            # CoOp: 可学习提示词融合
            fused_features = self.coop_model(image_features, text_features)
            gate = torch.tensor(0.5, device=self.device)
        elif 'no_cggm' in self.args.ablation_type:
            # 简单平均融合（无CGGM）
            fused_features = 0.5 * image_features + 0.5 * text_features
            gate = torch.tensor(0.5, device=self.device)
        else:
            # CGGM自适应融合（有CGGM）
            fused_features, gate = model.cggm(image_features, text_features)
        
        # 确保数据类型一致（转换为shared_embedding的权重类型）
        fused_features = fused_features.to(model.shared_embedding[0].weight.dtype)
        
        # 共享嵌入
        embedding = model.shared_embedding(fused_features)
        
        # 状态分类
        state_logits = model.state_head(embedding)
        
        # GRL/CDAN对抗控制
        if self.args.ablation_type == 'cdan':
            # CDAN: 条件域对抗
            reversed_embedding = embedding  # 不使用GRL
        elif self.args.species_lambda > 0:
            # 有GRL：应用梯度反转
            reversed_embedding = GRL.apply(embedding, self.args.species_lambda)
        else:
            # 无GRL：直接使用embedding
            reversed_embedding = embedding
        species_logits = model.species_head(reversed_embedding)
        
        return state_logits, species_logits, embedding, gate
    
    def train_and_evaluate(self, train_indices, test_indices, dataset, species_name):
        """
        训练模型并在测试集上评估
        """
        # 选择k-shot样本
        if hasattr(self.args, 'k_shot') and self.args.k_shot > 0:
            train_indices = self.select_1shot_samples(train_indices, dataset, self.args.k_shot)
        
        # 创建数据加载器
        train_subset = Subset(dataset, train_indices)
        test_subset = Subset(dataset, test_indices)
        
        # 计算类别权重（处理类别不平衡）
        train_labels = [dataset[i][2][0].item() for i in train_indices]
        class_counts = np.bincount(train_labels, minlength=4)
        class_weights = 1.0 / (class_counts + 1e-6)
        class_weights = class_weights / class_weights.sum() * len(class_weights)
        self.class_weights = torch.FloatTensor(class_weights).to(self.device)
        print(f"  Class counts: {class_counts}")
        print(f"  Class weights: {class_weights}")
        
        train_loader = DataLoader(
            train_subset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=4
        )
        test_loader = DataLoader(
            test_subset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=4
        )
        
        # 创建模型
        model = self.create_model()
        model.to(self.device)
        
        # 初始化优化器
        optimizer = optim.AdamW(model.parameters(), lr=self.args.lr, weight_decay=1e-4)
        
        # 创建日志文件
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(
            self.args.output_dir,
            f'train_log_{species_name}_{self.args.ablation_type}_lambda{self.args.species_lambda}_{timestamp}.txt'
        )
        
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f"Ablation Study: {self.args.ablation_type}\n")
            f.write(f"Species: {species_name}\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Train samples: {len(train_subset)}\n")
            f.write(f"Test samples: {len(test_subset)}\n")
            f.write(f"k-shot: {self.args.k_shot}\n")
            f.write(f"Species lambda: {self.args.species_lambda}\n")
            f.write("="*80 + "\n\n")
        
        # 训练模型
        best_acc = 0.0
        best_model_path = os.path.join(
            self.args.output_dir,
            f'best_model_{species_name}_{self.args.ablation_type}_lambda{self.args.species_lambda}.pth'
        )
        
        print(f"\n{'='*80}")
        print(f"Training: {self.args.ablation_type}")
        print(f"Species: {species_name}")
        print(f"Lambda: {self.args.species_lambda}")
        print(f"{'='*80}")
        
        for epoch in range(self.args.epochs):
            # 训练
            train_stats = self.train_one_epoch(model, optimizer, train_loader, epoch, log_file)
            
            # 验证
            test_stats = self.evaluate(model, test_loader, dataset.label_mapping, log_file)
            
            # 保存最佳模型
            if test_stats['accuracy'] > best_acc:
                best_acc = test_stats['accuracy']
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'accuracy': best_acc,
                    'macro_f1': test_stats['macro_f1'],
                    'mprecision': test_stats['mprecision'],
                    'mrecall': test_stats['mrecall'],
                    'f1': test_stats['f1'],
                    'mdice': test_stats['mdice'],
                    'state_accuracies': test_stats['state_accuracies']
                }, best_model_path)
                log_msg = f"\n[Best Model] Epoch: {epoch}, Acc: {best_acc:.4f}, mP: {test_stats['mprecision']:.4f}, mR: {test_stats['mrecall']:.4f}, F1: {test_stats['f1']:.4f}, mDice: {test_stats['mdice']:.4f}"
                print(log_msg)
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write(log_msg + '\n')
        
        # 加载最佳模型并最终评估
        checkpoint = torch.load(best_model_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Tip-Adapter: 用训练样本更新缓存
        if self.args.ablation_type == 'tip_adapter' and hasattr(self, 'tip_adapter'):
            print("Updating Tip-Adapter cache with training samples...")
            model.eval()
            all_features = []
            all_labels = []
            with torch.no_grad():
                for images, text_data, state_labels, species_labels in train_loader:
                    images = images.to(self.device)
                    state_labels = state_labels.to(self.device)
                    image_features = model.image_encoder(images)
                    text_features = model.encode_text(text_data)
                    fused = 0.5 * image_features + 0.5 * text_features
                    embedding = model.shared_embedding(fused)
                    all_features.append(embedding)
                    all_labels.append(state_labels)
            all_features = torch.cat(all_features, dim=0)
            all_labels = torch.cat(all_labels, dim=0)
            self.tip_adapter.update_cache(all_features, all_labels)
            print(f"Cache updated with {all_features.shape[0]} samples")
        final_stats = self.evaluate(model, test_loader, dataset.label_mapping, log_file)
        
        print(f"\n{'='*80}")
        print(f"Final Results: {self.args.ablation_type}")
        print(f"{'='*80}")
        print(f"Accuracy: {final_stats['accuracy']:.4f} ({final_stats['accuracy']*100:.1f}%)")
        print(f"mPrecision: {final_stats['mprecision']:.4f}")
        print(f"mRecall: {final_stats['mrecall']:.4f}")
        print(f"F1 Score: {final_stats['f1']:.4f}")
        print(f"mDice: {final_stats['mdice']:.4f}")
        print(f"Macro-F1: {final_stats['macro_f1']:.4f}")
        print(f"{'='*80}")
        
        return final_stats
    
    def train_one_epoch(self, model, optimizer, data_loader, epoch, log_file=None):
        """
        训练一个轮次
        """
        model.train()
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
        header = 'Epoch: [{}]'.format(epoch)
        print_freq = 10
        
        for batch in metric_logger.log_every(data_loader, print_freq, header):
            img_data, text_data, target = batch
            img_data = img_data.to(self.device)
            
            # 处理文本数据
            if isinstance(text_data, list):
                text_data = text_data[0].to(self.device)
            else:
                text_data = text_data.to(self.device)
            
            # 提取标签
            state_labels = target[:, 0].to(self.device)
            species_labels = target[:, 1].to(self.device)
            
            # 前向传播（带消融）
            state_logits, species_logits, embedding, gate = self.forward_with_ablation(
                model, img_data, text_data
            )
            
            # 计算损失
            state_loss = F.cross_entropy(state_logits, state_labels)
            species_loss = F.cross_entropy(species_logits, species_labels)
            total_loss = state_loss + self.args.species_lambda * species_loss
            
            # CDAN: 条件域对抗损失
            if self.args.ablation_type == 'cdan' and hasattr(self, 'cdan_discriminator'):
                # CDAN: 用品种标签作为域标签，训练域判别器区分品种
                # 域判别器试图预测品种，梯度反转让特征品种无关
                domain_output = self.cdan_discriminator(embedding.detach(), state_logits.detach())
                domain_loss = F.cross_entropy(domain_output, species_labels)
                # 训练域判别器
                self.cdan_optimizer.zero_grad()
                domain_loss.backward(retain_graph=True)
                self.cdan_optimizer.step()
                # 用梯度反转让特征提取器欺骗域判别器
                domain_output_fool = self.cdan_discriminator(embedding, state_logits.detach())
                domain_loss_fool = F.cross_entropy(domain_output_fool, species_labels)
                total_loss = total_loss + 0.1 * domain_loss_fool
            
            # CORAL: 域对齐损失
            if self.args.ablation_type == 'coral' and hasattr(self, 'coral_alignment'):
                # 按品种分组计算CORAL损失
                unique_species = torch.unique(species_labels)
                coral_loss = torch.tensor(0.0, device=self.device)
                count = 0
                for i in range(len(unique_species)):
                    for j in range(i+1, len(unique_species)):
                        mask_i = species_labels == unique_species[i]
                        mask_j = species_labels == unique_species[j]
                        if mask_i.sum() > 1 and mask_j.sum() > 1:
                            coral_loss += self.coral_alignment.coral_loss(
                                embedding[mask_i], embedding[mask_j]
                            )
                            count += 1
                if count > 0:
                    total_loss = total_loss + 0.1 * coral_loss / count
            
            # DANN: 域对抗损失
            if self.args.ablation_type == 'dann' and hasattr(self, 'dann_extractor'):
                # 用GRL后的特征做域分类
                domain_logits = self.dann_extractor.domain_classifier(embedding)
                domain_loss = F.cross_entropy(domain_logits, species_labels)
                # 降低域对抗权重，避免干扰分类
                total_loss = total_loss + 0.01 * domain_loss
            
            # 计算准确率
            pred_labels = torch.argmax(state_logits, dim=1)
            correct = (pred_labels == state_labels).sum().item()
            accuracy = correct / state_labels.shape[0]
            
            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            metric_logger.update(loss=total_loss.item())
            metric_logger.update(state_loss=state_loss.item())
            metric_logger.update(species_loss=species_loss.item())
            metric_logger.update(accuracy=accuracy)
            metric_logger.update(lr=optimizer.param_groups[0]['lr'])
        
        metric_logger.synchronize_between_processes()
        
        if log_file:
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"Epoch [{epoch}] Training:\n")
                for k, meter in metric_logger.meters.items():
                    f.write(f"  {k}: {meter.global_avg:.4f}\n")
                f.write("\n")
        
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    
    def evaluate(self, model, data_loader, label_mapping, log_file=None):
        """
        评估模型
        """
        model.eval()
        metric_logger = MetricLogger(delimiter="  ")
        header = 'Eval:'
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in metric_logger.log_every(data_loader, 10, header):
                img_data, text_data, target = batch
                img_data = img_data.to(self.device)
                
                if isinstance(text_data, list):
                    text_data = text_data[0].to(self.device)
                else:
                    text_data = text_data.to(self.device)
                
                state_labels = target[:, 0].to(self.device)
                
                # 前向传播
                if self.args.ablation_type == 'tip_adapter' and hasattr(self, 'tip_adapter'):
                    # Tip-Adapter: 使用缓存分类
                    image_features = model.image_encoder(img_data)
                    text_features = model.encode_text(text_data)
                    fused = 0.5 * image_features + 0.5 * text_features
                    embedding = model.shared_embedding(fused)
                    state_logits = self.tip_adapter(embedding)
                else:
                    state_logits, _, _, _ = self.forward_with_ablation(model, img_data, text_data)
                
                pred_labels = torch.argmax(state_logits, dim=1)
                
                all_preds.append(pred_labels.cpu())
                all_targets.append(state_labels.cpu())
                
                correct = (pred_labels == state_labels).sum().item()
                accuracy = correct / state_labels.shape[0]
                metric_logger.update(accuracy=accuracy)
        
        metric_logger.synchronize_between_processes()
        
        # 合并预测和标签
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        # 计算指标
        overall_accuracy = np.mean(all_preds == all_targets)
        
        from sklearn.metrics import f1_score, precision_score, recall_score
        
        macro_f1 = f1_score(all_targets, all_preds, average='macro')
        mprecision = precision_score(all_targets, all_preds, average='macro')
        mrecall = recall_score(all_targets, all_preds, average='macro')
        
        # 计算mDice
        def calculate_dice(y_true, y_pred, class_id):
            y_true_class = (y_true == class_id).astype(int)
            y_pred_class = (y_pred == class_id).astype(int)
            intersection = np.sum(y_true_class * y_pred_class)
            union = np.sum(y_true_class) + np.sum(y_pred_class)
            return 2 * intersection / (union + 1e-10)
        
        classes = np.unique(np.concatenate([all_targets, all_preds]))
        dice_scores = []
        for cls in classes:
            dice = calculate_dice(all_targets, all_preds, cls)
            dice_scores.append(dice)
        mdice = np.mean(dice_scores)
        
        # 每个状态的准确率
        state_accuracies = {}
        label_names = {v: k for k, v in label_mapping.items()}
        
        for state_id in np.unique(all_targets):
            state_mask = (all_targets == state_id)
            state_correct = np.sum(all_preds[state_mask] == all_targets[state_mask])
            state_total = np.sum(state_mask)
            state_acc = state_correct / state_total
            state_name = label_names.get(state_id, f"State {state_id}")
            state_accuracies[state_name] = state_acc
        
        log_msg = f"\n{'='*80}\nEvaluation Results\n{'='*80}\n"
        log_msg += f"Overall Accuracy: {overall_accuracy:.4f}\n"
        log_msg += f"mPrecision: {mprecision:.4f}\n"
        log_msg += f"mRecall: {mrecall:.4f}\n"
        log_msg += f"F1 Score: {macro_f1:.4f}\n"
        log_msg += f"mDice: {mdice:.4f}\n"
        log_msg += f"Macro-F1: {macro_f1:.4f}\n"
        log_msg += f"State-wise Accuracies:\n"
        for state_name, acc in state_accuracies.items():
            log_msg += f"  {state_name}: {acc:.4f} ({acc*100:.1f}%)\n"
        log_msg += f"{'='*80}"
        print(log_msg)
        
        if log_file:
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(log_msg + '\n')
        
        return {
            'accuracy': overall_accuracy,
            'macro_f1': macro_f1,
            'mprecision': mprecision,
            'mrecall': mrecall,
            'f1': macro_f1,
            'mdice': mdice,
            'state_accuracies': state_accuracies
        }
    
    def run(self):
        """
        运行消融实验
        """
        # 加载数据
        dataset, species_data = self.load_data()
        
        # 创建输出目录
        os.makedirs(self.args.output_dir, exist_ok=True)
        
        # 对指定品种执行实验
        species = self.args.target_species
        print(f"\n{'='*100}")
        print(f"Ablation Study: {self.args.ablation_type}")
        print(f"Target Species: {species}")
        print(f"{'='*100}")
        
        # 分割训练和测试索引
        test_indices = species_data[species]
        train_indices = []
        for s, indices in species_data.items():
            if s != species:
                train_indices.extend(indices)
        
        print(f"Train samples: {len(train_indices)}, Test samples: {len(test_indices)}")
        
        # 训练和评估
        stats = self.train_and_evaluate(train_indices, test_indices, dataset, species)
        
        # 保存结果
        results = {
            'ablation_type': self.args.ablation_type,
            'species': species,
            'species_lambda': self.args.species_lambda,
            'k_shot': self.args.k_shot,
            'accuracy': stats['accuracy'],
            'macro_f1': stats['macro_f1'],
            'mprecision': stats['mprecision'],
            'mrecall': stats['mrecall'],
            'f1': stats['f1'],
            'mdice': stats['mdice'],
            'state_accuracies': stats['state_accuracies']
        }
        
        result_file = os.path.join(
            self.args.output_dir,
            f'results_{species}_{self.args.ablation_type}_lambda{self.args.species_lambda}.json'
        )
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n{'='*100}")
        print(f"Ablation Study Completed: {self.args.ablation_type}")
        print(f"Results saved to: {result_file}")
        print(f"{'='*100}")
        
        return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./multimodal_dataset')
    parser.add_argument('--split_root', type=str, default='./data/tcm')
    parser.add_argument('--dataset', type=str, default='tcm')
    parser.add_argument('--output_dir', type=str, default='./outputs/ablation_studies/')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--k_shot', type=int, default=1)
    parser.add_argument('--species_lambda', type=float, default=0.05)
    parser.add_argument('--target_species', type=str, default='山楂', help='目标品种')
    parser.add_argument('--ablation_type', type=str, default='full',
                        choices=['full', 
                                'no_cggm_no_grl',      # 实验1: 基准
                                'no_cggm_with_grl',    # 实验2: 仅GRL
                                'with_cggm_no_grl',    # 实验3: 仅CGGM
                                'mhfn',                # 对比: 多头注意力融合
                                'cdan',                # 对比: 条件域对抗
                                'clip_adapter',        # 对比: CLIP Adapter
                                'coral',               # 对比: CORAL领域对齐
                                'tip_adapter',         # 对比: Tip-Adapter
                                'dann',                # 对比: DANN域对抗
                                'linear_probe',        # 对比: Linear Probe
                                'coop',                # 对比: CoOp提示词学习
                                'bitfit',              # 对比: BitFit (只训练bias)
                                ],
                        help='消融/对比类型')
    parser.add_argument('--imsize', type=int, default=224)
    parser.add_argument('--max_query_len', type=int, default=77)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--num_species', type=int, default=13)
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--distance', type=str, default='euclidean')
    parser.add_argument('--model', type=str, default='ViT-B/32')
    parser.add_argument('--metadata_path', type=str, default=None, help='metadata.json路径')
    parser.add_argument('--dataset_root', type=str, default='./multimodal_dataset', help='数据集根目录')
    
    args = parser.parse_args()
    
    # 创建训练器并运行
    trainer = AblationTrainer(args)
    results = trainer.run()
    
    print(f"\nAblation study completed!")

if __name__ == '__main__':
    main()
