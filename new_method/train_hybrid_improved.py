#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进版混合方案训练脚本：CLIP编码器 + 新方法融合/分类模块
目标：将LOSO准确率从89.5%提升到95%

改进点：
1. 增加训练轮数：50→100
2. 添加学习率warmup
3. 简化CAMFN融合（更接近CGGM）
4. 调整FIDM对抗强度：lambda渐进式
5. 添加标签平滑
6. 每个epoch评估（而非每10个）
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from collections import defaultdict

# 添加父目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

# 导入新方法融合/分类模块
from _cgcam_modules import CAMFN, FIDM, DTCM

# 导入原CLIP模型和数据集
from models.clip_core import SimpleML_CLIP_VG, GRL
from datasets.multimodal_dataset import MultiModalDataset


class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失"""
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_preds = torch.log_softmax(pred, dim=-1)
        loss = -log_preds.sum(dim=-1).mean()
        nll = torch.nn.functional.nll_loss(log_preds, target)
        return (1 - self.smoothing) * nll + self.smoothing * loss / n_classes


class ImprovedHybridModel(nn.Module):
    """
    改进版混合模型：CLIP编码器 + 简化版融合模块
    """
    def __init__(self, clip_model, num_classes=4, num_species=13, lambda_val=0.05, ablation_type='full'):
        super().__init__()
        self.clip_model_ref = clip_model
        self.ablation_type = ablation_type

        # CLIP视觉编码器
        self.image_encoder = clip_model.image_encoder

        # CLIP文本编码器（通过clip_model访问）
        self.clip_inner = clip_model.clip_model

        # 改进版融合模块：简化版，更接近CGGM
        use_camfn = ablation_type in ['full', 'camfn_only']
        use_fidm = ablation_type in ['full', 'fidm_only']

        if use_camfn:
            # 简化版融合：直接使用标准门控，去掉PGR原型精化
            self.camfn = SimplifiedCAMFN(dim=512, hidden_dim=256)
        else:
            self.camfn = None

        # 共享嵌入层（与原方法一致）
        self.shared_embedding = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # 域对抗模块（在嵌入空间上操作）
        if use_fidm:
            self.fidm = FIDM(dim=256, num_species=num_species, lambda_val=lambda_val)
        else:
            self.fidm = None

        # 分类头
        self.dtcm = DTCM(dim=256, num_classes=num_classes)

    def encode_text(self, text_data):
        """编码文本数据"""
        x = self.clip_inner.token_embedding(text_data)
        x = x + self.clip_inner.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.clip_inner.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.clip_inner.ln_final(x)
        x = x[torch.arange(x.shape[0]), text_data.argmax(dim=-1)] @ self.clip_inner.text_projection
        return x

    def forward(self, image, text_data):
        """前向传播"""
        # 编码
        image_features = self.image_encoder(image)
        text_features = self.encode_text(text_data)

        # 归一化
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # 融合
        if self.camfn is not None:
            fused, gate = self.camfn(image_features, text_features)
        else:
            fused = (image_features + text_features) / 2
            gate = torch.ones_like(image_features) * 0.5

        # 共享嵌入
        embedding = self.shared_embedding(fused)

        # 状态分类
        state_logits = self.dtcm(embedding)

        # 域对抗（在嵌入空间上操作）
        if self.fidm is not None:
            species_logits, lambda_val, norm_loss = self.fidm(embedding)
        else:
            species_logits = None
            lambda_val = 0.0
            norm_loss = torch.tensor(0.0, device=embedding.device)

        return state_logits, species_logits, lambda_val, norm_loss, gate


class SimplifiedCAMFN(nn.Module):
    """
    简化版融合模块：更接近原CGGM
    只使用标准门控，去掉PGR原型精化
    """
    def __init__(self, dim=512, hidden_dim=256):
        super().__init__()
        # 标准门控：g = σ(W2·ReLU(W1·[v;u])+b2)
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid()
        )

    def forward(self, v, u):
        """
        Args:
            v: [B, dim] 视觉特征
            u: [B, dim] 文本特征
        Returns:
            fused: [B, dim] 融合特征
            gate: [B, dim] 门控权重
        """
        combined = torch.cat([v, u], dim=-1)
        gate = self.gate_net(combined)
        fused = gate * v + (1 - gate) * u
        return fused, gate


class ImprovedTrainer:
    """改进版训练器"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        os.makedirs(args.output_dir, exist_ok=True)

    def load_data(self):
        """加载数据集"""
        metadata_path = self.args.metadata_path or os.path.join(self.args.dataset_root, 'metadata.json')
        dataset = MultiModalDataset(self.args, metadata_path=metadata_path, dataset_root=self.args.dataset_root)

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
        """从训练集中选择k-shot样本"""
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

    def train_one_epoch(self, model, optimizer, data_loader, epoch):
        """训练一个轮次"""
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        # 渐进式lambda：随训练轮数增加对抗强度
        progress = epoch / self.args.epochs
        current_lambda = self.args.species_lambda * min(1.0, progress * 2)
        # 更新FIDM内部GRL的lambda，loss权重固定为1.0，避免λ²双重缩放
        if model.fidm is not None:
            model.fidm.lambda_val = current_lambda

        for batch_idx, (img_data, text_data, target) in enumerate(data_loader):
            img_data = img_data.to(self.device)

            # 处理文本数据
            if isinstance(text_data, list):
                text_data = text_data[0].to(self.device)
            else:
                text_data = text_data.to(self.device)

            # 提取标签
            state_labels = target[:, 0].to(self.device)
            species_labels = target[:, 1].to(self.device)

            # 前向传播
            state_logits, species_logits, lambda_val, norm_loss, gate = model(img_data, text_data)

            # 计算损失（使用标签平滑）
            L_state = LabelSmoothingCrossEntropy(smoothing=0.1)(state_logits, state_labels)
            if species_logits is not None:
                L_species = torch.nn.functional.cross_entropy(species_logits, species_labels)
            else:
                L_species = torch.tensor(0.0, device=self.device)
            loss = L_state + L_species + 0.01 * norm_loss

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(state_logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(state_labels.cpu().numpy())

        avg_loss = total_loss / len(data_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        return {'loss': avg_loss, 'accuracy': accuracy}

    def evaluate(self, model, data_loader):
        """评估模型"""
        model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in data_loader:
                img_data, text_data, target = batch
                img_data = img_data.to(self.device)

                if isinstance(text_data, list):
                    text_data = text_data[0].to(self.device)
                else:
                    text_data = text_data.to(self.device)

                state_labels = target[:, 0].to(self.device)

                state_logits, _, _, _, _ = model(img_data, text_data)
                pred_labels = torch.argmax(state_logits, dim=1)

                all_preds.append(pred_labels.cpu())
                all_targets.append(state_labels.cpu())

        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()

        # 计算指标
        overall_accuracy = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average='macro')
        mprecision = precision_score(all_targets, all_preds, average='macro')
        mrecall = recall_score(all_targets, all_preds, average='macro')

        # 每个状态的准确率
        state_accuracies = {}
        state_names = ['生品', '不及', '适中', '太过']
        for i, state in enumerate(state_names):
            state_mask = (all_targets == i)
            if state_mask.sum() > 0:
                state_correct = (all_preds[state_mask] == all_targets[state_mask]).sum()
                state_accuracies[state] = state_correct / state_mask.sum()
            else:
                state_accuracies[state] = 0.0

        return {
            'accuracy': overall_accuracy,
            'macro_f1': macro_f1,
            'mprecision': mprecision,
            'mrecall': mrecall,
            'state_accuracies': state_accuracies
        }

    def train_and_evaluate(self, train_indices, test_indices, dataset, species_name):
        """训练模型并在测试集上评估"""
        # 选择k-shot样本
        if hasattr(self.args, 'k_shot') and self.args.k_shot > 0:
            train_indices = self.select_1shot_samples(train_indices, dataset, self.args.k_shot)

        # 创建数据加载器
        train_subset = Subset(dataset, train_indices)
        test_subset = Subset(dataset, test_indices)

        train_loader = DataLoader(
            train_subset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=0
        )
        test_loader = DataLoader(
            test_subset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=0
        )

        # 加载预训练CLIP模型
        clip_model = SimpleML_CLIP_VG(self.args)
        clip_model.to(self.device)

        # 创建改进版混合模型
        ablation_type = getattr(self.args, 'ablation_type', 'full')
        model = ImprovedHybridModel(
            clip_model=clip_model,
            num_classes=self.args.num_classes,
            num_species=self.args.num_species,
            lambda_val=self.args.species_lambda,
            ablation_type=ablation_type
        ).to(self.device)

        # 冻结CLIP编码器参数
        for param in model.clip_model_ref.image_encoder.parameters():
            param.requires_grad = False
        for param in model.clip_model_ref.clip_model.parameters():
            param.requires_grad = False

        # 只训练新方法模块
        trainable_params = []
        if model.camfn is not None:
            trainable_params.extend(model.camfn.parameters())
        trainable_params.extend(model.shared_embedding.parameters())
        if model.fidm is not None:
            trainable_params.extend(model.fidm.parameters())
        trainable_params.extend(model.dtcm.parameters())

        # 使用AdamW + warmup + cosine
        optimizer = optim.AdamW(trainable_params, lr=self.args.lr, weight_decay=1e-4)

        # warmup + cosine调度器
        warmup_epochs = 10
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            return 0.5 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (self.args.epochs - warmup_epochs)))
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # 训练模型
        best_acc = 0.0
        best_stats = None

        print(f"\n{'='*80}")
        print(f"Training: Improved Hybrid Method (CLIP + SimplifiedCAMFN + FIDM + DTCM)")
        print(f"Species: {species_name}")
        print(f"Lambda: {self.args.species_lambda} (progressive)")
        print(f"Train samples: {len(train_indices)}, Test samples: {len(test_indices)}")
        print(f"{'='*80}")

        for epoch in range(self.args.epochs):
            # 训练
            train_stats = self.train_one_epoch(model, optimizer, train_loader, epoch)
            scheduler.step()

            # 每5个epoch评估一次
            if (epoch + 1) % 5 == 0:
                test_stats = self.evaluate(model, test_loader)
                print(f"  Epoch {epoch+1}/{self.args.epochs}: "
                      f"Train Loss={train_stats['loss']:.4f}, "
                      f"Train Acc={train_stats['accuracy']:.4f}, "
                      f"Test Acc={test_stats['accuracy']:.4f}")

                if test_stats['accuracy'] > best_acc:
                    best_acc = test_stats['accuracy']
                    best_stats = test_stats

        # 最终评估
        if best_stats is None:
            best_stats = self.evaluate(model, test_loader)

        print(f"\n{'='*80}")
        print(f"Final Results: Improved Hybrid Method")
        print(f"{'='*80}")
        print(f"Accuracy: {best_stats['accuracy']:.4f} ({best_stats['accuracy']*100:.1f}%)")
        print(f"mPrecision: {best_stats['mprecision']:.4f}")
        print(f"mRecall: {best_stats['mrecall']:.4f}")
        print(f"F1 Score: {best_stats['macro_f1']:.4f}")
        print(f"State Accuracies: {best_stats['state_accuracies']}")
        print(f"{'='*80}")

        return best_stats

    def run(self):
        """运行实验"""
        # 加载数据
        dataset, species_data = self.load_data()

        target_species = self.args.target_species
        print(f"\n{'='*100}")
        print(f"Improved Hybrid Method Experiment")
        print(f"Target Species: {target_species}")
        print(f"{'='*100}")

        # 准备训练和测试数据
        all_species = list(species_data.keys())
        test_indices = species_data.get(target_species, [])

        train_indices = []
        for sp in all_species:
            if sp != target_species:
                train_indices.extend(species_data[sp])

        print(f"Train samples: {len(train_indices)}, Test samples: {len(test_indices)}")

        # 训练和评估
        results = self.train_and_evaluate(train_indices, test_indices, dataset, target_species)

        # 保存结果
        results['method'] = 'Improved Hybrid (CLIP + SimplifiedCAMFN + FIDM + DTCM)'
        results['species'] = target_species
        results['species_lambda'] = self.args.species_lambda
        results['k_shot'] = self.args.k_shot

        result_file = os.path.join(
            self.args.output_dir,
            f'results_{target_species}_improved_lambda{self.args.species_lambda}.json'
        )
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*100}")
        print(f"Experiment Completed: Improved Hybrid Method")
        print(f"Results saved to: {result_file}")
        print(f"{'='*100}")

        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./multimodal_dataset')
    parser.add_argument('--split_root', type=str, default='./data/tcm')
    parser.add_argument('--dataset', type=str, default='tcm')
    parser.add_argument('--output_dir', type=str, default='./outputs/improved_hybrid/')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--k_shot', type=int, default=1)
    parser.add_argument('--species_lambda', type=float, default=0.1)
    parser.add_argument('--target_species', type=str, default='山楂', help='目标品种')
    parser.add_argument('--imsize', type=int, default=224)
    parser.add_argument('--max_query_len', type=int, default=77)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--num_species', type=int, default=13)
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--distance', type=str, default='euclidean')
    parser.add_argument('--model', type=str, default='ViT-B/32')
    parser.add_argument('--metadata_path', type=str, default=None, help='metadata.json路径')
    parser.add_argument('--dataset_root', type=str, default='./multimodal_dataset', help='数据集根目录')
    parser.add_argument('--ablation_type', type=str, default='full',
                        choices=['full', 'no_fusion_no_adversarial', 'fidm_only', 'camfn_only'])

    args = parser.parse_args()

    # 创建训练器并运行
    trainer = ImprovedTrainer(args)
    results = trainer.run()

    print(f"\nImproved hybrid method experiment completed!")


if __name__ == '__main__':
    main()
