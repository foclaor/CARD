import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ModalityClassifier(nn.Module):
    """
    模态分类器，用于评估各模态的性能
    """
    def __init__(self, input_dim, output_dim, hidden_dim=256):
        super(ModalityClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


class ModalityModulation(nn.Module):
    """
    模态调制模块，基于CGGM实现
    """
    def __init__(self, input_dim, num_modalities=3, output_dim=10):
        super(ModalityModulation, self).__init__()
        self.num_modalities = num_modalities
        self.classifiers = nn.ModuleList([
            ModalityClassifier(input_dim, output_dim)
            for _ in range(num_modalities)
        ])
    
    def compute_accuracy(self, preds, targets):
        """
        计算分类准确率
        """
        if preds.dim() == 2:
            preds = torch.argmax(preds, dim=1)
        correct = (preds == targets).float()
        accuracy = correct.mean()
        return accuracy
    
    def compute_cosine_similarity(self, grad1, grad2):
        """
        计算两个梯度的余弦相似度
        """
        grad1_flat = grad1.view(-1)
        grad2_flat = grad2.view(-1)
        similarity = F.cosine_similarity(grad1_flat.unsqueeze(0), grad2_flat.unsqueeze(0))
        return similarity.item()
    
    def forward(self, modality_features, targets):
        """
        前向传播，计算各模态的分类结果
        """
        cls_results = []
        accuracies = []
        
        for i in range(self.num_modalities):
            # 获取该模态的特征
            feat = modality_features[i]
            # 计算分类结果
            cls_result = self.classifiers[i](feat)
            cls_results.append(cls_result)
            # 计算准确率
            accuracy = self.compute_accuracy(cls_result, targets)
            accuracies.append(accuracy)
        
        return cls_results, accuracies
    
    def compute_modulation_weights(self, accuracies, prev_accuracies=None):
        """
        计算调制权重
        """
        if prev_accuracies is None:
            prev_accuracies = [0.5] * self.num_modalities
        
        # 计算准确率变化
        diffs = [accuracies[i] - prev_accuracies[i] for i in range(self.num_modalities)]
        diff_sum = sum(diffs) + 1e-8
        
        # 计算权重
        weights = [(diff_sum - diffs[i]) / diff_sum for i in range(self.num_modalities)]
        return weights
    
    def modulate_gradients(self, model, weights, modality_names=['encoders.0', 'encoders.1', 'encoders.2'], rou=1.3):
        """
        调制模型梯度
        """
        for i in range(self.num_modalities):
            for name, param in model.named_parameters():
                if modality_names[i] in name and param.grad is not None:
                    param.grad *= (weights[i] * rou)
        
    def compute_modulation_loss(self, weights, similarities):
        """
        计算调制损失
        """
        loss = np.sum(np.abs(weights)) - sum(weights[i] * similarities[i] for i in range(len(weights)))
        loss /= self.num_modalities
        return loss
