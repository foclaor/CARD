#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pacs_dataset.py - PACS 数据加载与 LODO 划分

PACS 结构: <root>/PACS/<domain>/<class>/*.jpg
- 4 风格域: art_painting, cartoon, photo, sketch
- 7 类别  : dog, elephant, giraffe, guitar, horse, house, person

LODO 协议: 4 域轮流出测试域，其余 3 域作训练；
训练域内随机划 15% 作验证（模型选择）；
少样本支持集: 每 (训练域, 类别) 采样 k 个样本（默认 k=1，与主论文一致）。
"""
import os
import json
import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import clip

# ============================================================
# 常量
# ============================================================
DOMAINS = ['art_painting', 'cartoon', 'photo', 'sketch']
CLASSES = ['dog', 'elephant', 'giraffe', 'guitar', 'horse', 'house', 'person']

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# 文本 prompts
# ============================================================
def load_text_prompts(prompt_file=None):
    """加载 pacs_text_prompts.json -> {class_name: prompt}"""
    if prompt_file is None:
        prompt_file = os.path.join(PROJECT_DIR, 'pacs_text_prompts.json')
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return json.load(f)


# ============================================================
# 扫描 PACS
# ============================================================
def scan_pacs(root):
    """
    扫描 PACS 数据集。

    Args:
        root: PACS 根目录（含 art_painting/... 4 域），即 .../PACS
    Returns:
        samples: list of dict {path, domain, class_name, class_id, domain_id}
    """
    samples = []
    for dom_id, dom in enumerate(DOMAINS):
        dom_dir = os.path.join(root, dom)
        if not os.path.isdir(dom_dir):
            raise FileNotFoundError(f'Domain dir not found: {dom_dir}')
        for cls_id, cls in enumerate(CLASSES):
            cls_dir = os.path.join(dom_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fn in os.listdir(cls_dir):
                if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                    samples.append({
                        'path': os.path.join(cls_dir, fn),
                        'domain': dom,
                        'domain_id': dom_id,
                        'class_name': cls,
                        'class_id': cls_id,
                    })
    return samples


def build_lodo_split(samples, test_domain, val_ratio=0.15, k_shot=1, seed=42):
    """
    构建 LODO 划分。

    Returns:
        support, val, test: list of sample dicts
    """
    rng = random.Random(seed)

    test = [s for s in samples if s['domain'] == test_domain]
    train_pool = [s for s in samples if s['domain'] != test_domain]

    # 训练域内划 15% 作验证（模型选择）
    train_pool = train_pool[:]
    rng.shuffle(train_pool)
    n_val = int(len(train_pool) * val_ratio)
    val = train_pool[:n_val]
    remaining = train_pool[n_val:]

    # 支持集: k_shot>0 时每 (训练域, 类别) 采样 k_shot 个；k_shot<=0 时使用全部剩余（全量监督）
    if k_shot is None or k_shot <= 0:
        support = remaining
    else:
        buckets = defaultdict(list)
        for s in remaining:
            buckets[(s['domain'], s['class_name'])].append(s)
        support = []
        for key in sorted(buckets.keys()):
            pool = buckets[key][:]
            rng.shuffle(pool)
            support.extend(pool[:k_shot])

    return support, val, test


# ============================================================
# Dataset
# ============================================================
class PACSDataset(Dataset):
    def __init__(self, samples, prompts, train=False, strong_aug=False):
        """
        Args:
            samples: list of sample dicts
            prompts: {class_name: prompt}
            train: 是否启用训练增强
            strong_aug: 更强增强（RandomResizedCrop + RandAugment），用于 Ours 调优
        """
        self.samples = samples
        self.prompts = prompts
        self.train = train

        if train and strong_aug:
            ops = [
                transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
            ]
            try:
                ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
            except Exception:
                pass
            ops += [
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ]
            self.transform = transforms.Compose(ops)
        elif train:
            # 论文 3.1: resize224 + 随机水平翻转 + 随机旋转±15° + 颜色抖动±20%
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ])
        else:
            # 测试: 不施加数据增强
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ])

        # 预计算文本 token
        self.text_tokens = {}
        for cls in CLASSES:
            self.text_tokens[cls] = clip.tokenize(self.prompts[cls], truncate=True)[0]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        try:
            image = Image.open(s['path']).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), (128, 128, 128))
        image = self.transform(image)

        token_ids = self.text_tokens[s['class_name']]
        return image, token_ids, s['class_id'], s['domain_id']


def build_dataloaders(root, test_domain, prompts, k_shot=1, batch_size=8,
                      val_ratio=0.15, seed=42, num_workers=0, neutral_text=False,
                      strong_aug=False):
    """一步构建 LODO 的 support/val/test DataLoader

    neutral_text=True: 文本退化为中性 "a photo"（去掉类别名语义，用于诊断）
    strong_aug=True: 训练集使用更强增强（用于 Ours 调优）
    """
    if neutral_text:
        prompts = {c: 'a photo' for c in CLASSES}
    samples = scan_pacs(root)
    support, val, test = build_lodo_split(
        samples, test_domain, val_ratio=val_ratio, k_shot=k_shot, seed=seed)

    support_ds = PACSDataset(support, prompts, train=True, strong_aug=strong_aug)
    val_ds = PACSDataset(val, prompts, train=False)
    test_ds = PACSDataset(test, prompts, train=False)

    support_loader = DataLoader(support_ds, batch_size=batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return support_loader, val_loader, test_loader, (support, val, test)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(PROJECT_DIR, 'datasets', 'pacs_raw', 'PACS'))
    ap.add_argument('--test-domain', default='photo')
    ap.add_argument('--k-shot', type=int, default=1)
    args = ap.parse_args()

    prompts = load_text_prompts()
    samples = scan_pacs(args.data_dir)
    print(f'Total samples: {len(samples)}')
    for dom in DOMAINS:
        c = sum(1 for s in samples if s['domain'] == dom)
        print(f'  {dom}: {c}')
    support, val, test = build_lodo_split(samples, args.test_domain, k_shot=args.k_shot)
    print(f'LODO test={args.test_domain} k={args.k_shot}: '
          f'support={len(support)}, val={len(val)}, test={len(test)}')
