#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
officehome_dataset.py - Office-Home 数据加载与 LODO 划分

Office-Home 结构: <root>/<domain>/<class>/*.jpg
- 4 域: Art, Clipart, Product, "Real World"
- 65 类，四域类名一致（union == intersection == 65）

本文件复用 pacs_dataset.py 的 LODO 协议：
  - 4 域轮流出测试域，其余 3 域作训练
  - 训练域内随机划 15% 作验证（模型选择）
  - 少样本支持集: 每 (训练域, 类别) 采样 k 个（默认 k=1，与主论文一致）
"""
import os
import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import clip

# ============================================================
# 常量（域目录名以官方 zip 实际为准；"Real World" 含空格）
# ============================================================
DOMAINS = ['Art', 'Clipart', 'Product', 'Real World']

# 65 类（从数据目录动态发现并排序，保证四域一致）
_CLASS_CACHE = None


def discover_classes(root):
    """扫描 root 下所有域的类目录，返回排序后的 65 类名列表"""
    global _CLASS_CACHE
    if _CLASS_CACHE is not None:
        return _CLASS_CACHE
    names = set()
    for dom in DOMAINS:
        dd = os.path.join(root, dom)
        if not os.path.isdir(dd):
            continue
        for c in os.listdir(dd):
            if os.path.isdir(os.path.join(dd, c)):
                names.add(c)
    _CLASS_CACHE = sorted(names)
    return _CLASS_CACHE


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(PROJECT_DIR, 'datasets', 'office_home', 'OfficeHomeDataset_10072016')

# 类名占位（真正使用前会由 discover_classes 覆盖）
CLASSES = []


def get_classes(root=None):
    if root is None:
        root = DEFAULT_ROOT
    return discover_classes(root)


# ============================================================
# 文本 prompts
# ============================================================
def load_text_prompts(root=None):
    """Office-Home 无类别语义文本；默认返回通用 prompt（实际以 --neutral_text 为准）"""
    classes = get_classes(root)
    return {c: c.replace('_', ' ').lower() for c in classes}


# ============================================================
# 扫描
# ============================================================
def scan_officehome(root):
    """扫描 Office-Home；返回 samples: list of {path, domain, domain_id, class_name, class_id}"""
    classes = get_classes(root)
    cls2id = {c: i for i, c in enumerate(classes)}
    samples = []
    for dom_id, dom in enumerate(DOMAINS):
        dom_dir = os.path.join(root, dom)
        if not os.path.isdir(dom_dir):
            raise FileNotFoundError(f'Domain dir not found: {dom_dir}')
        for cls in classes:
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
                        'class_id': cls2id[cls],
                    })
    return samples


def build_lodo_split(samples, test_domain, val_ratio=0.15, k_shot=1, seed=42):
    """LODO 划分 -> (support, val, test)"""
    rng = random.Random(seed)

    test = [s for s in samples if s['domain'] == test_domain]
    train_pool = [s for s in samples if s['domain'] != test_domain]

    train_pool = train_pool[:]
    rng.shuffle(train_pool)
    n_val = int(len(train_pool) * val_ratio)
    val = train_pool[:n_val]
    remaining = train_pool[n_val:]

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
class OfficeHomeDataset(Dataset):
    def __init__(self, samples, prompts, classes, train=False, strong_aug=False, cache=False):
        self.samples = samples
        self.prompts = prompts
        self.classes = list(classes)
        self.train = train
        # cache=True: 缓存"解码+resize 224"后的 uint8 数组，避免每个 epoch 重复解码
        # （val 集每个 epoch 都要评估，缓存可大幅提速；不改动任何增强/预处理结果）
        self.cache = cache
        self._buf = [None] * len(samples) if cache else None
        self._norm = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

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
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ])

        self.text_tokens = {}
        for cls in self.classes:
            self.text_tokens[cls] = clip.tokenize(self.prompts[cls], truncate=True)[0]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        if self._buf is not None:
            # 缓存路径：与 val 的 Resize(224)+ToTensor+Normalize 完全等价
            av = self._buf[idx]
            if av is None:
                try:
                    img = Image.open(s['path']).convert('RGB').resize((224, 224))
                except Exception:
                    img = Image.new('RGB', (224, 224), (128, 128, 128))
                import numpy as _np
                av = _np.asarray(img, dtype=_np.uint8)
                self._buf[idx] = av
            image = self._norm(torch.from_numpy(av).permute(2, 0, 1).float().div_(255.0))
        else:
            try:
                image = Image.open(s['path']).convert('RGB')
            except Exception:
                image = Image.new('RGB', (224, 224), (128, 128, 128))
            image = self.transform(image)
        token_ids = self.text_tokens[s['class_name']]
        return image, token_ids, s['class_id'], s['domain_id']


def build_dataloaders(root, test_domain, prompts, k_shot=1, batch_size=8,
                      val_ratio=0.15, seed=42, num_workers=0, neutral_text=False,
                      strong_aug=False, eval_batch_size=None):
    """构建 LODO 的 support/val/test DataLoader（与 PACS 口径一致）

    eval_batch_size: val/test 的推理 batch（仅影响速度，不影响精度）
    """
    classes = get_classes(root)
    if neutral_text:
        prompts = {c: 'a photo' for c in classes}
    samples = scan_officehome(root)
    support, val, test = build_lodo_split(
        samples, test_domain, val_ratio=val_ratio, k_shot=k_shot, seed=seed)

    eb = eval_batch_size or max(batch_size, 128)
    support_ds = OfficeHomeDataset(support, prompts, classes, train=True, strong_aug=strong_aug)
    val_ds = OfficeHomeDataset(val, prompts, classes, train=False, cache=True)
    test_ds = OfficeHomeDataset(test, prompts, classes, train=False)

    support_loader = DataLoader(support_ds, batch_size=batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=eb, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=eb, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return support_loader, val_loader, test_loader, (support, val, test)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=DEFAULT_ROOT)
    ap.add_argument('--test-domain', default='Art')
    ap.add_argument('--k-shot', type=int, default=1)
    args = ap.parse_args()

    classes = get_classes(args.data_dir)
    print(f'num classes: {len(classes)}')
    samples = scan_officehome(args.data_dir)
    print(f'Total samples: {len(samples)}')
    for dom in DOMAINS:
        c = sum(1 for s in samples if s['domain'] == dom)
        print(f'  {dom}: {c}')
    support, val, test = build_lodo_split(samples, args.test_domain, k_shot=args.k_shot)
    print(f'LODO test={args.test_domain} k={args.k_shot}: '
          f'support={len(support)}, val={len(val)}, test={len(test)}')
