#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_officehome.py - Office-Home 跨域泛化 LODO 训练脚本

与 train_pacs.py 完全同口径（超参、中性文本、1-shot、评估/聚合），仅数据加载换成 Office-Home：
  - 4 域: Art, Clipart, Product, "Real World"；65 类
  - 15 epochs, AdamW(lr=1e-4, wd=1e-4), cosine + warmup 2, batch 8
  - 5 种子 (42,123,456,789,2024), 1-shot 支持集
  - 混合精度, CLIP ViT-B/32 (top-4 微调; CLIP-FT 全参)

用法:
  python train_officehome.py --data-dir ./datasets/office_home/OfficeHomeDataset_10072016 \
      --model ours --neutral_text --lodo --seeds 42,123,456,789,2024 --results-dir results_oh_general
"""
import os
import sys
import json
import math
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from officehome_dataset import (DOMAINS, build_dataloaders, load_text_prompts, get_classes,
                                DEFAULT_ROOT)  # noqa: E402
from pacs_models import build_model, MODEL_NAMES  # noqa: E402

RESULTS_DIR = os.path.join(PROJECT_DIR, 'results_officehome')

NUM_CLASSES = 65
CLASSES = []          # 由 main() 按 data_dir 动态填充


# ============================================================
# 工具
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(optimizer, base_lr, warmup_epochs, total_epochs, epoch):
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / max(1, warmup_epochs)
    else:
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * progress))
    for g in optimizer.param_groups:
        g['lr'] = lr
    return lr


def rotate_batch(images, rot_labels):
    out = images.clone()
    for k in range(1, 4):
        m = rot_labels == k
        if m.any():
            out[m] = torch.rot90(images[m], k, dims=[2, 3])
    return out


def compute_loss(name, model, out, images, token_ids, y, d):
    if name in ('ours', 'cfdnet', 'ours_no_fidm', 'oursnofidm', 'ours_no_text',
                'ours_no_fidm_no_text', 'ours_simple', 'ours_concat'):
        from pacs_models import cfdnet_loss
        return cfdnet_loss(out, y, d)
    if name == 'dann':
        from pacs_models import dann_loss
        return dann_loss(out, y, d)
    if name in ('mp_distillformer', 'mpdistillformer'):
        l_ce = F.cross_entropy(out['logits'], y)
        l_distill = model.compute_distill_loss(out['v'], out['u'], y)
        l_rot = torch.tensor(0.0, device=y.device)
        if 'rot_logits' in out:
            l_rot = F.cross_entropy(out['rot_logits'], out['rot_labels'])
        total = l_ce + 0.5 * l_distill + 0.1 * l_rot
        return total, {'l_state': l_ce.item(), 'l_distill': float(l_distill),
                       'l_rot': float(l_rot)}
    l = F.cross_entropy(out['logits'], y)
    return l, {'l_state': l.item()}


@torch.no_grad()
def evaluate(model, loader, device, name, tta=False):
    model.eval()
    preds, gts = [], []
    for images, token_ids, y, d in loader:
        images = images.to(device)
        token_ids = token_ids.to(device)
        with torch.cuda.amp.autocast():
            out = model(images, token_ids)
            logits = out['logits']
            if tta:
                out2 = model(torch.flip(images, dims=[3]), token_ids)
                logits = 0.5 * (logits + out2['logits'])
        preds.extend(logits.argmax(-1).cpu().numpy().tolist())
        gts.extend(y.numpy().tolist())
    acc = accuracy_score(gts, preds)
    return acc, preds, gts


@torch.no_grad()
def evaluate_ensemble(models, loader, device, tta=False):
    for m in models:
        m.eval()
    preds, gts = [], []
    for images, token_ids, y, d in loader:
        images = images.to(device)
        token_ids = token_ids.to(device)
        logits = None
        for m in models:
            with torch.cuda.amp.autocast():
                lg = m(images, token_ids)['logits'].float()
                if tta:
                    lg = 0.5 * (lg + m(torch.flip(images, dims=[3]), token_ids)['logits'].float())
            logits = lg if logits is None else logits + lg
        logits = logits / len(models)
        preds.extend(logits.argmax(-1).cpu().numpy().tolist())
        gts.extend(y.numpy().tolist())
    return accuracy_score(gts, preds), preds, gts


def metrics_dict(preds, gts):
    acc = accuracy_score(gts, preds)
    mf1 = f1_score(gts, preds, average='macro', zero_division=0)
    mp = precision_score(gts, preds, average='macro', zero_division=0)
    mr = recall_score(gts, preds, average='macro', zero_division=0)
    per_class = {}
    for cid, cname in enumerate(CLASSES):
        idx = [i for i, g in enumerate(gts) if g == cid]
        if idx:
            correct = sum(1 for i in idx if preds[i] == cid)
            per_class[cname] = round(correct / len(idx), 4)
        else:
            per_class[cname] = None
    return {'accuracy': round(float(acc), 4), 'macro_f1': round(float(mf1), 4),
            'mprecision': round(float(mp), 4), 'mrecall': round(float(mr), 4),
            'per_class': per_class}


# ============================================================
# 单折训练
# ============================================================
def train_one_fold(name, args, test_domain, seed, device, loaders=None):
    prompts = load_text_prompts(args.data_dir)
    if loaders is None:
        loaders = build_dataloaders(
            args.data_dir, test_domain, prompts, k_shot=args.k_shot,
            batch_size=args.batch_size, val_ratio=0.15, seed=seed,
            neutral_text=args.neutral_text, strong_aug=args.strong_aug,
            num_workers=args.num_workers)
    support_loader, val_loader, test_loader, _ = loaders

    set_seed(seed)
    model, ft = build_model(name, device=device, clip_freeze=args.clip_freeze,
                            backbone=args.backbone, prompts=prompts,
                            lambda_grl=args.lambda_grl,
                            num_classes=NUM_CLASSES, class_names=CLASSES)
    model = model.to(device)

    if args.text_freeze and hasattr(model, 'clip_model'):
        if hasattr(model.clip_model, 'transformer'):
            for p in model.clip_model.transformer.parameters():
                p.requires_grad = False
        if hasattr(model.clip_model, 'ln_final'):
            for p in model.clip_model.ln_final.parameters():
                p.requires_grad = False
        if hasattr(model.clip_model, 'text_projection') and model.clip_model.text_projection is not None:
            model.clip_model.text_projection.requires_grad = False

    if args.gate_bias and hasattr(model, 'camfn'):
        with torch.no_grad():
            model.camfn.gating.b2.data += args.gate_bias

    if name == 'clip_zero_shot':
        model.eval()
        test_acc, preds, gts = evaluate(model, test_loader, device, name, tta=args.tta)
        m = metrics_dict(preds, gts)
        m['best_val_acc'] = None
        m['trainable_params'] = 0
        m['total_params'] = sum(p.numel() for p in model.parameters())
        m['finetune'] = 'none'
        m['training_log'] = []
        print(f'    >> [{name}|{test_domain}|seed{seed}] ZERO-SHOT acc={m["accuracy"]:.4f} '
              f'f1={m["macro_f1"]:.4f}')
        return m, model

    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler()

    ema = None
    if args.ema:
        ema = {k: v.detach().float().clone()
               for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    best_val = -1.0
    best_state = None
    log = []

    for epoch in range(args.epochs):
        lr = cosine_lr(optimizer, args.lr, args.warmup, args.epochs, epoch)
        model.train()
        ep_loss = 0.0
        nb = 0
        for images, token_ids, y, d in support_loader:
            images = images.to(device)
            token_ids = token_ids.to(device)
            y = y.to(device)
            d = d.to(device)

            rot_labels = None
            rotate_images = None
            if name in ('mp_distillformer', 'mpdistillformer'):
                rot_labels = torch.randint(0, 4, (images.shape[0],), device=device)
                rotate_images = rotate_batch(images, rot_labels)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                if rotate_images is not None:
                    out = model(images, token_ids, rotate_images=rotate_images)
                    out['rot_labels'] = rot_labels
                else:
                    out = model(images, token_ids)
                loss, _ = compute_loss(name, model, out, images, token_ids, y, d)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k in ema:
                            ema[k].mul_(args.ema_decay).add_(v.float(), alpha=1.0 - args.ema_decay)
            ep_loss += loss.item()
            nb += 1

        # val 仅用于模型选择；--val-every N 表示每 N 个 epoch 才评估一次（末轮必评），
        # 8 个方法采用同一策略，公平一致（省去大量重复的 val 前向）
        do_val = ((epoch + 1) % args.val_every == 0) or (epoch == args.epochs - 1)
        val_acc = None
        if do_val:
            val_acc, _, _ = evaluate(model, val_loader, device, name, tta=args.tta)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        entry = {'epoch': epoch + 1, 'lr': round(lr, 6),
                 'loss': round(ep_loss / max(1, nb), 4),
                 'val_acc': round(val_acc, 4) if val_acc is not None else None}
        if args.log_test_every_epoch:
            t_acc, _, _ = evaluate(model, test_loader, device, name)
            entry['test_acc'] = round(float(t_acc), 4)
        log.append(entry)
        extra = f' test={entry["test_acc"]:.4f}' if 'test_acc' in entry else ''
        vtxt = f'{val_acc:.4f}' if val_acc is not None else '-'
        print(f'    [{name}|{test_domain}|seed{seed}] ep{epoch+1:02d}/{args.epochs} '
              f'loss={ep_loss/max(1,nb):.4f} val={vtxt}{extra}')

    if ema is not None:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: (ema[k] if k in ema else v) for k, v in model.state_dict().items()}, strict=False)
        ema_val, _, _ = evaluate(model, val_loader, device, name, tta=args.tta)
        print(f'    [ema] val={ema_val:.4f} (best_val={best_val:.4f})')
        if ema_val > best_val:
            best_val = ema_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(backup)

    if best_state is not None:
        model.load_state_dict(best_state)

    test_acc, preds, gts = evaluate(model, test_loader, device, name, tta=args.tta)
    m = metrics_dict(preds, gts)
    m['best_val_acc'] = round(float(best_val), 4)
    m['trainable_params'] = n_train
    m['total_params'] = n_total
    m['finetune'] = ft
    m['training_log'] = log
    print(f'    >> [{name}|{test_domain}|seed{seed}] TEST acc={m["accuracy"]:.4f} '
          f'f1={m["macro_f1"]:.4f} (best_val={best_val:.4f})')
    return m, model


# ============================================================
# 主流程
# ============================================================
def main():
    global CLASSES
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=DEFAULT_ROOT)
    ap.add_argument('--model', required=True, choices=MODEL_NAMES)
    ap.add_argument('--lodo', action='store_true', help='4 域轮流留一')
    ap.add_argument('--test-domain', default=None)
    ap.add_argument('--seeds', default='42,123,456,789,2024')
    ap.add_argument('--k-shot', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--num-workers', '--num_workers', dest='num_workers', type=int, default=0)
    ap.add_argument('--val-every', '--val_every', dest='val_every', type=int, default=1,
                    help='每 N 个 epoch 评估一次验证集（末轮必评），用于模型选择')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--results-dir', default=RESULTS_DIR)
    ap.add_argument('--log-test-every-epoch', action='store_true')
    ap.add_argument('--clip_freeze', '--clip-freeze', dest='clip_freeze',
                    default='top4', help='none|all|top1|top2|top4|top8|full')
    ap.add_argument('--tta', action='store_true', help='水平翻转测试时增强')
    ap.add_argument('--ema', action='store_true', help='EMA 权重（降低方差）')
    ap.add_argument('--ema-decay', '--ema_decay', dest='ema_decay', type=float, default=0.99)
    ap.add_argument('--strong-aug', '--strong_aug', dest='strong_aug', action='store_true')
    ap.add_argument('--text-freeze', '--text_freeze', dest='text_freeze', action='store_true')
    ap.add_argument('--gate-bias', '--gate_bias', dest='gate_bias', type=float, default=0.0)
    ap.add_argument('--test-adapt', '--test_adapt', dest='test_adapt', type=int, default=0)
    ap.add_argument('--adapt-lr', '--adapt_lr', dest='adapt_lr', type=float, default=2.5e-5)
    ap.add_argument('--ensemble', type=int, default=1, help='同 fold 内多模型集成数量（>1 启用）')
    ap.add_argument('--neutral_text', '--neutral-text', dest='neutral_text',
                    action='store_true')
    ap.add_argument('--backbone', default='clip', choices=['clip', 'resnet50'])
    ap.add_argument('--lambda-grl', '--lambda_grl', dest='lambda_grl', type=float, default=0.05)
    args = ap.parse_args()

    CLASSES = get_classes(args.data_dir)
    assert len(CLASSES) == NUM_CLASSES, f'expected {NUM_CLASSES} classes, got {len(CLASSES)}'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seeds = [int(s) for s in args.seeds.split(',')]
    domains = DOMAINS if args.lodo else [args.test_domain]

    out_dir = os.path.join(args.results_dir, args.model)
    os.makedirs(out_dir, exist_ok=True)

    for domain in domains:
        dom_dir = os.path.join(out_dir, domain.replace(' ', '_'))
        os.makedirs(dom_dir, exist_ok=True)
        seed_metrics = []
        for seed in seeds:
            print(f'\n{"="*64}\n# {args.model} | LODO test={domain} | seed={seed}\n{"="*64}')
            if args.ensemble > 1:
                prompts = load_text_prompts(args.data_dir)
                loaders = build_dataloaders(
                    args.data_dir, domain, prompts, k_shot=args.k_shot,
                    batch_size=args.batch_size, val_ratio=0.15, seed=seed,
                    neutral_text=args.neutral_text, strong_aug=args.strong_aug,
                    num_workers=args.num_workers)
                models = []
                m_last = None
                for k in range(args.ensemble):
                    m_last, mdl = train_one_fold(args.model, args, domain, seed + k, device, loaders=loaders)
                    models.append(mdl)
                eacc, epreds, egts = evaluate_ensemble(models, loaders[2], device, tta=args.tta)
                m = metrics_dict(epreds, egts)
                m['best_val_acc'] = m_last.get('best_val_acc')
                m['ensemble'] = len(models)
                m['training_log'] = m_last.get('training_log', [])
                print(f'    >> [ensemble x{len(models)}|{domain}|seed{seed}] acc={m["accuracy"]:.4f} '
                      f'f1={m["macro_f1"]:.4f}')
            else:
                m, _ = train_one_fold(args.model, args, domain, seed, device)
            with open(os.path.join(dom_dir, f'seed{seed}.json'), 'w', encoding='utf-8') as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
            seed_metrics.append(m)

        agg = aggregate(seed_metrics)
        agg['seeds'] = seeds
        agg['per_seed'] = [{k: m[k] for k in ('accuracy', 'macro_f1', 'mprecision', 'mrecall')}
                           for m in seed_metrics]
        with open(os.path.join(dom_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(agg, f, ensure_ascii=False, indent=2)
        with open(os.path.join(dom_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=2)
        print(f'>> {args.model} | {domain}: {agg}')


def aggregate(seed_metrics):
    keys = ['accuracy', 'macro_f1', 'mprecision', 'mrecall']
    out = {}
    for k in keys:
        vals = [m[k] for m in seed_metrics]
        out[k] = round(float(np.mean(vals)), 4)
        out[k + '_std'] = round(float(np.std(vals)), 4)
    return out


if __name__ == '__main__':
    main()
