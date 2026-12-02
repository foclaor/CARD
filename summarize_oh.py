#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize_oh.py - 汇总 Office-Home 主对比结果

读取 <results-dir>/<model>/<domain>/seed*.json，输出：
  1. 4 域 + 均值±std 的准确率表（Markdown）
  2. Ours vs 各基线的配对 t 检验 p 值（配对单元 = 域 × 种子）

用法:
  python summarize_oh.py --results-dir results_oh_general --ours ours
"""
import os
import json
import argparse
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DOMAIN_DIRS = ['Art', 'Clipart', 'Product', 'Real_World']
DOMAIN_DISP = ['Art', 'Clipart', 'Product', 'RealWorld']
SEEDS = [42, 123, 456, 789, 2024]

DISP = {
    'simple_fusion': 'SimpleFn', 'dann': 'DANN', 'mp_distillformer': 'MPF',
    'ldc_clip': 'LDC', 'clip_finetune': 'CLIP-FT', 'mma': 'MMA',
    'mhfn': 'MHFN', 'ours': 'Ours',
}
# 表格列顺序
COL_ORDER = ['simple_fusion', 'dann', 'mp_distillformer', 'ldc_clip',
             'clip_finetune', 'mma', 'mhfn', 'ours']


def load_acc(results_dir, model):
    """返回 {domain_dir: {seed: acc}}"""
    out = {}
    for dom in DOMAIN_DIRS:
        dd = os.path.join(results_dir, model, dom)
        if not os.path.isdir(dd):
            continue
        out[dom] = {}
        for s in SEEDS:
            fp = os.path.join(dd, f'seed{s}.json')
            if os.path.isfile(fp):
                with open(fp, 'r', encoding='utf-8') as f:
                    out[dom][s] = json.load(f)['accuracy']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default='results_oh_general')
    ap.add_argument('--ours', default='ours')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    rd = os.path.join(PROJECT_DIR, args.results_dir) if not os.path.isabs(args.results_dir) else args.results_dir

    models = [m for m in COL_ORDER if os.path.isdir(os.path.join(rd, m))]
    data = {m: load_acc(rd, m) for m in models}

    # ---- 表格 ----
    header = '| Domain | ' + ' | '.join(DISP.get(m, m) for m in models) + ' |'
    sep = '|' + '---|' * (len(models) + 1)
    lines = [header, sep]
    per_dom_stats = {}
    for dd, disp in zip(DOMAIN_DIRS, DOMAIN_DISP):
        row = [disp]
        for m in models:
            vals = list(data[m].get(dd, {}).values())
            if vals:
                row.append(f'{np.mean(vals):.4f}')
            else:
                row.append('-')
        lines.append('| ' + ' | '.join(row) + ' |')

    # mean ± std（对所有 域×种子 求）
    row = ['均值±std']
    for m in models:
        vals = []
        for dd in DOMAIN_DIRS:
            vals.extend(data[m].get(dd, {}).values())
        if vals:
            row.append(f'{np.mean(vals):.4f}±{np.std(vals):.4f}')
        else:
            row.append('-')
    lines.append('| ' + ' | '.join(row) + ' |')

    table_md = '\n'.join(lines)

    # ---- 配对 t 检验 ----
    ours_key = args.ours
    ours_map = _pairs(data.get(ours_key, {}))
    tt_lines = ['| Baseline | Ours mean | Base mean | Δ | t | p | 方向 |', '|---|---|---|---|---|---|---|']
    try:
        from scipy import stats
        have_scipy = True
    except Exception:
        have_scipy = False

    for m in models:
        if m == ours_key:
            continue
        base_map = _pairs(data[m])
        keys = sorted(set(ours_map) & set(base_map))
        if len(keys) < 2:
            tt_lines.append(f'| {DISP.get(m,m)} | - | - | - | - | - | 数据缺失 |')
            continue
        o = np.array([ours_map[k] for k in keys], dtype=float)
        b = np.array([base_map[k] for k in keys], dtype=float)
        d = o - b
        direction = 'Ours优' if d.mean() > 0 else '基线优'
        if have_scipy and np.std(d) > 0:
            t, p = stats.ttest_rel(o, b)
            tt_lines.append(f'| {DISP.get(m,m)} | {o.mean():.4f} | {b.mean():.4f} | '
                            f'{d.mean():+.4f} | {t:.3f} | {p:.3e} | {direction} |')
        else:
            tt_lines.append(f'| {DISP.get(m,m)} | {o.mean():.4f} | {b.mean():.4f} | '
                            f'{d.mean():+.4f} | - | - | {direction} |')
    tt_md = '\n'.join(tt_lines)

    print('=== 准确率表 ===')
    print(table_md)
    print()
    print('=== Ours vs 基线 配对 t 检验（配对单元 = 域×种子）===')
    print(tt_md)

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write('## Office-Home 准确率表\n\n' + table_md + '\n\n')
            f.write('## 配对 t 检验\n\n' + tt_md + '\n')
        print(f'\nwritten -> {args.out}')


def _pairs(dom_map):
    """{(domain_dir, seed): acc}"""
    d = {}
    for dd in DOMAIN_DIRS:
        for s, v in dom_map.get(dd, {}).items():
            d[(dd, s)] = v
    return d


if __name__ == '__main__':
    main()
