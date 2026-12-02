#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_oh_sweep.py - Office-Home 主对比批量驱动

按 (model, domain) 粒度并发执行，每个任务跑 5 个种子，中性文本、LODO 口径。
用法:
  python run_oh_sweep.py --results-dir results_oh_general --parallel 3
  python run_oh_sweep.py --models ours --results-dir results_oh_ours_opt \
      --extra "--tta --text-freeze --ensemble 3" --parallel 1
"""
import os
import sys
import time
import argparse
import subprocess

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS = ['simple_fusion', 'dann', 'mp_distillformer', 'ldc_clip',
          'clip_finetune', 'mma', 'mhfn', 'ours']
DOMAINS = ['Art', 'Clipart', 'Product', 'Real World']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--domains', default='|'.join(DOMAINS))
    ap.add_argument('--seeds', default='42,123,456,789,2024')
    ap.add_argument('--results-dir', default='results_oh_general')
    ap.add_argument('--data-dir', default='./datasets/office_home/OfficeHomeDataset_10072016')
    ap.add_argument('--parallel', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--val-every', type=int, default=3, help='每 N epoch 评估一次 val')
    ap.add_argument('--extra', default='', help='额外参数，如: "--tta --text-freeze"')
    ap.add_argument('--logs-dir', default='outputs/oh_logs')
    ap.add_argument('--skip-existing', action='store_true',
                    help='跳过已有全部 seed 结果的 (model, domain)')
    args = ap.parse_args()

    models = [m for m in args.models.split(',') if m]
    domains = [d for d in args.domains.split('|') if d]
    seeds = [s.strip() for s in args.seeds.split(',') if s.strip()]
    os.makedirs(args.logs_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    tasks = [(m, d) for m in models for d in domains]
    if args.skip_existing:
        kept = []
        for m, d in tasks:
            dtag = d.replace(' ', '_')
            rdir = os.path.join(args.results_dir, m, dtag)
            if os.path.isdir(rdir):
                existing = {f for f in os.listdir(rdir) if f.startswith('seed') and f.endswith('.json')}
                if len(existing) >= len(seeds):
                    print(f'[sweep] skip {m} | {d} (already {len(existing)} seeds)')
                    continue
            kept.append((m, d))
        tasks = kept
    extra = args.extra.split() if args.extra else []

    print(f'[sweep] {len(tasks)} tasks, parallel={args.parallel}, results={args.results_dir}')
    running = []          # list of (task, Popen, logf)
    pending = list(tasks)
    t0 = time.time()

    def launch(task):
        m, d = task
        tag = f'{m}__{d.replace(" ", "_")}'
        log_path = os.path.join(args.logs_dir, f'{tag}.log')
        cmd = [sys.executable, '-u', os.path.join(PROJECT_DIR, 'train_officehome.py'),
               '--data-dir', args.data_dir, '--model', m, '--neutral_text',
               '--test-domain', d, '--seeds', args.seeds, '--epochs', str(args.epochs),
               '--val-every', str(args.val_every),
               '--results-dir', args.results_dir] + extra
        logf = open(log_path, 'w', encoding='utf-8')
        logf.write('CMD: ' + ' '.join(cmd) + '\n')
        logf.flush()
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=PROJECT_DIR)
        print(f'[sweep] launch {tag} (pid={p.pid})')
        return (task, p, logf, time.time())

    while pending or running:
        while pending and len(running) < args.parallel:
            running.append(launch(pending.pop(0)))
        time.sleep(5)
        still = []
        for task, p, logf, ts in running:
            rc = p.poll()
            if rc is None:
                still.append((task, p, logf, ts))
            else:
                logf.close()
                dur = int(time.time() - ts)
                print(f'[sweep] done {task[0]} | {task[1]} rc={rc} in {dur}s')
        running = still

    print(f'[sweep] ALL DONE in {int(time.time()-t0)}s')


if __name__ == '__main__':
    main()
