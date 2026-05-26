#!/usr/bin/env python3
from __future__ import annotations
import csv, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

ROOT = Path('/path/to/project/results_all/s1_ehrshot/batch_0_19')
MAN_DIR = ROOT / '_examples' / 'opus_4arm_test100_manifests'
OUT_DIR = Path('/path/to/project/paper/research/analyses')
TASKS = ['Readmission30d', 'ICUTransfer']
ARMS = ['D_contrastive_rerank', 'D_structured_rerank', 'D_residual_pool']
BOOT_N = 5000
SEED = 42


def label_of(r, task):
    return int((r.get('labels') or {}).get(task, 0) or 0)


def meta(r):
    return r.get('metadata') or {}


def load_train(task):
    xs, ys = [], []
    f = ROOT / task / 'dataset_train.jsonl'
    with f.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            emb = r.get('history_clmbr_embedding')
            if not emb or len(emb) != 768:
                continue
            xs.append(emb)
            ys.append(label_of(r, task))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def load_manifest(task):
    f = MAN_DIR / f'sample_manifest_{task}_repLR500.json'
    m = json.load(f.open())
    keys = list(zip(m['patient_ids'], m['encounter_ids']))
    y = np.asarray(m['gold_labels'], dtype=np.int64)
    return m, keys, y


def load_test_scores(task, keys):
    wanted = {tuple(k): i for i, k in enumerate(keys)}
    x = [None] * len(keys)
    f = ROOT / task / 'dataset_test.jsonl'
    with f.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            md = meta(r)
            key = (int(md.get('patient_id')), int(md.get('encounter_id')))
            idx = wanted.get(key)
            if idx is None:
                continue
            emb = r.get('history_clmbr_embedding')
            if not emb or len(emb) != 768:
                raise RuntimeError(f'missing/bad embedding for {task} key={key}')
            x[idx] = emb
    if any(v is None for v in x):
        miss = sum(v is None for v in x)
        raise RuntimeError(f'{task}: missing {miss} manifest rows in dataset_test')
    return np.asarray(x, dtype=np.float32)


def metrics(y, s):
    return {
        'auroc': float(roc_auc_score(y, s)),
        'auprc': float(average_precision_score(y, s)),
        'f1': float(f1_score(y, s >= 0.5, zero_division=0)),
        'brier': float(brier_score_loss(y, s)),
    }


def load_llm(task, arm):
    raw = ROOT / task / f'outcome_codex_gpt55_{arm}_repLR500_test100' / 'raw' / 'raw_test500.jsonl'
    if not raw.exists():
        return None
    rows = [json.loads(l) for l in raw.open() if l.strip()]
    if len(rows) != 500:
        raise RuntimeError(f'{task} {arm}: expected 500 rows, got {len(rows)}')
    y = np.asarray([int(r['gold']) for r in rows], dtype=np.int64)
    s = np.asarray([float(r['parsed']['probability']) if r.get('parsed') else 0.5 for r in rows], dtype=np.float64)
    parsed = sum(1 for r in rows if r.get('parsed'))
    ids = [(int(r['patient_id']), int(r['encounter_id'])) for r in rows]
    return {'rows': rows, 'y': y, 's': s, 'parsed': parsed, 'ids': ids}


def paired_bootstrap(y, s_model, s_lr, higher_is_better=True, seed=SEED, n_boot=BOOT_N):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {}
    funcs = {
        'auroc': lambda yy, ss: roc_auc_score(yy, ss) if len(np.unique(yy)) > 1 else np.nan,
        'auprc': lambda yy, ss: average_precision_score(yy, ss) if len(np.unique(yy)) > 1 else np.nan,
        'f1': lambda yy, ss: f1_score(yy, ss >= 0.5, zero_division=0),
        'brier': lambda yy, ss: brier_score_loss(yy, ss),
    }
    for metric, fn in funcs.items():
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yy = y[idx]
            if len(np.unique(yy)) < 2 and metric in ('auroc', 'auprc'):
                continue
            d = fn(yy, s_model[idx]) - fn(yy, s_lr[idx])
            diffs.append(d)
        diffs = np.asarray(diffs, dtype=np.float64)
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        # two-sided paired bootstrap p-value for zero difference.
        p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
        out[metric] = {'diff_mean': float(np.mean(diffs)), 'ci_low': float(lo), 'ci_high': float(hi), 'p_two_sided': float(min(p, 1.0))}
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    detail = {}
    pred_dir = OUT_DIR / 'repLR500_clmbr_lr_predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)

    for task in TASKS:
        print(f'[{task}] loading manifest/test/train...', flush=True)
        manifest, keys, y_manifest = load_manifest(task)
        xtr, ytr = load_train(task)
        xte = load_test_scores(task, keys)
        print(f'[{task}] train={len(ytr)} pos={int(ytr.sum())}; sample={len(y_manifest)} pos={int(y_manifest.sum())}', flush=True)
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        clf.fit(xtr, ytr)
        s_lr = clf.predict_proba(xte)[:, 1]
        lr_m = metrics(y_manifest, s_lr)
        detail[task] = {'clmbr_lr': lr_m, 'arms': {}}

        with (pred_dir / f'{task}_repLR500_clmbr_lr_scores.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['task','index','patient_id','encounter_id','gold','clmbr_lr_prob'])
            for i, ((pid,eid), gold, score) in enumerate(zip(keys, y_manifest, s_lr)):
                w.writerow([task, i, pid, eid, int(gold), float(score)])

        summary_rows.append({
            'task': task, 'method': 'CLMBR+LR', 'n': len(y_manifest), 'pos': int(y_manifest.sum()), 'parsed': '',
            **lr_m, 'delta_vs_clmbr_lr_auroc': 0.0, 'delta_vs_clmbr_lr_auprc': 0.0,
            'auroc_ci_low': '', 'auroc_ci_high': '', 'auroc_p': '',
            'auprc_ci_low': '', 'auprc_ci_high': '', 'auprc_p': '',
            'brier_delta_mean': '', 'brier_ci_low': '', 'brier_ci_high': '', 'brier_p': '',
        })

        for arm in ARMS:
            llm = load_llm(task, arm)
            if llm is None:
                continue
            if llm['ids'] != keys:
                # Current merged raw files are in manifest/chunk order; fail loudly if not true.
                raise RuntimeError(f'{task} {arm}: raw row order does not match repLR500 manifest')
            if not np.array_equal(llm['y'], y_manifest):
                raise RuntimeError(f'{task} {arm}: raw gold labels do not match manifest')
            m = metrics(y_manifest, llm['s'])
            boot = paired_bootstrap(y_manifest, llm['s'], s_lr)
            detail[task]['arms'][arm] = {'metrics': m, 'parsed': llm['parsed'], 'paired_bootstrap_vs_clmbr_lr': boot}
            summary_rows.append({
                'task': task, 'method': arm, 'n': len(y_manifest), 'pos': int(y_manifest.sum()), 'parsed': llm['parsed'],
                **m,
                'delta_vs_clmbr_lr_auroc': m['auroc'] - lr_m['auroc'],
                'delta_vs_clmbr_lr_auprc': m['auprc'] - lr_m['auprc'],
                'auroc_ci_low': boot['auroc']['ci_low'], 'auroc_ci_high': boot['auroc']['ci_high'], 'auroc_p': boot['auroc']['p_two_sided'],
                'auprc_ci_low': boot['auprc']['ci_low'], 'auprc_ci_high': boot['auprc']['ci_high'], 'auprc_p': boot['auprc']['p_two_sided'],
                'brier_delta_mean': boot['brier']['diff_mean'], 'brier_ci_low': boot['brier']['ci_low'], 'brier_ci_high': boot['brier']['ci_high'], 'brier_p': boot['brier']['p_two_sided'],
            })

    out_csv = OUT_DIR / 'repLR500_gpt55_vs_clmbr_lr_paired_bootstrap.csv'
    fieldnames = list(summary_rows[0].keys())
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)
    out_json = OUT_DIR / 'repLR500_gpt55_vs_clmbr_lr_paired_bootstrap.json'
    out_json.write_text(json.dumps(detail, indent=2) + '\n')
    print(f'wrote {out_csv}')
    print(f'wrote {out_json}')
    for r in summary_rows:
        print(r)

if __name__ == '__main__':
    main()
