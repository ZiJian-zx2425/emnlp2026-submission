#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, random, re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sentence_transformers import SentenceTransformer


def parse_args():
    p=argparse.ArgumentParser(); p.add_argument('--input-jsonl', type=Path, required=True); p.add_argument('--run-root', type=Path, required=True); p.add_argument('--seed', type=int, default=42); p.add_argument('--top-k', type=int, default=5); return p.parse_args()

def meta(r): return r.get('metadata') or {}

def infer_task(rows):
    keys=list((rows[0].get('labels') or {}).keys())
    assert len(keys)==1, keys
    return keys[0]

def label(r, task): return int((r.get('labels') or {}).get(task,0) or 0)

def select_threshold(y,s):
    best_t,best_f1=0.5,-1
    for t in np.arange(0.1,0.91,0.05):
        pred=(s>=t).astype(int); tp=((pred==1)&(y==1)).sum(); fp=((pred==1)&(y==0)).sum(); fn=((pred==0)&(y==1)).sum(); p=tp/max(tp+fp,1); r=tp/max(tp+fn,1); f=2*p*r/(p+r) if p+r>0 else 0
        if f>best_f1: best_f1,best_t=f,float(t)
    return best_t

def metrics(y,s,thr):
    pred=(s>=thr).astype(int)
    return float(roc_auc_score(y,s)) if len(np.unique(y))>1 else None, float(average_precision_score(y,s)) if len(np.unique(y))>1 else None, float(f1_score(y,pred,zero_division=0))

def extract_tool_features(doc):
    diags=[]; meds=[]; ab=[]; sec=None
    for line in str(doc).split('\n'):
        s=line.strip()
        if not s: continue
        if 'Diagnos' in s: sec='diag'; continue
        if 'Medication' in s: sec='med'; continue
        if 'Lab' in s or 'measurement' in s: sec='lab'; continue
        if s.startswith('Admission ') or s.startswith('There are ') or 'Procedure' in s: sec=None; continue
        if s.startswith('- '):
            item=s[2:].strip()
            if sec=='diag':
                skip=('Gauge','Device','Assessment','Scale','Sounds','Insertion Date','Status','Management','Method','Bed','Ventilation')
                if not any(k in item for k in skip): diags.append(item)
            elif sec=='med': meds.append(item.split(' ')[0])
            elif sec=='lab':
                if 'abnormal' in item.lower(): ab.append(item)
                else:
                    m=re.search(r'last=([-+]?[0-9]*\.?[0-9]+)', item)
                    if m and abs(float(m.group(1)))>3: ab.append(item)
    return np.array([len(set(diags[:20])), len(set(meds[:20])), len(ab[:20])], dtype=np.float32)

def main():
    args=parse_args(); random.seed(args.seed); np.random.seed(args.seed); args.run_root.mkdir(parents=True, exist_ok=True)
    rows=[json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task=infer_task(rows)
    train=[r for r in rows if meta(r).get('split')=='train']
    val=[r for r in rows if meta(r).get('split')=='val']
    test=[r for r in rows if meta(r).get('split')=='test']
    clmbr_train=np.asarray([r['history_clmbr_embedding'] for r in train], dtype=np.float32)
    clmbr_train=clmbr_train/np.maximum(np.linalg.norm(clmbr_train,axis=1,keepdims=True),1e-8)
    # text retrieval embeddings
    st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    train_text = st.encode([str(r.get('history_document','')) for r in train], show_progress_bar=True, batch_size=256).astype(np.float32)
    train_text = train_text/np.maximum(np.linalg.norm(train_text,axis=1,keepdims=True),1e-8)
    def vote_score(train_emb, query_emb, train_labels, random_mode=False, seed=42):
        rng=np.random.default_rng(seed)
        if random_mode:
            idx=rng.choice(len(train_labels), size=min(args.top_k,len(train_labels)), replace=False)
            return float(np.mean(train_labels[idx]))
        q=query_emb/max(np.linalg.norm(query_emb),1e-8); sims=train_emb@q; idx=np.argpartition(-sims, min(args.top_k,len(train_labels))-1)[:min(args.top_k,len(train_labels))]; idx=idx[np.argsort(-sims[idx])]; w=np.maximum(sims[idx],0.0)
        return float(np.mean(train_labels[idx])) if w.sum()==0 else float((w*train_labels[idx]).sum()/w.sum())
    y_train=np.array([label(r,task) for r in train]); y_val=np.array([label(r,task) for r in val]); y_test=np.array([label(r,task) for r in test])
    val_clmbr=np.array([vote_score(clmbr_train, np.asarray(r['history_clmbr_embedding'], dtype=np.float32), y_train, False, args.seed) for r in val])
    test_clmbr=np.array([vote_score(clmbr_train, np.asarray(r['history_clmbr_embedding'], dtype=np.float32), y_train, False, args.seed) for r in test])
    # compute text emb for val/test
    val_text=st.encode([str(r.get('history_document','')) for r in val], show_progress_bar=True, batch_size=256).astype(np.float32)
    test_text=st.encode([str(r.get('history_document','')) for r in test], show_progress_bar=True, batch_size=256).astype(np.float32)
    val_text=val_text/np.maximum(np.linalg.norm(val_text,axis=1,keepdims=True),1e-8)
    test_text=test_text/np.maximum(np.linalg.norm(test_text,axis=1,keepdims=True),1e-8)
    val_textvote=np.array([vote_score(train_text, val_text[i], y_train, False, args.seed) for i in range(len(val))])
    test_textvote=np.array([vote_score(train_text, test_text[i], y_train, False, args.seed) for i in range(len(test))])
    val_rand=np.array([vote_score(clmbr_train, np.asarray(r['history_clmbr_embedding'], dtype=np.float32), y_train, True, args.seed+i) for i,r in enumerate(val)])
    test_rand=np.array([vote_score(clmbr_train, np.asarray(r['history_clmbr_embedding'], dtype=np.float32), y_train, True, args.seed+1000+i) for i,r in enumerate(test)])
    prior=float(y_train.mean()); val_maj=np.full(len(val), prior); test_maj=np.full(len(test), prior)
    # tool prior lr
    Xtr=[]; Xva=[]; Xte=[]
    for split_rows, target, split_emb in [(train,Xtr,clmbr_train),(val,Xva,None),(test,Xte,None)]:
        for i,r in enumerate(split_rows):
            vote = vote_score(clmbr_train, np.asarray(r['history_clmbr_embedding'], dtype=np.float32), y_train, False, args.seed)
            target.append(np.concatenate([extract_tool_features(r.get('history_document','')), np.array([vote], dtype=np.float32)]))
    Xtr=np.asarray(Xtr); Xva=np.asarray(Xva); Xte=np.asarray(Xte)
    out=[]
    for arm, vs, ts in [('clmbr_vote',val_clmbr,test_clmbr),('text_vote',val_textvote,test_textvote),('random_vote',val_rand,test_rand),('majority_class',val_maj,test_maj)]:
        thr=0.5; auc,ap,f1=metrics(y_test,ts,thr); out.append([task,arm,auc,ap,f1])
    if len(np.unique(y_train))>=2:
        clf=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=args.seed); clf.fit(Xtr,y_train); vs=clf.predict_proba(Xva)[:,1]; ts=clf.predict_proba(Xte)[:,1]; thr=0.5; auc,ap,f1=metrics(y_test,ts,thr); out.append([task,'tool_prior_lr',auc,ap,f1])
    out_csv=args.run_root/'comparison_outcome_extra_baselines.csv'
    with out_csv.open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['task','arm','auroc','auprc','f1']); w.writerows(out)
    print(out_csv)

if __name__=='__main__': main()
