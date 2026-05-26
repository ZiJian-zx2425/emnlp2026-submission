#!/usr/bin/env python3
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

OLD_BUILDER = Path('/path/to/project/code/EHR_RAG_upload2/build_s1_drop_first_visit_moredemo.py')
ROOT = Path('/path/to/project/results_all/s1_ehrshot/batch_0_19')
TASK = 'Readmission30d'
OUT = Path('/path/to/project/paper/research/analyses/attribution_smoke')
OUT.mkdir(parents=True, exist_ok=True)

def load_old():
    spec = importlib.util.spec_from_file_location('old_builder', str(OLD_BUILDER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def label(r):
    return int((r.get('labels') or {}).get(TASK, 0) or 0)

def load_lr():
    xs, ys = [], []
    f = ROOT / TASK / 'dataset_train.jsonl'
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            emb = r.get('history_clmbr_embedding')
            if emb and len(emb) == 768:
                xs.append(emb); ys.append(label(r))
    print(f'[lr] train rows={len(ys)} pos={sum(ys)}', flush=True)
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    clf.fit(np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64))
    return clf

def pick_patient():
    # Pick a nontrivial positive with enough events.
    f = ROOT / TASK / 'dataset_test.jsonl'
    fallback = None
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            if fallback is None:
                fallback = r
            if label(r) == 1 and len(r.get('history_events') or []) >= 50:
                return r
    return fallback

def get_embedding_module(model):
    if hasattr(model, 'get_input_embeddings'):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    # Fallback: first nn.Embedding-like module.
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding):
            print(f'[hook] using first nn.Embedding: {name}', flush=True)
            return module
    return None

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[env] device={device}', flush=True)
    old = load_old()
    model, tokenizer = old._load_embedding_model(str(old.DEFAULT_CLMBR_MODEL), device)
    clf = load_lr()
    row = pick_patient()
    events = row.get('history_events') or []
    md = row.get('metadata') or {}
    print(f'[patient] pid={md.get("patient_id")} eid={md.get("encounter_id")} gold={label(row)} events={len(events)}', flush=True)

    hf_events = old._events_to_hf_events(events)
    tokenized_event_map = []
    for raw_idx, (raw_ev, hf_ev) in enumerate(zip(events, hf_events)):
        token = tokenizer.convert_event_to_token(hf_ev)
        if token is None:
            continue
        tokenized_event_map.append((raw_idx, raw_ev, token))

    batch = tokenizer([hf_events], add_special_tokens=True, return_tensors='pt')
    input_ids = batch['input_ids'][0].detach().cpu().tolist()
    print('[batch keys]', {k: tuple(v.shape) for k, v in batch.items() if hasattr(v, 'shape')}, flush=True)
    batch = {k: v.to(device) for k, v in batch.items()}

    emb_module = get_embedding_module(model)
    if emb_module is None:
        print('[ERROR] no embedding module found')
        print(model, flush=True)
        return
    print(f'[embedding module] {emb_module}', flush=True)

    saved = {}
    def fw_hook(module, inputs, output):
        if isinstance(output, tuple):
            out = output[0]
        else:
            out = output
        if torch.is_tensor(out):
            out.retain_grad()
            saved['emb_out'] = out
            print(f'[hook] captured embedding output shape={tuple(out.shape)}', flush=True)
    handle = emb_module.register_forward_hook(fw_hook)

    model.zero_grad(set_to_none=True)
    outputs = model(**batch, output_hidden_states=True, return_dict=True)
    hidden = outputs.hidden_states[-1]
    attn = batch.get('attention_mask')
    last_idx = attn.long().sum(dim=1).clamp_min(1) - 1 if attn is not None else torch.tensor([hidden.shape[1]-1], device=device)
    emb = hidden[torch.arange(hidden.shape[0], device=device), last_idx]
    coef = torch.tensor(clf.coef_[0], dtype=emb.dtype, device=device)
    intercept = torch.tensor(float(clf.intercept_[0]), dtype=emb.dtype, device=device)
    logit = (emb.squeeze(0) * coef).sum() + intercept
    prob = torch.sigmoid(logit)
    print(f'[score] LR_logit={float(logit.detach().cpu()):.4f} LR_prob={float(prob.detach().cpu()):.4f}', flush=True)
    logit.backward()
    handle.remove()

    emb_out = saved.get('emb_out')
    if emb_out is None or emb_out.grad is None:
        print('[ERROR] embedding output/grad not captured')
        print(model, flush=True)
        return
    grad = emb_out.grad.detach()[0]
    val = emb_out.detach()[0]
    attr = (grad * val).sum(dim=-1).detach().cpu().numpy()
    mask = batch.get('attention_mask')
    if mask is not None:
        valid_len = int(mask[0].sum().detach().cpu())
    else:
        valid_len = len(attr)
    attr = attr[:valid_len]
    print(
        f'[attr] positions={len(attr)} raw_events={len(events)} '
        f'tokenized_events={len(tokenized_event_map)} valid_len={valid_len}',
        flush=True,
    )

    # CLMBRTokenizer builds: [CLS], [BOS], tokenized_events..., [EOS].
    # Some raw events do not tokenize (missing vocab / numeric value outside range),
    # so raw event index != token position. Use the tokenizer's own event map.
    event_offset = 2
    mapped = []
    for token_event_idx, (raw_idx, ev, token) in enumerate(tokenized_event_map):
        pos = token_event_idx + event_offset
        if pos >= len(attr) - 1:  # exclude [EOS]
            break
        token_id = int(input_ids[pos])
        mapped.append({
            'raw_event_index': raw_idx,
            'token_event_index': token_event_idx,
            'token_pos': pos,
            'token_id': token_id,
            'token': token,
            'attribution': float(attr[pos]),
            'code': ev.get('code'),
            'time': ev.get('time'),
            'value': ev.get('value'),
            'unit': ev.get('unit'),
        })
    pos_top = sorted(mapped, key=lambda x: -x['attribution'])[:10]
    neg_top = sorted(mapped, key=lambda x: x['attribution'])[:10]
    result = {
        'task': TASK,
        'patient_id': md.get('patient_id'),
        'encounter_id': md.get('encounter_id'),
        'gold': label(row),
        'lr_logit': float(logit.detach().cpu()),
        'lr_prob': float(prob.detach().cpu()),
        'n_events': len(events),
        'n_tokenized_events': len(tokenized_event_map),
        'valid_positions': valid_len,
        'event_offset': event_offset,
        'top_positive': pos_top,
        'top_negative': neg_top,
        'history_document_head': (row.get('history_document') or '')[:3000],
    }
    out_json = OUT / 'readmission_one_patient_gradxinput.json'
    out_json.write_text(json.dumps(result, indent=2) + '\n')
    print('\nTOP POSITIVE')
    for x in pos_top:
        print(
            f"+ {x['attribution']:+.5f} pos={x['token_pos']} "
            f"raw_idx={x['raw_event_index']} tok_idx={x['token_event_index']} "
            f"token={x['token']} {x['time']} {x['code']} value={x['value']} unit={x['unit']}"
        )
    print('\nTOP NEGATIVE')
    for x in neg_top:
        print(
            f"- {x['attribution']:+.5f} pos={x['token_pos']} "
            f"raw_idx={x['raw_event_index']} tok_idx={x['token_event_index']} "
            f"token={x['token']} {x['time']} {x['code']} value={x['value']} unit={x['unit']}"
        )
    print(f'\n[wrote] {out_json}', flush=True)

if __name__ == '__main__':
    main()
