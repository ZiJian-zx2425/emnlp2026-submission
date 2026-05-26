#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression


OLD_BUILDER = Path(
    "/path/to/project/code/EHR_RAG_upload2/"
    "build_s1_drop_first_visit_moredemo.py"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--manifest", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19/"
        "_examples/opus_4arm_test100_manifests/sample_manifest_Readmission30d_repLR500.json"
    ))
    p.add_argument("--out-dir", type=Path, default=Path(
        "/path/to/project/paper/research/analyses/attribution/"
        "readmission_repLR500_top100"
    ))
    p.add_argument("--risk-top-k", type=int, default=100)
    p.add_argument("--top-events-k", type=int, default=100)
    p.add_argument("--profile-top-k", type=int, default=200)
    p.add_argument("--max-token-events", type=int, default=0,
                   help="Keep the most recent N CLMBR-tokenized events; 0 means keep all.")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--lr-max-iter", type=int, default=3000)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_old():
    spec = importlib.util.spec_from_file_location("old_builder", str(OLD_BUILDER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def meta(r: dict[str, Any]) -> dict[str, Any]:
    return r.get("metadata") or {}


def label(r: dict[str, Any], task: str) -> int:
    return int((r.get("labels") or {}).get(task, 0) or 0)


def key_of(r: dict[str, Any]) -> str:
    m = meta(r)
    return f"{int(m['patient_id'])}:{int(m['encounter_id'])}"


def get_embedding_module(model):
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding):
            return module
    return None


def token_display(token: str, ev: dict[str, Any]) -> str:
    code = ev.get("code") or token.split(" || ")[0]
    value = ev.get("value")
    unit = ev.get("unit")
    pieces = [str(code)]
    if " || " in token:
        parts = token.split(" || ")
        if len(parts) == 3:
            pieces.append(f"bucket={parts[2]}")
    if value is not None:
        pieces.append(f"value={value}")
    if unit:
        pieces.append(f"unit={unit}")
    return " ".join(pieces)


def sanitize_float(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def event_record(
    raw_idx: int,
    token_event_idx: int,
    token_pos: int,
    token_id: int,
    token: str,
    ev: dict[str, Any],
    contribution: float,
) -> dict[str, Any]:
    return {
        "raw_event_index": int(raw_idx),
        "token_event_index": int(token_event_idx),
        "token_pos": int(token_pos),
        "token_id": int(token_id),
        "token": token,
        "display": token_display(token, ev),
        "contribution": float(contribution),
        "code": ev.get("code"),
        "time": ev.get("time"),
        "value": sanitize_float(ev.get("value")),
        "unit": ev.get("unit"),
    }


def build_feature_profile(mapped: list[dict[str, Any]], top_k: int) -> dict[str, float]:
    agg: dict[str, float] = {}
    for x in mapped:
        tok = str(x["token"])
        agg[tok] = agg.get(tok, 0.0) + float(x["contribution"])
    items = sorted(agg.items(), key=lambda kv: -abs(kv[1]))[:top_k]
    return {k: float(v) for k, v in items}


def compute_attr_profile(
    row: dict[str, Any],
    *,
    task: str,
    old,
    tokenizer,
    model,
    emb_module,
    coef: torch.Tensor,
    intercept: torch.Tensor,
    device: str,
    top_events_k: int,
    profile_top_k: int,
    max_token_events: int,
) -> dict[str, Any]:
    events = row.get("history_events") or []
    md = meta(row)
    hf_events = old._events_to_hf_events(events)

    tokenized_event_map = []
    for raw_idx, (raw_ev, hf_ev) in enumerate(zip(events, hf_events)):
        token = tokenizer.convert_event_to_token(hf_ev)
        if token is None:
            continue
        tokenized_event_map.append((raw_idx, raw_ev, hf_ev, token))

    n_tokenized_events_total = len(tokenized_event_map)
    if max_token_events > 0 and len(tokenized_event_map) > max_token_events:
        tokenized_event_map = tokenized_event_map[-max_token_events:]
    selected_hf_events = [x[2] for x in tokenized_event_map]

    batch = tokenizer([selected_hf_events], add_special_tokens=True, return_tensors="pt")
    input_ids = batch["input_ids"][0].detach().cpu().tolist()
    batch = {k: v.to(device) for k, v in batch.items()}

    saved: dict[str, torch.Tensor] = {}

    def fw_hook(_module, _inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        if torch.is_tensor(out):
            out.retain_grad()
            saved["emb_out"] = out

    handle = emb_module.register_forward_hook(fw_hook)
    model.zero_grad(set_to_none=True)
    outputs = model.backbone(
        input_ids=batch.get("input_ids"),
        attention_mask=batch.get("attention_mask"),
        output_hidden_states=False,
        return_dict=True,
        use_cache=False,
    )
    hidden = outputs.last_hidden_state
    attn = batch.get("attention_mask")
    if attn is not None:
        last_idx = attn.long().sum(dim=1).clamp_min(1) - 1
    else:
        last_idx = torch.tensor([hidden.shape[1] - 1], device=device)
    emb = hidden[torch.arange(hidden.shape[0], device=device), last_idx]
    logit = (emb.squeeze(0) * coef).sum() + intercept
    prob = torch.sigmoid(logit)
    logit.backward()
    handle.remove()

    emb_out = saved.get("emb_out")
    if emb_out is None or emb_out.grad is None:
        raise RuntimeError("embedding output/gradient was not captured")
    grad = emb_out.grad.detach()[0]
    val = emb_out.detach()[0]
    attr = (grad.float() * val.float()).sum(dim=-1).detach().cpu().numpy()
    mask = batch.get("attention_mask")
    valid_len = int(mask[0].sum().detach().cpu()) if mask is not None else len(attr)
    attr = attr[:valid_len]

    mapped = []
    event_offset = 2  # [CLS], [BOS], tokenized events..., [EOS]
    for token_event_idx, (raw_idx, ev, _hf_ev, token) in enumerate(tokenized_event_map):
        pos = token_event_idx + event_offset
        if pos >= len(attr) - 1:
            break
        mapped.append(event_record(
            raw_idx=raw_idx,
            token_event_idx=token_event_idx,
            token_pos=pos,
            token_id=int(input_ids[pos]),
            token=token,
            ev=ev,
            contribution=float(attr[pos]),
        ))

    pos_top = sorted(mapped, key=lambda x: -float(x["contribution"]))[:top_events_k]
    neg_top = sorted(mapped, key=lambda x: float(x["contribution"]))[:top_events_k]
    feature_profile = build_feature_profile(mapped, profile_top_k)

    return {
        "task": task,
        "patient_id": int(md["patient_id"]),
        "encounter_id": int(md["encounter_id"]),
        "split": md.get("split"),
        "gold": label(row, task),
        "lr_logit": float(logit.detach().cpu()),
        "lr_prob": float(prob.detach().cpu()),
        "n_raw_events": len(events),
        "n_tokenized_events": len(tokenized_event_map),
        "n_tokenized_events_total": int(n_tokenized_events_total),
        "max_token_events": int(max_token_events),
        "valid_positions": int(valid_len),
        "top_pos_events": pos_top,
        "top_neg_events": neg_top,
        "feature_profile": feature_profile,
        "llm_factor_summary": {
            "risk_increasing": [
                f"{x['display']} ({x['contribution']:+.4f})" for x in pos_top[:20]
            ],
            "risk_decreasing": [
                f"{x['display']} ({x['contribution']:+.4f})" for x in neg_top[:20]
            ],
        },
    }


def load_train_embeddings(train_path: Path, task: str):
    rows_meta = []
    xs, ys = [], []
    with train_path.open() as f:
        for line_no, line in enumerate(f):
            r = json.loads(line)
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != 768:
                continue
            m = meta(r)
            rows_meta.append({
                "train_index": len(rows_meta),
                "line_no": line_no,
                "patient_id": int(m["patient_id"]),
                "encounter_id": int(m["encounter_id"]),
                "gold": label(r, task),
            })
            xs.append(emb)
            ys.append(label(r, task))
    return rows_meta, np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def load_manifest_queries(test_path: Path, manifest: Path) -> list[dict[str, Any]]:
    m = json.loads(manifest.read_text())
    wanted = {
        (int(pid), int(eid))
        for pid, eid in zip(m["patient_ids"], m["encounter_ids"])
    }
    out = []
    with test_path.open() as f:
        for line in f:
            r = json.loads(line)
            md = meta(r)
            key = (int(md["patient_id"]), int(md["encounter_id"]))
            if key in wanted:
                out.append(r)
    order = {(int(pid), int(eid)): i for i, (pid, eid) in enumerate(
        zip(m["patient_ids"], m["encounter_ids"])
    )}
    out.sort(key=lambda r: order[(int(meta(r)["patient_id"]), int(meta(r)["encounter_id"]))])
    return out


def existing_keys(path: Path) -> set[str]:
    keys = set()
    if not path.exists():
        return keys
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            keys.add(f"{int(r['patient_id'])}:{int(r['encounter_id'])}")
    return keys


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("--shard-index must satisfy 0 <= shard_index < num_shards")
    shard_tag = f"shard_{args.shard_index:02d}of{args.num_shards:02d}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.root / args.task / "dataset_train.jsonl"
    test_path = args.root / args.task / "dataset_test.jsonl"

    print(f"[setup] task={args.task}", flush=True)
    print(f"[setup] manifest={args.manifest}", flush=True)
    print(f"[setup] out_dir={args.out_dir}", flush=True)
    print(f"[setup] risk_top_k={args.risk_top_k} top_events_k={args.top_events_k}", flush=True)
    print(f"[setup] max_token_events={args.max_token_events}", flush=True)
    print(f"[setup] shard={args.shard_index}/{args.num_shards} tag={shard_tag}", flush=True)

    print("[1/5] loading train embeddings and fitting CLMBR+LR ...", flush=True)
    train_meta, train_x, train_y = load_train_embeddings(train_path, args.task)
    clf = LogisticRegression(
        max_iter=args.lr_max_iter, class_weight="balanced", random_state=42
    )
    clf.fit(train_x, train_y)
    train_probs = clf.predict_proba(train_x)[:, 1].astype(np.float32)
    print(
        f"[lr] train rows={len(train_y)} pos={int(train_y.sum())} "
        f"prob_mean={train_probs.mean():.4f}",
        flush=True,
    )

    print("[2/5] loading repLR queries and building risk-topK map ...", flush=True)
    all_queries = load_manifest_queries(test_path, args.manifest)
    indexed_queries = [
        (global_i, q)
        for global_i, q in enumerate(all_queries)
        if global_i % args.num_shards == args.shard_index
    ]
    queries = [q for _, q in indexed_queries]
    q_x = np.asarray([q["history_clmbr_embedding"] for q in queries], dtype=np.float32)
    q_probs = clf.predict_proba(q_x)[:, 1].astype(np.float32)
    risk_map_path = args.out_dir / f"readmission_repLR500_risk_top100_map.{shard_tag}.jsonl"
    selected_train_indices: set[int] = set()
    with risk_map_path.open("w") as f:
        for local_qi, ((global_qi, q), q_prob) in enumerate(zip(indexed_queries, q_probs)):
            delta = np.abs(train_probs - q_prob)
            top_idx = np.argsort(delta)[:args.risk_top_k]
            selected_train_indices.update(int(i) for i in top_idx)
            md = meta(q)
            rec = {
                "query_index": int(global_qi),
                "local_query_index": int(local_qi),
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "patient_id": int(md["patient_id"]),
                "encounter_id": int(md["encounter_id"]),
                "gold": label(q, args.task),
                "lr_prob": float(q_prob),
                "risk_top_k": args.risk_top_k,
                "candidates": [
                    {
                        **train_meta[int(ix)],
                        "lr_prob": float(train_probs[int(ix)]),
                        "abs_delta_lr": float(delta[int(ix)]),
                        "rank": rank + 1,
                    }
                    for rank, ix in enumerate(top_idx)
                ],
            }
            f.write(json.dumps(rec) + "\n")
    print(
        f"[risk] queries={len(queries)}/{len(all_queries)} selected_unique_train={len(selected_train_indices)} "
        f"map={risk_map_path}",
        flush=True,
    )

    print("[3/5] loading CLMBR model/tokenizer ...", flush=True)
    old = load_old()
    device = args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    model, tokenizer = old._load_embedding_model(str(old.DEFAULT_CLMBR_MODEL), device)
    model.eval()
    if device == "cuda" and args.precision == "bf16":
        model.to(dtype=torch.bfloat16)
    emb_module = get_embedding_module(model)
    if emb_module is None:
        raise RuntimeError("could not find input embedding module")
    model_dtype = next(model.parameters()).dtype
    coef = torch.tensor(clf.coef_[0], dtype=model_dtype, device=device)
    intercept = torch.tensor(float(clf.intercept_[0]), dtype=model_dtype, device=device)

    query_out = args.out_dir / f"readmission_repLR500_query_attr.{shard_tag}.jsonl"
    cand_out = args.out_dir / f"readmission_repLR500_candidate_attr_index.{shard_tag}.jsonl"
    done_q = existing_keys(query_out)
    done_c = existing_keys(cand_out)

    print(f"[4/5] computing query attributions; resume_done={len(done_q)}", flush=True)
    with query_out.open("a") as f:
        for local_i, (global_i, q) in enumerate(indexed_queries):
            k = key_of(q)
            if k in done_q:
                continue
            rec = compute_attr_profile(
                q, task=args.task, old=old, tokenizer=tokenizer, model=model,
                emb_module=emb_module, coef=coef, intercept=intercept,
                device=device, top_events_k=args.top_events_k,
                profile_top_k=args.profile_top_k,
                max_token_events=args.max_token_events,
            )
            rec["query_index"] = int(global_i)
            rec["local_query_index"] = int(local_i)
            rec["shard_index"] = args.shard_index
            rec["num_shards"] = args.num_shards
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (local_i + 1) % 10 == 0:
                print(f"  [query_attr] processed {local_i+1}/{len(queries)}", flush=True)

    print(
        f"[5/5] computing candidate attributions; selected={len(selected_train_indices)} "
        f"resume_done={len(done_c)}",
        flush=True,
    )
    selected = set(selected_train_indices)
    filtered_idx = -1
    n_done = 0
    with train_path.open() as fin, cand_out.open("a") as fout:
        for line in fin:
            r = json.loads(line)
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != 768:
                continue
            filtered_idx += 1
            if filtered_idx not in selected:
                continue
            k = key_of(r)
            if k in done_c:
                continue
            rec = compute_attr_profile(
                r, task=args.task, old=old, tokenizer=tokenizer, model=model,
                emb_module=emb_module, coef=coef, intercept=intercept,
                device=device, top_events_k=args.top_events_k,
                profile_top_k=args.profile_top_k,
                max_token_events=args.max_token_events,
            )
            rec["train_index"] = filtered_idx
            rec["shard_index"] = args.shard_index
            rec["num_shards"] = args.num_shards
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 100 == 0:
                print(f"  [candidate_attr] wrote {n_done}", flush=True)

    summary = {
        "task": args.task,
        "manifest": str(args.manifest),
        "risk_top_k": args.risk_top_k,
        "top_events_k": args.top_events_k,
        "profile_top_k": args.profile_top_k,
        "max_token_events": args.max_token_events,
        "n_train": int(len(train_y)),
        "n_train_pos": int(train_y.sum()),
        "n_queries_all": int(len(all_queries)),
        "n_queries_shard": int(len(queries)),
        "n_selected_unique_train": int(len(selected_train_indices)),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "outputs": {
            "query_attr": str(query_out),
            "candidate_attr_index": str(cand_out),
            "risk_topk_map": str(risk_map_path),
        },
    }
    summary_path = args.out_dir / f"summary.{shard_tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
