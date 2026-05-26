#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression


ATTR_MOD = Path(
    "/path/to/project/code/EHR_RAG_upload3/"
    "build_readmission_attr_profiles.py"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--manifest", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19/"
        "_examples/opus_4arm_test100_manifests/chunks/"
        "sample_manifest_Readmission30d_repLR500_chunk_000_099.json"
    ))
    p.add_argument("--out-dir", type=Path, default=Path(
        "/path/to/project/paper/research/analyses/trace/"
        "readmission_repLR500_trace100_top10"
    ))
    p.add_argument("--risk-top-k", type=int, default=30)
    p.add_argument("--candidate-limit", type=int, default=10,
                   help="Trace only the first N risk-near candidates; use 10 for A, 30 for B.")
    p.add_argument("--top-events-k", type=int, default=40)
    p.add_argument("--profile-top-k", type=int, default=120)
    p.add_argument("--max-token-events", type=int, default=1024)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--lr-max-iter", type=int, default=3000)
    p.add_argument("--lr-solver", default="liblinear",
                   choices=["liblinear", "lbfgs", "saga"],
                   help="LogisticRegression solver; liblinear is much faster for this binary pilot.")
    p.add_argument("--lr-cache", type=Path, default=None,
                   help="Optional .npz cache with coef/intercept/train_probs/train metadata arrays.")
    p.add_argument("--write-lr-cache", action="store_true",
                   help="Fit CLMBR+LR, write --lr-cache, and exit before trace computation.")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_attr_mod():
    spec = importlib.util.spec_from_file_location("attr_mod", str(ATTR_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def parse_ts(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip().replace("T", " ")
    if not text:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(text, fmt)
        except Exception:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        return None


def relative_time_fields(event_time: Any, anchor_time: Any, task: str) -> dict[str, Any]:
    ev = parse_ts(event_time)
    anchor = parse_ts(anchor_time)
    if ev is None or anchor is None:
        return {
            "anchor_time": str(anchor_time) if anchor_time is not None else None,
            "days_before_anchor": None,
            "hours_before_anchor": None,
            "relative_time_text": "time unavailable",
        }
    hours = (anchor - ev).total_seconds() / 3600.0
    days = int(math.floor(hours / 24.0))
    if hours < -1e-6:
        text = f"{abs(hours):.1f} hours after prediction anchor"
    else:
        anchor_name = "discharge/prediction time" if task == "Readmission30d" else "prediction anchor"
        if days == 0:
            text = f"same day as {anchor_name}"
        elif days == 1:
            text = f"1 day before {anchor_name}"
        elif days < 7:
            text = f"{days} days before {anchor_name}"
        elif days < 30:
            text = f"within last {int(math.ceil((days + 1) / 7.0))} weeks before {anchor_name}"
        elif days < 365:
            text = f"about {int(math.ceil((days + 1) / 30.0))} months before {anchor_name}"
        else:
            text = f"remote history, about {(days + 1) / 365.0:.1f} years before {anchor_name}"
    return {
        "anchor_time": str(anchor_time),
        "days_before_anchor": int(days),
        "hours_before_anchor": float(hours),
        "relative_time_text": text,
    }


def sanitize_float(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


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


def event_record(
    raw_idx: int,
    token_event_idx: int,
    token_pos: int,
    token_id: int,
    token: str,
    ev: dict[str, Any],
    contribution: float,
    anchor_time: Any,
    task: str,
) -> dict[str, Any]:
    rec = {
        "raw_event_index": int(raw_idx),
        "token_event_index": int(token_event_idx),
        "token_pos": int(token_pos),
        "token_id": int(token_id),
        "token": token,
        "display": token_display(token, ev),
        "trace_contribution": float(contribution),
        "contribution": float(contribution),
        "code": ev.get("code"),
        "time": ev.get("time"),
        "value": sanitize_float(ev.get("value")),
        "unit": ev.get("unit"),
    }
    rec.update(relative_time_fields(ev.get("time"), anchor_time, task))
    return rec


def build_feature_profile(mapped: list[dict[str, Any]], top_k: int) -> dict[str, float]:
    agg: dict[str, float] = {}
    for x in mapped:
        tok = str(x["token"])
        agg[tok] = agg.get(tok, 0.0) + float(x["trace_contribution"])
    items = sorted(agg.items(), key=lambda kv: -abs(kv[1]))[:top_k]
    return {k: float(v) for k, v in items}


def compute_forward_trace(
    row: dict[str, Any],
    *,
    task: str,
    old,
    tokenizer,
    model,
    coef: torch.Tensor,
    intercept: torch.Tensor,
    device: str,
    top_events_k: int,
    profile_top_k: int,
    max_token_events: int,
    attr_mod,
) -> dict[str, Any]:
    events = row.get("history_events") or []
    md = attr_mod.meta(row)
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

    with torch.no_grad():
        outputs = model.backbone(
            input_ids=batch.get("input_ids"),
            attention_mask=batch.get("attention_mask"),
            output_hidden_states=False,
            return_dict=True,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state[0]
        attn = batch.get("attention_mask")
        valid_len = int(attn[0].sum().detach().cpu()) if attn is not None else hidden.shape[0]
        last_idx = max(valid_len - 1, 0)
        final_emb = hidden[last_idx]
        logit = (final_emb * coef).sum() + intercept
        prob = torch.sigmoid(logit)
        deltas = hidden[1:valid_len] - hidden[: valid_len - 1]
        trace_vals = (deltas.float() * coef.float()).sum(dim=-1).detach().cpu().numpy()

    mapped = []
    event_offset = 2  # [CLS], [BOS], tokenized events..., [EOS]
    anchor_time = md.get("prediction_time")
    for token_event_idx, (raw_idx, ev, _hf_ev, token) in enumerate(tokenized_event_map):
        pos = token_event_idx + event_offset
        if pos >= valid_len - 1:
            break
        # trace_vals[pos - 1] equals dot(h_pos - h_{pos-1}, w_LR).
        contribution = float(trace_vals[pos - 1])
        mapped.append(event_record(
            raw_idx=raw_idx,
            token_event_idx=token_event_idx,
            token_pos=pos,
            token_id=int(input_ids[pos]),
            token=token,
            ev=ev,
            contribution=contribution,
            anchor_time=anchor_time,
            task=task,
        ))

    pos_top = sorted(mapped, key=lambda x: -float(x["trace_contribution"]))[:top_events_k]
    neg_top = sorted(mapped, key=lambda x: float(x["trace_contribution"]))[:top_events_k]
    recent_top = sorted(
        mapped,
        key=lambda x: (
            float("inf") if x.get("hours_before_anchor") is None else float(x["hours_before_anchor"]),
            -abs(float(x["trace_contribution"])),
        ),
    )[:top_events_k]
    remote_top = sorted(
        mapped,
        key=lambda x: (
            -1.0 if x.get("hours_before_anchor") is None else float(x["hours_before_anchor"]),
            -abs(float(x["trace_contribution"])),
        ),
        reverse=True,
    )[:top_events_k]
    feature_profile = build_feature_profile(mapped, profile_top_k)
    trace_logit_sum = float(sum(float(x["trace_contribution"]) for x in mapped))

    return {
        "task": task,
        "patient_id": int(md["patient_id"]),
        "encounter_id": int(md["encounter_id"]),
        "split": md.get("split"),
        "gold": attr_mod.label(row, task),
        "prediction_time": md.get("prediction_time"),
        "admission_time": md.get("admission_time"),
        "discharge_time": md.get("discharge_time"),
        "lr_logit": float(logit.detach().cpu()),
        "lr_prob": float(prob.detach().cpu()),
        "trace_method": "forward_hidden_delta_projected_on_lr_weight",
        "trace_logit_sum_events": trace_logit_sum,
        "n_raw_events": len(events),
        "n_tokenized_events": len(tokenized_event_map),
        "n_tokenized_events_total": int(n_tokenized_events_total),
        "max_token_events": int(max_token_events),
        "valid_positions": int(valid_len),
        "top_pos_events": pos_top,
        "top_neg_events": neg_top,
        "most_recent_top_events": recent_top,
        "remote_top_events": remote_top,
        "feature_profile": feature_profile,
        "llm_factor_summary": {
            "risk_increasing": [
                f"{x['display']} at {x['relative_time_text']} ({x['trace_contribution']:+.4f})"
                for x in pos_top[:20]
            ],
            "risk_decreasing": [
                f"{x['display']} at {x['relative_time_text']} ({x['trace_contribution']:+.4f})"
                for x in neg_top[:20]
            ],
            "most_recent": [
                f"{x['display']} at {x['relative_time_text']} ({x['trace_contribution']:+.4f})"
                for x in recent_top[:20]
            ],
            "remote_or_chronic": [
                f"{x['display']} at {x['relative_time_text']} ({x['trace_contribution']:+.4f})"
                for x in remote_top[:20]
            ],
        },
    }


def load_train_embeddings(train_path: Path, task: str, attr_mod):
    rows_meta = []
    xs, ys = [], []
    with train_path.open() as f:
        for line_no, line in enumerate(f):
            emb = extract_embedding_fast(line)
            if emb is None or len(emb) != 768:
                continue
            y = extract_label_fast(line, task)
            if y is None:
                continue
            m = extract_metadata_fast(line)
            rows_meta.append({
                "train_index": len(rows_meta),
                "line_no": line_no,
                "patient_id": int(m.get("patient_id", -1)),
                "encounter_id": int(m.get("encounter_id", -1)),
                "gold": int(y),
            })
            xs.append(emb)
            ys.append(int(y))
    return rows_meta, np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def extract_embedding_fast(line: str) -> list[float] | None:
    key = '"history_clmbr_embedding"'
    k = line.find(key)
    if k < 0:
        return None
    start = line.find("[", k)
    end = line.find("]", start)
    if start < 0 or end < 0:
        return None
    try:
        return json.loads(line[start:end + 1])
    except Exception:
        return None


def extract_label_fast(line: str, task: str) -> int | None:
    m = re.search(r'"' + re.escape(task) + r'"\s*:\s*([01])', line)
    if not m:
        return None
    return int(m.group(1))


def extract_metadata_fast(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("patient_id", "encounter_id"):
        m = re.search(r'"' + key + r'"\s*:\s*([0-9]+)', line)
        if m:
            out[key] = int(m.group(1))
    m = re.search(r'"split"\s*:\s*"([^"]+)"', line)
    if m:
        out["split"] = m.group(1)
    return out


def save_lr_cache(path: Path, clf: LogisticRegression, train_probs: np.ndarray,
                  train_meta: list[dict[str, Any]], train_y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = np.asarray([json.dumps(x) for x in train_meta], dtype=object)
    np.savez_compressed(
        path,
        coef=clf.coef_[0].astype(np.float32),
        intercept=np.asarray([float(clf.intercept_[0])], dtype=np.float32),
        train_probs=train_probs.astype(np.float32),
        train_y=train_y.astype(np.int64),
        train_meta_json=meta_json,
    )


def load_lr_cache(path: Path):
    d = np.load(path, allow_pickle=True)
    coef = np.asarray(d["coef"], dtype=np.float32)
    intercept = float(np.asarray(d["intercept"], dtype=np.float32)[0])
    train_probs = np.asarray(d["train_probs"], dtype=np.float32)
    train_y = np.asarray(d["train_y"], dtype=np.int64)
    train_meta = [json.loads(str(x)) for x in d["train_meta_json"].tolist()]
    return coef, intercept, train_probs, train_y, train_meta


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("--shard-index must satisfy 0 <= shard_index < num_shards")
    if args.candidate_limit > args.risk_top_k:
        raise SystemExit("--candidate-limit cannot exceed --risk-top-k")

    shard_tag = f"shard_{args.shard_index:02d}of{args.num_shards:02d}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.root / args.task / "dataset_train.jsonl"
    test_path = args.root / args.task / "dataset_test.jsonl"

    print(f"[setup] task={args.task}", flush=True)
    print(f"[setup] manifest={args.manifest}", flush=True)
    print(f"[setup] out_dir={args.out_dir}", flush=True)
    print(f"[setup] risk_top_k={args.risk_top_k} candidate_limit={args.candidate_limit}", flush=True)
    print(f"[setup] max_token_events={args.max_token_events} precision={args.precision}", flush=True)
    print(f"[setup] shard={args.shard_index}/{args.num_shards} tag={shard_tag}", flush=True)

    attr_mod = load_attr_mod()
    coef_np = intercept_float = None
    if args.lr_cache is not None and args.lr_cache.exists() and not args.write_lr_cache:
        print(f"[1/5] loading CLMBR+LR cache: {args.lr_cache}", flush=True)
        coef_np, intercept_float, train_probs, train_y, train_meta = load_lr_cache(args.lr_cache)
        train_x = None
        print(f"[lr-cache] train rows={len(train_y)} pos={int(train_y.sum())}", flush=True)
    else:
        print("[1/5] loading train embeddings and fitting CLMBR+LR ...", flush=True)
        train_meta, train_x, train_y = load_train_embeddings(train_path, args.task, attr_mod)
        clf = LogisticRegression(
            max_iter=args.lr_max_iter,
            class_weight="balanced",
            random_state=42,
            solver=args.lr_solver,
            n_jobs=1 if args.lr_solver == "liblinear" else None,
        )
        clf.fit(train_x, train_y)
        train_probs = clf.predict_proba(train_x)[:, 1].astype(np.float32)
        coef_np = clf.coef_[0].astype(np.float32)
        intercept_float = float(clf.intercept_[0])
        print(f"[lr] train rows={len(train_y)} pos={int(train_y.sum())}", flush=True)
        if args.lr_cache is not None:
            print(f"[lr] writing cache: {args.lr_cache}", flush=True)
            save_lr_cache(args.lr_cache, clf, train_probs, train_meta, train_y)
        if args.write_lr_cache:
            print("[done] wrote LR cache and exiting because --write-lr-cache was set", flush=True)
            return

    print("[2/5] loading manifest queries and risk-near candidates ...", flush=True)
    all_queries = attr_mod.load_manifest_queries(test_path, args.manifest)
    indexed_queries = [
        (global_i, q)
        for global_i, q in enumerate(all_queries)
        if global_i % args.num_shards == args.shard_index
    ]
    queries = [q for _, q in indexed_queries]
    q_x = np.asarray([q["history_clmbr_embedding"] for q in queries], dtype=np.float32)
    if len(queries):
        q_logits = q_x @ np.asarray(coef_np, dtype=np.float32) + float(intercept_float)
        q_probs = (1.0 / (1.0 + np.exp(-q_logits))).astype(np.float32)
    else:
        q_probs = np.array([])
    selected_train_indices: set[int] = set()
    risk_map_path = args.out_dir / f"readmission_trace_risk_top{args.risk_top_k}.{shard_tag}.jsonl"
    with risk_map_path.open("w") as f:
        for local_qi, ((global_qi, q), q_prob) in enumerate(zip(indexed_queries, q_probs)):
            delta = np.abs(train_probs - q_prob)
            top_idx = np.argsort(delta)[:args.risk_top_k]
            selected_for_trace = top_idx[:args.candidate_limit]
            selected_train_indices.update(int(i) for i in selected_for_trace)
            md = attr_mod.meta(q)
            rec = {
                "query_index": int(global_qi),
                "local_query_index": int(local_qi),
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "patient_id": int(md["patient_id"]),
                "encounter_id": int(md["encounter_id"]),
                "gold": attr_mod.label(q, args.task),
                "lr_prob": float(q_prob),
                "risk_top_k": args.risk_top_k,
                "candidate_limit_for_trace": args.candidate_limit,
                "candidates": [
                    {
                        **train_meta[int(ix)],
                        "lr_prob": float(train_probs[int(ix)]),
                        "abs_delta_lr": float(delta[int(ix)]),
                        "rank": rank + 1,
                        "traced": bool(rank < args.candidate_limit),
                    }
                    for rank, ix in enumerate(top_idx)
                ],
            }
            f.write(json.dumps(rec) + "\n")
    print(
        f"[risk] queries={len(queries)}/{len(all_queries)} unique_candidate_traces={len(selected_train_indices)}",
        flush=True,
    )

    print("[3/5] loading CLMBR model/tokenizer ...", flush=True)
    old = attr_mod.load_old()
    device = args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    model, tokenizer = old._load_embedding_model(str(old.DEFAULT_CLMBR_MODEL), device)
    model.eval()
    if device == "cuda" and args.precision == "bf16":
        model.to(dtype=torch.bfloat16)
    model_dtype = next(model.parameters()).dtype
    coef = torch.tensor(coef_np, dtype=model_dtype, device=device)
    intercept = torch.tensor(float(intercept_float), dtype=model_dtype, device=device)

    query_out = args.out_dir / f"readmission_trace_query.{shard_tag}.jsonl"
    cand_out = args.out_dir / f"readmission_trace_candidate_index.{shard_tag}.jsonl"
    done_q = attr_mod.existing_keys(query_out)
    done_c = attr_mod.existing_keys(cand_out)

    print(f"[4/5] computing query traces; resume_done={len(done_q)}", flush=True)
    with query_out.open("a") as f:
        for local_i, (global_i, q) in enumerate(indexed_queries):
            k = attr_mod.key_of(q)
            if k in done_q:
                continue
            rec = compute_forward_trace(
                q, task=args.task, old=old, tokenizer=tokenizer, model=model,
                coef=coef, intercept=intercept, device=device,
                top_events_k=args.top_events_k, profile_top_k=args.profile_top_k,
                max_token_events=args.max_token_events, attr_mod=attr_mod,
            )
            rec["query_index"] = int(global_i)
            rec["local_query_index"] = int(local_i)
            rec["shard_index"] = args.shard_index
            rec["num_shards"] = args.num_shards
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [query_trace] {local_i + 1}/{len(queries)}", flush=True)

    print(
        f"[5/5] computing candidate traces; selected={len(selected_train_indices)} "
        f"resume_done={len(done_c)}",
        flush=True,
    )
    selected = set(selected_train_indices)
    selected_line_to_train_index = {
        int(train_meta[int(ix)]["line_no"]): int(ix)
        for ix in selected
    }
    n_done = 0
    with train_path.open() as fin, cand_out.open("a") as fout:
        for line_no, line in enumerate(fin):
            if line_no not in selected_line_to_train_index:
                continue
            r = json.loads(line)
            filtered_idx = selected_line_to_train_index[line_no]
            k = attr_mod.key_of(r)
            if k in done_c:
                continue
            rec = compute_forward_trace(
                r, task=args.task, old=old, tokenizer=tokenizer, model=model,
                coef=coef, intercept=intercept, device=device,
                top_events_k=args.top_events_k, profile_top_k=args.profile_top_k,
                max_token_events=args.max_token_events, attr_mod=attr_mod,
            )
            rec["train_index"] = filtered_idx
            rec["shard_index"] = args.shard_index
            rec["num_shards"] = args.num_shards
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 25 == 0:
                print(f"  [candidate_trace] wrote {n_done}", flush=True)

    summary = {
        "task": args.task,
        "manifest": str(args.manifest),
        "risk_top_k": args.risk_top_k,
        "candidate_limit": args.candidate_limit,
        "top_events_k": args.top_events_k,
        "profile_top_k": args.profile_top_k,
        "max_token_events": args.max_token_events,
        "precision": args.precision,
        "n_train": int(len(train_y)),
        "n_train_pos": int(train_y.sum()),
        "n_queries_all": int(len(all_queries)),
        "n_queries_shard": int(len(queries)),
        "n_selected_unique_train": int(len(selected_train_indices)),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "outputs": {
            "query_trace": str(query_out),
            "candidate_trace_index": str(cand_out),
            "risk_topk_map": str(risk_map_path),
        },
    }
    summary_path = args.out_dir / f"summary.{shard_tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
