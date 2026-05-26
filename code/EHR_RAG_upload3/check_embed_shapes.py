"""Check embedding shape distribution in Readm dataset."""
import json, re
from collections import Counter
EMB = re.compile(r'"history_clmbr_embedding"\s*:\s*\[[^\]]*\]\s*,?\s*')

PATHS = {
    "Readm  adm NEW": "/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl",
    "LoS    adm NEW": "/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/dataset_all.jsonl",
    "ICU    adm NEW": "/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/dataset_all.jsonl",
    "Readm  pat NEW": "/path/to/project/results_all/s1_ehrshot_patientlevel/batch_0_19/Readmission30d/dataset_all.jsonl",
}

for label, p in PATHS.items():
    cnt = Counter()
    n_empty = 0
    n_768 = 0
    n_other = 0
    n_total = 0
    examples_empty = []
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_total += 1
            emb = r.get("history_clmbr_embedding") or []
            L = len(emb)
            cnt[L] += 1
            if L == 0:
                n_empty += 1
                if len(examples_empty) < 3:
                    m = r.get("metadata") or {}
                    examples_empty.append(
                        f"pid={m.get('patient_id')} eid={m.get('encounter_id')} adm={m.get('admission_time')} disch={m.get('discharge_time')}"
                    )
            elif L == 768:
                n_768 += 1
            else:
                n_other += 1
    print(f"\n=== {label} ===")
    print(f"  n_total={n_total}  768-dim={n_768}  empty(0)={n_empty}  other={n_other}")
    print(f"  shape distribution: {dict(cnt.most_common(5))}")
    if examples_empty:
        print(f"  empty-embedding examples:")
        for e in examples_empty:
            print(f"    {e}")
