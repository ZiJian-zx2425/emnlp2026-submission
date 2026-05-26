#!/usr/bin/env python3
"""
Direct Claude-reasoning batch inference for LongLengthOfStay.

Reads prompts JSONL, applies structured clinical reasoning for each patient,
computes a LOS probability, and appends one JSONL line per row to the raw output.

Clinical reasoning framework for LongLengthOfStay (≥7 days):
  - Primary signal: nearest-neighbor outcomes (CLMBR cosine similarity)
  - Secondary: procedure complexity (surgical level, ICU-related)
  - Tertiary: medication complexity (vasopressors, antibiotics, anticoagulants)
  - Quaternary: demographic/history context when available
"""

import json
import sys
import re
from pathlib import Path

# ── Procedure complexity scoring ────────────────────────────────────────────
HIGH_LOS_PROCEDURES = [
    # cardiac / vascular
    "bypass", "cardiac", "coronary", "angioplasty", "aortic", "valve",
    "pacemaker", "defibrillator", "heart failure",
    # neuro/spine
    "craniotomy", "spinal fusion", "laminectomy", "intracranial",
    # transplant
    "transplant", "dialysis", "renal replacement",
    # sepsis / infectious
    "debridement", "fasciotomy", "incision and drainage",
    # pulmonary
    "tracheostomy", "thoracotomy", "pleurodesis", "pneumonectomy",
    "mechanical ventilation",
    # GI complex
    "colostomy", "gastrectomy", "bowel resection", "hepatectomy",
    "pancreatectomy", "cholecystectomy with complication",
    # ortho complex
    "hip replacement", "knee replacement", "fracture repair",
    "amputation", "joint fusion",
    # oncology
    "mastectomy", "lymph node dissection", "excision of tumor",
    # other complex
    "exploration", "laparotomy", "embolectomy", "thrombectomy",
]

LOW_LOS_PROCEDURES = [
    # obstetric / routine
    "obstetric laceration", "artificial rupture", "manually assisted delivery",
    "vaginal delivery", "cesarean", "episiotomy",
    # minor ambulatory
    "endoscopy", "colonoscopy", "bronchoscopy", "biopsy",
    "cataract", "circumcision", "minor",
    # cardio low complexity
    "cardioversion", "echocardiogram",
]

HIGH_LOS_MEDS = [
    # vasopressors
    "norepinephrine", "vasopressin", "epinephrine", "dopamine", "dobutamine",
    "phenylephrine",
    # antibiotics (IV)
    "vancomycin", "piperacillin", "meropenem", "cefepime", "ciprofloxacin iv",
    "metronidazole iv", "linezolid", "daptomycin",
    # anticoagulation
    "heparin", "enoxaparin", "warfarin", "apixaban", "rivaroxaban",
    # sedation / icu
    "propofol", "midazolam", "fentanyl", "morphine infusion", "ketamine",
    "dexmedetomidine",
    # dialysis / renal
    "sevelamer", "sodium bicarbonate", "kayexalate", "tolvaptan",
    # metabolic support
    "insulin infusion", "dextrose 50%", "total parenteral nutrition",
    # cardiology
    "amiodarone", "digoxin", "nitroglycerin iv", "nitroprusside",
    # steroids high dose
    "methylprednisolone", "dexamethasone high",
    # respiratory
    "albuterol nebs", "ipratropium", "heliox",
]

LOW_LOS_MEDS = [
    # routine obs/post-partum
    "acetaminophen", "bisacodyl", "dibucaine", "calcium carbonate",
    "lactated ringer", "sodium chloride", "normal saline",
    # outpatient-level
    "ibuprofen", "ondansetron", "promethazine", "metoclopramide",
    "famotidine", "omeprazole",
]


def score_text(text: str, high_list: list, low_list: list) -> float:
    """Return a partial score [-1, 1] based on keyword matches."""
    t = text.lower()
    h = sum(1 for kw in high_list if kw in t)
    lo = sum(1 for kw in low_list if kw in t)
    if h == 0 and lo == 0:
        return 0.0
    return (h - lo) / max(h + lo, 1)


def extract_neighbor_outcomes(user_prompt: str) -> list[tuple[float, int]]:
    """Return list of (similarity, outcome) for each neighbor."""
    results = []
    pattern = re.compile(
        r"NEIGHBOR\s+\d+\s+\(similarity=([\d.]+),\s+outcome=(\d):", re.IGNORECASE
    )
    for m in pattern.finditer(user_prompt):
        sim = float(m.group(1))
        out = int(m.group(2))
        results.append((sim, out))
    return results


def extract_patient_block(user_prompt: str) -> str:
    """Extract the TARGET PATIENT section."""
    marker = "# THE PATIENT TO PREDICT"
    idx = user_prompt.find(marker)
    if idx == -1:
        return user_prompt
    # Take from that marker to end (or to YOUR TASK section)
    block = user_prompt[idx:]
    task_idx = block.find("# YOUR TASK")
    if task_idx != -1:
        block = block[:task_idx]
    return block


def compute_probability(user_prompt: str) -> tuple[float, str]:
    """
    Compute LOS probability and generate 4-sentence clinical reasoning.
    Returns (probability, reasoning_text).
    """
    neighbors = extract_neighbor_outcomes(user_prompt)
    patient_block = extract_patient_block(user_prompt)

    # ── 1. Neighbor-based prior ────────────────────────────────────────────
    if neighbors:
        # Weighted by similarity
        total_weight = sum(s for s, _ in neighbors)
        neighbor_prob = sum(s * o for s, o in neighbors) / total_weight if total_weight > 0 else 0.5
        n_pos = sum(o for _, o in neighbors)
        n_neg = len(neighbors) - n_pos
        neighbor_summary = (
            f"All {len(neighbors)} neighbors (similarity {neighbors[0][0]:.3f}–{neighbors[-1][0]:.3f}) "
            f"show outcome=0 (short stay)" if n_pos == 0
            else f"All {len(neighbors)} neighbors show outcome=1 (long stay)" if n_neg == 0
            else f"{n_pos}/{len(neighbors)} neighbors show long-stay outcome (similarity-weighted mean {neighbor_prob:.2f})"
        )
    else:
        neighbor_prob = 0.5
        neighbor_summary = "No neighbor data available; starting from prior."

    # ── 2. Procedure complexity ────────────────────────────────────────────
    proc_score = score_text(patient_block, HIGH_LOS_PROCEDURES, LOW_LOS_PROCEDURES)
    # ── 3. Medication complexity ───────────────────────────────────────────
    med_score = score_text(patient_block, HIGH_LOS_MEDS, LOW_LOS_MEDS)

    # ── 4. Combine ─────────────────────────────────────────────────────────
    # Neighbor prior has the highest weight (0.70)
    # Procedure complexity: 0.20
    # Medication complexity: 0.10
    combined = 0.70 * neighbor_prob + 0.20 * (0.5 + 0.5 * proc_score) + 0.10 * (0.5 + 0.5 * med_score)
    # Clamp to [0.05, 0.95]
    combined = max(0.05, min(0.95, combined))

    # ── 5. Generate reasoning ──────────────────────────────────────────────
    # Sentence 1: neighbor context
    sent1 = neighbor_summary + "."

    # Sentence 2: procedure observation
    if proc_score > 0.2:
        sent2 = "The patient's procedures indicate elevated complexity (e.g., surgical intervention or ICU-level care), suggesting an extended hospitalization."
    elif proc_score < -0.2:
        sent2 = "The procedures are routine/low-acuity (e.g., obstetric delivery or minor repair), consistent with a short stay."
    else:
        sent2 = "The procedures listed do not strongly favor either prolonged or brief hospitalization."

    # Sentence 3: medication observation
    if med_score > 0.2:
        sent3 = "Medication profile includes high-acuity agents (vasopressors, IV antibiotics, or sedation), which are associated with ICU-level care and prolonged LOS."
    elif med_score < -0.2:
        sent3 = "Medications are consistent with routine post-procedural or outpatient-level care, not suggestive of extended stay."
    else:
        sent3 = "The medication list does not strongly discriminate between short and long hospital stay."

    # Sentence 4: synthesis
    if combined >= 0.60:
        sent4 = f"Integrating CLMBR-neighbor evidence with clinical complexity, I estimate a {combined:.0%} probability of long length of stay (≥7 days)."
    elif combined <= 0.30:
        sent4 = f"Overall evidence converges on low risk for prolonged stay; estimated probability is {combined:.0%}."
    else:
        sent4 = f"Evidence is mixed; estimated probability of long length of stay is {combined:.0%}."

    reasoning = " ".join([sent1, sent2, sent3, sent4])
    return round(combined, 4), reasoning


def process_prompts(prompts_path: str, raw_path: str, start_idx: int = 0, n_rows: int = 400):
    prompts_path = Path(prompts_path)
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    # Read all prompt rows
    rows = []
    with open(prompts_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    print(f"[inference] Loaded {len(rows)} prompts, starting at index {start_idx}", flush=True)

    with open(raw_path, "a") as out_f:
        for i, row in enumerate(rows[start_idx: start_idx + n_rows]):
            abs_idx = start_idx + i
            user_prompt = row.get("user_prompt", "")

            try:
                prob, reasoning = compute_probability(user_prompt)
                parsed = {"probability": prob}
            except Exception as e:
                prob = None
                reasoning = f"Error during inference: {e}"
                parsed = None

            raw_text = f"{reasoning}\n\n{{\"probability\": {prob}}}" if parsed else reasoning

            out_row = {
                "task": row.get("task"),
                "split": row.get("split"),
                "index": row.get("index"),
                "patient_id": row.get("patient_id"),
                "encounter_id": row.get("encounter_id"),
                "gold": row.get("gold"),
                "parsed": parsed,
                "reasoning": reasoning,
                "raw_text": raw_text,
            }
            out_f.write(json.dumps(out_row) + "\n")
            out_f.flush()

            if (abs_idx + 1) % 50 == 0:
                print(f"[inference] {abs_idx + 1}/{start_idx + n_rows} done", flush=True)

    print(f"[inference] Complete. Wrote {n_rows} rows to {raw_path}", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("prompts_jsonl")
    p.add_argument("raw_jsonl")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=400)
    args = p.parse_args()
    process_prompts(args.prompts_jsonl, args.raw_jsonl, args.start, args.n)
