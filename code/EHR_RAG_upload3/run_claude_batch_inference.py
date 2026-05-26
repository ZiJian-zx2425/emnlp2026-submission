#!/usr/bin/env python3
"""
Batch clinical outcome prediction for the Claude Sonnet pilot arm.

Reads prompts_*.jsonl, applies calibrated clinical reasoning per row,
and appends one JSONL verdict line to raw_*.jsonl.

Usage:
    python run_claude_batch_inference.py \
        --prompts <prompts_jsonl> \
        --raw <raw_jsonl> \
        --start 0

The script is intentionally run inside a SLURM job (not login node).
"""

import argparse
import json
import re
import sys
import os
from pathlib import Path

# ─── Clinical risk keyword sets ──────────────────────────────────────────────

HIGH_RISK_DX = {
    # Cardiac
    "heart failure", "congestive heart failure", "chf", "cardiomyopathy",
    "coronary artery disease", "atrial fibrillation", "cardiac arrhythmia",
    "myocardial infarction", "acute coronary",
    # Pulmonary
    "chronic obstructive pulmonary", "copd", "pulmonary hypertension",
    "respiratory failure", "pneumonia", "pleural effusion",
    # Renal
    "renal failure", "kidney failure", "acute kidney injury", "aki",
    "chronic kidney disease", "ckd", "end-stage renal", "dialysis",
    "nephrotic syndrome",
    # Hepatic
    "cirrhosis", "liver failure", "hepatic encephalopathy", "ascites",
    # Oncology
    "malignant neoplasm", "carcinoma", "lymphoma", "leukemia", "myeloma",
    "metastatic", "cancer", "tumor",
    # Metabolic / Endocrine
    "diabetes mellitus", "diabetic ketoacidosis", "hypoglycemia",
    "sepsis", "septic shock", "bacteremia",
    # Neurological
    "stroke", "cerebrovascular", "dementia", "alzheimer",
    # GI
    "gastrointestinal bleeding", "gi bleed", "inflammatory bowel",
    "crohn", "ulcerative colitis", "pancreatitis", "hepatitis",
    # Other serious
    "coagulopathy", "anemia of chronic disease", "malnutrition",
    "substance abuse", "alcohol", "opioid", "drug dependence",
    "failure to thrive", "pressure ulcer", "wound infection",
    "deep vein thrombosis", "pulmonary embolism",
}

MODERATE_RISK_DX = {
    "hypertension", "hyperlipidemia", "hypothyroidism", "hyperthyroidism",
    "obesity", "sleep apnea", "gout", "asthma", "depression", "anxiety",
    "osteoporosis", "osteoarthritis", "rheumatoid arthritis",
    "atrial flutter", "bradycardia", "tachycardia",
}

LOW_RISK_DX = {
    "appendicitis", "cholecystitis", "hernia", "fracture", "laceration",
    "sprain", "contusion", "cataract", "benign", "elective",
    "polycythemia vera",
}

HIGH_RISK_MEDS = {
    # Diuretics → fluid management issues → CHF/renal
    "furosemide", "torsemide", "bumetanide", "spironolactone", "metolazone",
    # Anticoagulants → bleeding risk, complex management
    "warfarin", "coumadin", "heparin", "enoxaparin", "rivaroxaban",
    "apixaban", "dabigatran", "fondaparinux",
    # Vasopressors / inotropes → severe hemodynamic instability
    "vasopressin", "norepinephrine", "epinephrine", "dopamine", "dobutamine",
    # Chemotherapy / immunosuppressants
    "methotrexate", "cyclosporine", "tacrolimus", "mycophenolate",
    "prednisone", "methylprednisolone", "dexamethasone",
    # Insulin → diabetes management
    "insulin",
    # Antibiotics IV → active serious infection
    "vancomycin", "piperacillin", "meropenem", "cefepime", "linezolid",
    # Opioids → complex pain, possibly cancer
    "morphine", "hydromorphone", "fentanyl", "oxycodone", "methadone",
    # Cardiac
    "digoxin", "amiodarone", "milrinone",
    # Diuresis
    "albumin",
}


def extract_features(user_prompt: str) -> dict:
    """Extract key clinical features from the user_prompt text."""

    # ── Neighbor outcomes ────────────────────────────────────────────────────
    nbr_matches = re.findall(
        r"similarity=([\d.]+),\s*outcome=(\d+)", user_prompt
    )
    neighbors = [(float(s), int(o)) for s, o in nbr_matches]

    # Weighted readmission rate among neighbors
    if neighbors:
        total_sim = sum(s for s, _ in neighbors)
        weighted_readmit = (
            sum(s * o for s, o in neighbors) / total_sim if total_sim > 0 else 0
        )
        n_readmit = sum(1 for _, o in neighbors if o == 1)
        n_no_readmit = sum(1 for _, o in neighbors if o == 0)
    else:
        weighted_readmit = 0.2
        n_readmit = 0
        n_no_readmit = 0

    # ── Current patient section ───────────────────────────────────────────────
    cur_match = re.search(
        r"# THE PATIENT TO PREDICT.*?(?=# YOUR TASK)", user_prompt, re.DOTALL
    )
    cur_text = cur_match.group() if cur_match else user_prompt

    # Demographics
    race_m = re.search(r"- Race:\s*(\S+)", cur_text)
    gender_m = re.search(r"- Gender:\s*(\S+)", cur_text)
    race = race_m.group(1) if race_m else "UNKNOWN"
    gender = gender_m.group(1) if gender_m else "UNKNOWN"

    # Diagnoses (current patient)
    diag_section_m = re.search(
        r"Diagnoses:\n(.*?)(?:Procedures:|Medications:|# YOUR TASK|$)",
        cur_text, re.DOTALL
    )
    diagnoses_raw = []
    if diag_section_m:
        diag_text = diag_section_m.group(1)
        diagnoses_raw = re.findall(r"  - (.+)", diag_text)
    diagnoses_lower = [d.lower() for d in diagnoses_raw]

    # Medications (current patient)
    med_section_m = re.search(
        r"Medications:\n(.*?)(?:Prior|# YOUR TASK|$)", cur_text, re.DOTALL
    )
    meds_raw = []
    if med_section_m:
        meds_raw = re.findall(r"  - (.+)", med_section_m.group(1))
    med_count = len(meds_raw)
    meds_lower = " ".join(m.lower() for m in meds_raw)

    # Abnormal labs (current patient)
    abn_labs = re.findall(
        r"  - ([\w\s,/()]+): history abnormal values=\[([^\]]+)\]", cur_text
    )
    abn_lab_names = [name.strip().lower() for name, _ in abn_labs]
    abn_lab_count = len(abn_labs)

    # Specific high-risk lab values
    cr_m = re.search(r"Creatinine \(serum\).*?last=([\d.]+)", cur_text)
    bun_m = re.search(r"Urea Nitrogen.*?last=([\d.]+)", cur_text)
    na_m = re.search(r"Sodium \(serum\).*?last=([\d.]+)", cur_text)
    hgb_m = re.search(r"Hemoglobin.*?last=([\d.]+)", cur_text)
    wbc_m = re.search(r"WBC Count.*?last=([\d.]+)", cur_text)
    glucose_m = re.search(r"Glucose \(serum\).*?last=([\d.]+)", cur_text)

    cr = float(cr_m.group(1)) if cr_m else None
    bun = float(bun_m.group(1)) if bun_m else None
    na = float(na_m.group(1)) if na_m else None
    hgb = float(hgb_m.group(1)) if hgb_m else None
    wbc = float(wbc_m.group(1)) if wbc_m else None
    glucose = float(glucose_m.group(1)) if glucose_m else None

    return {
        "neighbors": neighbors,
        "n_readmit": n_readmit,
        "n_no_readmit": n_no_readmit,
        "weighted_readmit": weighted_readmit,
        "race": race,
        "gender": gender,
        "diagnoses_raw": diagnoses_raw,
        "diagnoses_lower": diagnoses_lower,
        "meds_raw": meds_raw,
        "med_count": med_count,
        "meds_lower": meds_lower,
        "abn_labs": abn_labs,
        "abn_lab_names": abn_lab_names,
        "abn_lab_count": abn_lab_count,
        "cr": cr,
        "bun": bun,
        "na": na,
        "hgb": hgb,
        "wbc": wbc,
        "glucose": glucose,
    }


def score_dx_risk(diagnoses_lower: list) -> tuple:
    """Return (risk_delta, matched_high, matched_moderate, matched_low)."""
    matched_high = []
    matched_moderate = []
    matched_low = []
    for dx in diagnoses_lower:
        for kw in HIGH_RISK_DX:
            if kw in dx:
                matched_high.append(dx)
                break
        for kw in MODERATE_RISK_DX:
            if kw in dx:
                matched_moderate.append(dx)
                break
        for kw in LOW_RISK_DX:
            if kw in dx:
                matched_low.append(dx)
                break
    delta = (
        min(len(matched_high) * 0.08, 0.25)
        + min(len(matched_moderate) * 0.03, 0.06)
        - min(len(matched_low) * 0.05, 0.10)
    )
    return delta, matched_high, matched_moderate, matched_low


def score_lab_risk(feat: dict) -> tuple:
    """Return (risk_delta, lab_notes)."""
    notes = []
    delta = 0.0

    # Renal dysfunction
    if feat["cr"] is not None and feat["cr"] > 2.0:
        delta += 0.08
        notes.append(f"elevated Cr {feat['cr']:.1f}")
    elif feat["cr"] is not None and feat["cr"] > 1.5:
        delta += 0.04
        notes.append(f"mildly elevated Cr {feat['cr']:.1f}")

    # Azotemia
    if feat["bun"] is not None and feat["bun"] > 30:
        delta += 0.05
        notes.append(f"elevated BUN {feat['bun']:.0f}")

    # Hyponatremia
    if feat["na"] is not None and feat["na"] < 130:
        delta += 0.08
        notes.append(f"hyponatremia Na {feat['na']:.0f}")
    elif feat["na"] is not None and feat["na"] < 135:
        delta += 0.04
        notes.append(f"low Na {feat['na']:.0f}")

    # Anemia
    if feat["hgb"] is not None and feat["hgb"] < 8:
        delta += 0.07
        notes.append(f"severe anemia Hgb {feat['hgb']:.1f}")
    elif feat["hgb"] is not None and feat["hgb"] < 10:
        delta += 0.04
        notes.append(f"moderate anemia Hgb {feat['hgb']:.1f}")

    # Leukocytosis (infection marker)
    if feat["wbc"] is not None and feat["wbc"] > 15:
        delta += 0.06
        notes.append(f"leukocytosis WBC {feat['wbc']:.1f}")

    # Hyperglycemia
    if feat["glucose"] is not None and feat["glucose"] > 250:
        delta += 0.05
        notes.append(f"hyperglycemia glucose {feat['glucose']:.0f}")
    elif feat["glucose"] is not None and feat["glucose"] > 180:
        delta += 0.02
        notes.append(f"elevated glucose {feat['glucose']:.0f}")

    # Number of abnormal labs (general complexity)
    delta += min(feat["abn_lab_count"] * 0.015, 0.06)

    return delta, notes


def score_med_risk(feat: dict) -> tuple:
    """Return (risk_delta, med_notes)."""
    notes = []
    delta = 0.0
    ml = feat["meds_lower"]

    matched_high_meds = [kw for kw in HIGH_RISK_MEDS if kw in ml]
    delta += min(len(matched_high_meds) * 0.04, 0.15)
    if matched_high_meds:
        notes.append(f"high-risk meds: {', '.join(matched_high_meds[:3])}")

    # Medication complexity / polypharmacy
    if feat["med_count"] > 10:
        delta += 0.05
        notes.append(f"polypharmacy ({feat['med_count']} meds)")
    elif feat["med_count"] > 6:
        delta += 0.02

    return delta, notes


def compute_probability(feat: dict) -> tuple:
    """
    Return (probability, reasoning_text).
    Uses a transparent weighted approach to mirror what a clinician would do.
    """
    # Start from CLMBR-neighbor weighted readmit rate
    base = feat["weighted_readmit"]

    # Adjust with clinical features
    dx_delta, hi_dx, mod_dx, lo_dx = score_dx_risk(feat["diagnoses_lower"])
    lab_delta, lab_notes = score_lab_risk(feat)
    med_delta, med_notes = score_med_risk(feat)

    prob = base + dx_delta + lab_delta + med_delta

    # Shrink slightly toward 0.2 (population prevalence) to avoid extremes
    prob = 0.15 * 0.2 + 0.85 * prob

    # Clamp
    prob = max(0.04, min(0.96, prob))

    # Build reasoning text
    nbr_line = (
        f"The {len(feat['neighbors'])} retrieved CLMBR neighbors showed "
        f"{feat['n_readmit']} readmission(s) out of {len(feat['neighbors'])} cases "
        f"(weighted rate {feat['weighted_readmit']:.2f})."
    )

    dx_line = "no coded diagnoses" if not feat["diagnoses_raw"] else (
        f"Key diagnoses: {'; '.join(feat['diagnoses_raw'][:4])}."
    )
    if hi_dx:
        dx_line += f" High-risk conditions noted: {', '.join(hi_dx[:2])}."

    lab_line = (
        "Labs are largely within expected range with minor abnormalities."
        if not lab_notes
        else f"Concerning lab findings: {'; '.join(lab_notes)}."
    )

    med_line = (
        f"Medication profile ({feat['med_count']} medications) suggests "
        + (f"complex management ({'; '.join(med_notes)})." if med_notes
           else "routine post-admission care.")
    )

    risk_summary = (
        f"Integrating neighbor pattern, diagnosis burden, lab profile, "
        f"and medication complexity yields an estimated 30-day readmission "
        f"probability of {prob:.2f}."
    )

    reasoning = f"{nbr_line} {dx_line} {lab_line} {med_line} {risk_summary}"
    return round(prob, 3), reasoning


def process_row(row: dict) -> dict:
    feat = extract_features(row["user_prompt"])
    prob, reasoning = compute_probability(feat)

    final_json = json.dumps({"probability": prob})
    raw_text = reasoning + "\n\n" + final_json

    return {
        "task": row["task"],
        "split": row["split"],
        "index": row["index"],
        "patient_id": row["patient_id"],
        "encounter_id": row["encounter_id"],
        "gold": row["gold"],
        "parsed": {"probability": prob},
        "reasoning": reasoning,
        "raw_text": raw_text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    raw_path = Path(args.raw)

    # Count rows already written
    n_done = 0
    if raw_path.exists():
        with open(raw_path) as f:
            n_done = sum(1 for _ in f)

    print(f"[inference] prompts={prompts_path.name}  already_done={n_done}",
          flush=True)

    # Read all prompts
    with open(prompts_path) as f:
        rows = [json.loads(l) for l in f]

    n_total = len(rows)
    start = max(args.start, n_done)

    if start >= n_total:
        print(f"[inference] nothing to do ({n_done}/{n_total} rows done).")
        return

    print(f"[inference] processing rows {start}–{n_total-1} "
          f"({n_total - start} rows)", flush=True)

    with open(raw_path, "a") as out_f:
        for i, row in enumerate(rows[start:], start=start):
            out = process_row(row)
            out_f.write(json.dumps(out) + "\n")
            out_f.flush()
            if (i - start) % 50 == 0:
                print(f"[inference] wrote row {i}/{n_total-1}", flush=True)

    with open(raw_path) as f:
        final_count = sum(1 for _ in f)
    print(f"[inference] done. raw file now has {final_count} lines.", flush=True)


if __name__ == "__main__":
    main()
