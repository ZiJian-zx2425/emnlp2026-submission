# EHRSHOT-style labelers on MEDS: reference alignment notes

Date: 2026-04-10
Project root: `/path/to/project/code/EHR_RAG_upload3`

## Goal
Build labelers on MEDS-format parquet to match EHRSHOT benchmark semantics as closely as possible for:
1. In-hospital Mortality (custom, EHRSHOT-style operational outcome)
2. Long Length of Stay
3. 30-day Readmission
4. Assignment of New Diagnoses (6 phenotyping tasks)

---

## Source 1: EHRSHOT benchmark website
URL: https://som-shahlab.github.io/ehrshot-website/docs/intro/benchmark/

### Operational Outcomes (exact wording summary)
- **Long Length of Stay**: predict whether total length of stay during a hospital visit is at least 7 days.
  - Prediction time: **11:59pm on the day of admission**.
  - Exclude visits that last less than one day (same-day discharge).
- **30-day Readmission**: predict whether the patient will be re-admitted within 30 days after discharge.
  - Prediction time: **11:59pm on the day of admission**.
  - Exclude admissions where a readmission occurs on the same day as the corresponding discharge.
- **ICU Transfer**: predict whether patient will be transferred to ICU during hospital visit.
  - Prediction time: **11:59pm on the day of admission**.
  - Exclude ICU transfers occurring on the same day as admission.

### Assignment of New Diagnoses
- Prediction time: **11:59pm on the day of discharge from an inpatient visit**.
- Positive if first diagnosis occurs within **365 days post-discharge**.
- Exclude discharges where patient already has a pre-existing diagnosis of that condition.
- Six tasks listed: **Acute MI, Hypertension, Hyperlipidemia, Pancreatic Cancer, Celiac, Lupus**.

### Implication for our labelers
- Long LOS and Readmission should exactly follow admission-day prediction-time convention.
- Mortality should mirror ICU Transfer's same-day exclusion behavior, but with death-in-visit outcome.
- Phenotyping tasks should operate at discharge time, not admission time.

---

## Source 2: EHRSHOT paper (Table 7 / Appendix C.3)
URL: https://arxiv.org/abs/2307.02028

### Confirmed task timing
- Operational outcome tasks use **admission day 23:59** as prediction time.
- New diagnosis tasks use **discharge day 23:59** as prediction time.
- This confirms we should not move readmission prediction to discharge time; EHRSHOT keeps it at admission day.

### Implication
- Our custom mortality task should stay aligned with the operational outcome family: admission-day 23:59 prediction time, same-day event exclusion.

---

## Source 3: EHRSHOT GitHub
Repo: https://github.com/som-shahlab/ehrshot-benchmark

### Relevant implementation clues
- The benchmark pipeline invokes labelers as a distinct stage and outputs tabular label files.
- Bash scripts indicate tasks are produced independently and later aggregated.
- Their released `labeled_patients.csv` format suggests a canonical label table with subject id, prediction time, and label value.

### Implication
- We should produce one unified parquet with columns at least:
  - `patient_id`
  - `task_name`
  - `prediction_time`
  - `label`
  - `admission_id`
- Keep per-task generation modular, then merge.

---

## Source 4: FEMR / MEDS labeler library
Files:
- `femr/labelers/core.py`
- `femr/labelers/omop.py`

### Key abstractions
- `TimeHorizonEventLabeler`: labels are created from
  1. prediction times
  2. outcome times
  3. a time horizon
- Labels are generated only if the subject is not censored before the time horizon ends.
- `allow_same_time_labels()` can forbid same-time leakage.

### Existing labeler behavior we can mirror
- `MortalityCodeLabeler` exists in MEDS/FEMR libraries as a generic death-code horizon labeler.
- `move_datetime_to_end_of_day()` exists and is the exact helper we want for admission-day/discharge-day 23:59 semantics.
- The same-day exclusion pattern is naturally expressible by:
  - prediction time = end of admission day
  - horizon start = prediction time + epsilon / next day boundary
  - or explicit filtering of outcomes happening on admission day.

### Implication for our custom mortality labeler
We should implement a mortality labeler structurally like the operational outcome labelers:
- prediction candidates = inpatient admissions
- prediction time = 23:59 on admission day
- positive if death occurs before discharge and **not on admission day**
- same-day death excluded, same-day discharge excluded

---

## Source 5: MEDS data standard
Repo: https://github.com/Medical-Event-Data-Standard/meds

### Relevant schema facts
- Core columns: `subject_id`, `time`, `code`, optional `numeric_value`, `text_value`
- Data is shardable parquet, but **subject contiguity** is required.
- Labels are a separate artifact from the event stream.
- Canonical death code exists: `MEDS_DEATH`.

### Implication
- We can label directly on MEDS without converting back to some other schema if our local code reads events per subject correctly.
- We must inspect our local MEDS parquet to determine how inpatient admission boundaries and discharges are encoded.

---

## Source 6: EHRSHOT -> MEDS conversion script
URL: https://github.com/som-shahlab/ehrshot-benchmark/blob/main/ehrshot/bash_scripts/6_convert_to_meds.sh

### Practical implication
- EHRSHOT already acknowledges MEDS as a usable interchange format.
- The key remaining issue is not format conversion, but faithfully reproducing label timing and exclusions.

---

## Local project constraints / observations

### Input data
- Current source directory: `/path/to/project/data/`
- Files are MEDS-format parquet shards such as `data_0.parquet`.

### Important things to verify before coding labelers
1. How inpatient admissions are encoded:
   - Is there an explicit admission code?
   - Is `visit_id` equivalent to hospital admission id?
2. How discharge is encoded:
   - explicit event code, or inferred by last event time for visit?
3. How death is encoded:
   - `MEDS_DEATH`, or source-specific code?
4. Whether diagnosis history spans multiple visits and how prior diagnoses should be checked for phenotyping.

---

## Proposed implementation plan

### Phase 1: Local schema inspection
Write a script to inspect MEDS parquet shards and answer:
- which codes/tables identify inpatient visits
- whether discharge and death events are explicitly present
- whether `visit_id` is stable and sufficient for admission-level grouping

### Phase 2: Labeler modules
Under `EHR_RAG_upload3/` create:
- `mortality_labeler.py`
- `long_los_labeler.py`
- `readmission_30d_labeler.py`
- `phenotype_labelers.py`
- `run_all_labelers.py`
- `patient_level_filter.py`

### Phase 3: Unified output
Emit:
- `labels.parquet`
- `labels_last_admission.parquet`

### Phase 4: Sanity checks
For each task report:
- unique patients
- total labels
- positive prevalence
- labels per patient mean/median

---

## Open ambiguities to resolve before implementation
1. Exact identification of inpatient admission start and discharge in our local MEDS parquet.
2. Exact event/code used for death in our local data.
3. Whether phenotyping tasks should be restricted to inpatient discharge events only or any qualifying discharge-like event in the local pipeline.
4. Whether MEDS labels should use `subject_id` only or `subject_id + visit_id` as the operational primary key for downstream tables.

---

## Bottom line
We have enough authoritative reference material to implement the four task families with the correct EHRSHOT philosophy. The remaining work is local-data inspection, not benchmark-definition ambiguity.
