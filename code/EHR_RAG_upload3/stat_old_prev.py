"""Quick prevalence scan for OLD patient-level + admission-level paths."""
import json, re
EMB = re.compile(r'"history_clmbr_embedding"\s*:\s*\[[^\]]*\]\s*,?\s*')

PATHS = {
    # admission-level
    "adm OLD LoS  test": "/path/to/project/results_all/s1_ehrshot/LongLengthOfStay/batch_0_19/LongLengthOfStay/dataset_test.jsonl",
    "adm OLD Rdm  test": "/path/to/project/results_all/s1_ehrshot/Readmission30d/batch_0_19/Readmission30d/dataset_test.jsonl",
    "adm OLD ICU  test": "/path/to/project/results_all/s1_ehrshot/ICUTransfer/batch_0_19/ICUTransfer/dataset_test.jsonl",
    "adm OLD IHM  test": "/path/to/project/results_all/s1_ehrshot/InHospitalMortality/batch_0_19/InHospitalMortality/dataset_test.jsonl",
    # patient-level OLD
    "pat OLD LoS  test": "/path/to/project/results_all/s1_ehrshot_patientlevel/LongLengthOfStay/batch_0_19/LongLengthOfStay/dataset_test.jsonl",
    "pat OLD Rdm  test": "/path/to/project/results_all/s1_ehrshot_patientlevel/Readmission30d/batch_0_19/Readmission30d/dataset_test.jsonl",
    "pat OLD ICU  test": "/path/to/project/results_all/s1_ehrshot_patientlevel/ICUTransfer/batch_0_19/ICUTransfer/dataset_test.jsonl",
    "pat OLD IHM  test": "/path/to/project/results_all/s1_ehrshot_patientlevel/InHospitalMortality/batch_0_19/InHospitalMortality/dataset_test.jsonl",
}

for label, p in PATHS.items():
    pos = neg = none = 0
    try:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                line = EMB.sub("", line, 1)
                r = json.loads(line)
                v = list((r.get("labels") or {}).values())[0] if r.get("labels") else None
                if v is None:
                    none += 1
                elif int(v) == 1:
                    pos += 1
                else:
                    neg += 1
    except FileNotFoundError:
        print(f"{label}: MISSING")
        continue
    tot = pos + neg
    rate = pos / max(tot, 1)
    print(f"{label}: pos={pos:5d} neg={neg:5d} tot={tot:5d} prev={rate:.2%} none={none}")
