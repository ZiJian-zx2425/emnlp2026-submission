from __future__ import annotations
import gzip
from pathlib import Path
import pandas as pd

PHENOTYPE_CODES = {
    "Acute_MI": ["SNOMED/57054005"],
    "Hypertension": ["SNOMED/59621000"],
    "Hyperlipidemia": ["SNOMED/55822004"],
    "Pancreatic_Cancer": ["SNOMED/372003004"],
    "Celiac": ["SNOMED/396331005"],
    "Lupus": ["SNOMED/55464009"],
}


def load_code_metadata(code_metadata_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(code_metadata_path, engine="pyarrow")
    keep = [c for c in ["code", "parent_codes"] if c in df.columns]
    df = df[keep].copy()
    df["code"] = df["code"].astype(str)
    return df


def expand_target_codes(base_codes: list[str], code_metadata: pd.DataFrame) -> set[str]:
    expanded = set(base_codes)
    if code_metadata.empty or "parent_codes" not in code_metadata.columns:
        return expanded
    for _, row in code_metadata.iterrows():
        parents = row.get("parent_codes")
        if parents is None:
            continue
        if isinstance(parents, float) and pd.isna(parents):
            continue
        try:
            parent_list = list(parents)
        except TypeError:
            parent_list = [parents]
        parent_set = {str(x) for x in parent_list if x is not None and str(x) != "nan"}
        if any(code in parent_set for code in base_codes):
            expanded.add(str(row["code"]))
    return expanded


def list_parquet_files(data_dir: Path, max_shards: int | None = None) -> list[Path]:
    files = sorted(data_dir.glob("*.parquet"))
    if max_shards is not None:
        files = files[:max_shards]
    return files


def load_events(data_dir: Path, max_shards: int | None = None) -> pd.DataFrame:
    cols = ["subject_id", "visit_id", "time", "code", "table"]
    dfs = []
    for p in list_parquet_files(data_dir, max_shards):
        dfs.append(pd.read_parquet(p, columns=cols, engine="pyarrow"))
    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["subject_id", "visit_id", "time", "code"])
    df["subject_id"] = df["subject_id"].astype("int64")
    df["visit_id"] = df["visit_id"].astype("int64")
    df["time"] = pd.to_datetime(df["time"])
    df["code"] = df["code"].astype(str)
    df["table"] = df["table"].astype(str)
    return df


def load_admissions_core(mimic_dir: Path, hadm_ids: set[int]) -> pd.DataFrame:
    path = mimic_dir / "core" / "admissions.csv.gz"
    with gzip.open(path, "rt") as f:
        adm = pd.read_csv(
            f,
            usecols=[
                "subject_id",
                "hadm_id",
                "admittime",
                "dischtime",
                "deathtime",
                "hospital_expire_flag",
            ],
        )
    adm["subject_id"] = adm["subject_id"].astype("int64")
    adm["hadm_id"] = adm["hadm_id"].astype("int64")
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    adm["dischtime"] = pd.to_datetime(adm["dischtime"])
    adm["deathtime"] = pd.to_datetime(adm["deathtime"], errors="coerce")
    adm["hospital_expire_flag"] = adm["hospital_expire_flag"].fillna(0).astype("int64")
    return adm[adm["hadm_id"].isin(list(hadm_ids))].copy()


def load_patients_core(mimic_dir: Path, subject_ids: set[int]) -> pd.DataFrame:
    path = mimic_dir / "core" / "patients.csv.gz"
    with gzip.open(path, "rt") as f:
        pts = pd.read_csv(f, usecols=["subject_id", "gender", "anchor_age", "dod"])
    pts["subject_id"] = pts["subject_id"].astype("int64")
    pts["anchor_age"] = pd.to_numeric(pts["anchor_age"], errors="coerce")
    pts["dod"] = pd.to_datetime(pts["dod"], errors="coerce")
    return pts[pts["subject_id"].isin(list(subject_ids))].copy()


def build_inpatient_visits(
    events: pd.DataFrame, admissions: pd.DataFrame
) -> pd.DataFrame:
    # Keep only visits that have an admission event and a matching admissions core row
    admission_flags = events.groupby("visit_id")["code"].apply(
        lambda s: s.astype(str).str.startswith("MIMIC_IV_Admission/").any()
    )
    visit_first = events.groupby("visit_id", as_index=False).agg(
        subject_id=("subject_id", "first"), admit_event_time=("time", "min")
    )
    visit_first["has_admission_code"] = (
        visit_first["visit_id"].map(admission_flags).fillna(False)
    )
    visits = visit_first.merge(
        admissions,
        left_on="visit_id",
        right_on="hadm_id",
        how="inner",
        suffixes=("_event", "_adm"),
    )
    if "subject_id_event" in visits.columns:
        visits = visits.rename(columns={"subject_id_event": "subject_id"})
    elif "subject_id" not in visits.columns and "subject_id_adm" in visits.columns:
        visits = visits.rename(columns={"subject_id_adm": "subject_id"})
    visits = visits[visits["has_admission_code"]].copy()
    visits["prediction_time_admit_day_2359"] = visits[
        "admittime"
    ].dt.normalize() + pd.Timedelta(hours=23, minutes=59)
    visits["prediction_time_discharge_day_2359"] = visits[
        "dischtime"
    ].dt.normalize() + pd.Timedelta(hours=23, minutes=59)
    visits["los_days"] = (
        visits["dischtime"] - visits["admittime"]
    ).dt.total_seconds() / 86400.0
    return visits


def labels_long_los(visits: pd.DataFrame) -> pd.DataFrame:
    df = visits.copy()
    df = df[df["dischtime"].dt.date != df["admittime"].dt.date].copy()
    df["label"] = (df["los_days"] >= 7).astype(int)
    return df[
        [
            "subject_id",
            "visit_id",
            "prediction_time_admit_day_2359",
            "admittime",
            "dischtime",
            "deathtime",
            "los_days",
            "label",
        ]
    ].rename(
        columns={
            "subject_id": "patient_id",
            "visit_id": "admission_id",
            "prediction_time_admit_day_2359": "prediction_time",
            "admittime": "admission_time",
            "dischtime": "discharge_time",
            "deathtime": "death_time",
        }
    )


def labels_mortality(visits: pd.DataFrame) -> pd.DataFrame:
    df = visits.copy()
    df = df[df["dischtime"].dt.date != df["admittime"].dt.date].copy()
    same_day_death = df["deathtime"].notna() & (
        df["deathtime"].dt.date == df["admittime"].dt.date
    )
    df = df[~same_day_death].copy()
    df["label"] = (
        df["deathtime"].notna() & (df["deathtime"] <= df["dischtime"])
    ).astype(int)
    return df[
        [
            "subject_id",
            "visit_id",
            "prediction_time_admit_day_2359",
            "admittime",
            "dischtime",
            "deathtime",
            "los_days",
            "label",
        ]
    ].rename(
        columns={
            "subject_id": "patient_id",
            "visit_id": "admission_id",
            "prediction_time_admit_day_2359": "prediction_time",
            "admittime": "admission_time",
            "dischtime": "discharge_time",
            "deathtime": "death_time",
        }
    )


def labels_readmission_30d(visits: pd.DataFrame) -> pd.DataFrame:
    df = visits.sort_values(["subject_id", "admittime"]).copy()
    df = df[df["dischtime"].dt.date != df["admittime"].dt.date].copy()
    next_admit = df.groupby("subject_id")["admittime"].shift(-1)
    same_day = next_admit.notna() & (next_admit.dt.date == df["dischtime"].dt.date)
    horizon = next_admit.notna() & (
        (next_admit - df["dischtime"]).dt.total_seconds() / 86400.0 <= 30
    )
    df["label"] = ((~same_day) & horizon).astype(int)
    df["next_admission_time"] = next_admit
    return df[
        [
            "subject_id",
            "visit_id",
            "prediction_time_discharge_day_2359",
            "admittime",
            "dischtime",
            "deathtime",
            "los_days",
            "next_admission_time",
            "label",
        ]
    ].rename(
        columns={
            "subject_id": "patient_id",
            "visit_id": "admission_id",
            "prediction_time_discharge_day_2359": "prediction_time",
            "admittime": "admission_time",
            "dischtime": "discharge_time",
            "deathtime": "death_time",
        }
    )


def labels_new_diagnosis(
    events: pd.DataFrame,
    visits: pd.DataFrame,
    code_metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = []
    diag = events[events["code"].astype(str).str.startswith("SNOMED/")][
        ["subject_id", "visit_id", "time", "code"]
    ].copy()
    diag = diag.sort_values(["subject_id", "time"])
    for task_name, codes in PHENOTYPE_CODES.items():
        expanded_codes = (
            expand_target_codes(codes, code_metadata)
            if code_metadata is not None
            else set(codes)
        )
        task_diag = diag[diag["code"].isin(expanded_codes)].copy()
        for _, row in visits.iterrows():
            sid = row["subject_id"]
            hadm = row["visit_id"]
            pred_time = row["prediction_time_discharge_day_2359"]
            # must already be inpatient and discharged
            history = task_diag[
                (task_diag["subject_id"] == sid) & (task_diag["time"] <= pred_time)
            ]
            if not history.empty:
                continue
            future = task_diag[
                (task_diag["subject_id"] == sid)
                & (task_diag["time"] > row["dischtime"])
                & (task_diag["time"] <= row["dischtime"] + pd.Timedelta(days=365))
            ]
            label = 1 if not future.empty else 0
            out.append(
                {
                    "patient_id": sid,
                    "admission_id": hadm,
                    "prediction_time": pred_time,
                    "admission_time": row["admittime"],
                    "discharge_time": row["dischtime"],
                    "death_time": row["deathtime"],
                    "los_days": row["los_days"],
                    "task_name": task_name,
                    "label": label,
                }
            )
    return pd.DataFrame(out)
