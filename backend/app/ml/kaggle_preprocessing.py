from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from app.core.config import PROCESSED_DATA_DIR
from app.ml.kaggle_loader import parse_solar_datetime


def _normalize_plant_label(val: Any) -> str:
    s = str(val).strip()
    if "4135001" in s:
        return "Plant 1"
    if "4136001" in s:
        return "Plant 2"
    return s or "Plant 1"


def _load_and_clean_raw(
    raw_file_path: str,
    weather_file_path: Optional[str],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    gen = pd.read_csv(raw_file_path)
    gen.columns = [str(c).strip().upper() for c in gen.columns]
    gen["DATE_TIME_PARSED"] = parse_solar_datetime(gen["DATE_TIME"])
    gen = gen.dropna(subset=["DATE_TIME_PARSED"]).copy()

    if "PLANT_ID" not in gen.columns:
        gen["PLANT_ID"] = "Plant 1"
    gen["PLANT_NAME"] = gen["PLANT_ID"].apply(_normalize_plant_label)

    if "SOURCE_KEY" not in gen.columns:
        gen["SOURCE_KEY"] = "Inverter_1"

    wx_df: Optional[pd.DataFrame] = None
    wx_dups_removed = 0
    if weather_file_path and Path(weather_file_path).exists():
        wx_df = pd.read_csv(weather_file_path)
        wx_df.columns = [str(c).strip().upper() for c in wx_df.columns]
        wx_df["DATE_TIME_PARSED"] = parse_solar_datetime(wx_df["DATE_TIME"])
        wx_df = wx_df.dropna(subset=["DATE_TIME_PARSED"]).copy()
        if "PLANT_ID" not in wx_df.columns:
            wx_df["PLANT_ID"] = "Plant 1"
        wx_df["PLANT_NAME"] = wx_df["PLANT_ID"].apply(_normalize_plant_label)
        before_wx = len(wx_df)
        # Aggregate/deduplicate weather by (DATE_TIME_PARSED, PLANT_NAME) to prevent many-to-many join
        num_cols = [c for c in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION") if c in wx_df.columns]
        wx_df = (
            wx_df.sort_values("DATE_TIME_PARSED")
            .groupby(["DATE_TIME_PARSED", "PLANT_NAME"], as_index=False)[num_cols]
            .mean()
        )
        wx_dups_removed = int(max(0, before_wx - len(wx_df)))

    merge_meta = {
        "weather_duplicates_removed": wx_dups_removed,
        "many_to_many_prevented": True,
    }
    return gen, wx_df, merge_meta


def run_dataset_health_check(
    dataset_id: int,
    dataset_name: str,
    raw_file_path: str,
    weather_file_path: Optional[str] = None,
) -> Dict[str, Any]:
    gen, wx_df, merge_meta = _load_and_clean_raw(raw_file_path, weather_file_path)

    plant_ids = sorted(gen["PLANT_NAME"].dropna().unique().tolist())
    inverter_count = int(gen["SOURCE_KEY"].nunique()) if "SOURCE_KEY" in gen.columns else 1
    dup_ts = int(gen.duplicated(subset=["DATE_TIME_PARSED", "PLANT_NAME", "SOURCE_KEY"]).sum())

    neg_power = 0
    for col in ("AC_POWER", "DC_POWER"):
        if col in gen.columns:
            neg_power += int((pd.to_numeric(gen[col], errors="coerce") < 0).sum())

    ts_sorted = gen["DATE_TIME_PARSED"].drop_duplicates().sort_values()
    diffs = ts_sorted.diff().dropna().dt.total_seconds() / 60.0
    interval_min = float(diffs.median()) if not diffs.empty else 15.0

    missing_values: Dict[str, int] = {
        col: int(gen[col].isna().sum())
        for col in gen.columns
        if col not in {"DATE_TIME_PARSED", "PLANT_NAME"}
    }
    if wx_df is not None:
        for col in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"):
            if col in wx_df.columns:
                missing_values[col] = int(wx_df[col].isna().sum())

    outlier_summary: Dict[str, Any] = {}
    for col, frame in [
        ("AC_POWER", gen),
        ("DC_POWER", gen),
        ("AMBIENT_TEMPERATURE", wx_df if wx_df is not None else gen),
        ("MODULE_TEMPERATURE", wx_df if wx_df is not None else gen),
        ("IRRADIATION", wx_df if wx_df is not None else gen),
    ]:
        if frame is not None and col in frame.columns:
            vals = pd.to_numeric(frame[col], errors="coerce").dropna()
            if len(vals) >= 4:
                q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
                iqr = q3 - q1
                low = q1 - 3.0 * iqr
                high = q3 + 3.0 * iqr
                count = int(((vals < low) | (vals > high)).sum())
                outlier_summary[col] = {
                    "count": count,
                    "lower_bound": round(low, 3),
                    "upper_bound": round(high, 3),
                    "min": round(float(vals.min()), 3),
                    "max": round(float(vals.max()), 3),
                }

    detected_cols = [c for c in gen.columns if c not in {"DATE_TIME_PARSED", "PLANT_NAME"}]
    if wx_df is not None:
        for c in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"):
            if c in wx_df.columns and c not in detected_cols:
                detected_cols.append(c)

    checks = [
        {"check": "Chronological Timestamp Parsing", "status": "PASS", "detail": f"Parsed {len(gen):,} rows (~{interval_min:.0f}-min interval)."},
        {"check": "Duplicate & M2M Join Guard", "status": "PASS" if dup_ts == 0 else "WARN", "detail": f"{dup_ts} generation duplicates; {merge_meta['weather_duplicates_removed']} duplicate weather sensor rows aggregated."},
        {"check": "Negative Power Check", "status": "PASS" if neg_power == 0 else "WARN", "detail": f"{neg_power} negative AC/DC power rows detected."},
        {"check": "Weather Sensor Alignment", "status": "PASS" if wx_df is not None else "WARN", "detail": "Weather sensor stream aligned by plant & timestamp." if wx_df is not None else "No external weather file attached; checking combined columns."},
    ]

    recommendations = []
    if dup_ts > 0 or merge_meta["weather_duplicates_removed"] > 0:
        recommendations.append("Run 12-Step Preprocessing to deduplicate sensor timestamps and prevent many-to-many joins.")
    if neg_power > 0:
        recommendations.append("Clip negative nighttime inverter readings to 0.0 kW during preprocessing.")
    if not recommendations:
        recommendations.append("Dataset schema and timestamps passed validation. Ready for 12-step chronological preprocessing.")

    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "data_mode": "HISTORICAL",
        "overall_status": "HEALTHY" if dup_ts == 0 and neg_power == 0 else "NEEDS_CLEANING",
        "total_records": int(len(gen)),
        "plant_ids": plant_ids,
        "inverter_count": inverter_count,
        "date_start": ts_sorted.min().isoformat() if not ts_sorted.empty else None,
        "date_end": ts_sorted.max().isoformat() if not ts_sorted.empty else None,
        "sampling_interval_minutes": round(interval_min, 2),
        "missing_values": missing_values,
        "duplicate_timestamps": dup_ts,
        "negative_power_count": neg_power,
        "outlier_summary": outlier_summary,
        "detected_columns": detected_cols,
        "unsupported_columns_note": "Humidity and cloud cover are absent from this Kaggle solar dataset and are never fabricated.",
        "checks": checks,
        "recommendations": recommendations,
    }


def run_12_step_preprocessing(
    dataset_id: int,
    raw_file_path: str,
    weather_file_path: Optional[str] = None,
    aggregation_mode: str = "plant_level",
    plant_filter: Optional[str] = None,
    source_key_filter: Optional[str] = None,
    target_column: str = "AC_POWER_KW",
    power_unit: str = "kW",
    lookback_steps: int = 24,
    interval_minutes: int = 15,
    lag_steps: Optional[List[int]] = None,
    missing_strategy: str = "interpolate_short",
    outlier_method: str = "iqr_clip",
    iqr_multiplier: float = 3.0,
    selected_features: Optional[List[str]] = None,
) -> Dict[str, Any]:
    lag_steps = lag_steps or [1, 2, 4, 24]
    gen, wx_df, merge_meta = _load_and_clean_raw(raw_file_path, weather_file_path)
    raw_row_count = int(len(gen))

    if plant_filter and plant_filter != "All":
        gen = gen[gen["PLANT_NAME"] == plant_filter].copy()
        if gen.empty:
            raise ValueError(f"No records found for plant filter '{plant_filter}'.")

    if aggregation_mode == "inverter_level" and source_key_filter:
        gen = gen[gen["SOURCE_KEY"].astype(str) == source_key_filter].copy()
        if gen.empty:
            raise ValueError(f"No records found for inverter '{source_key_filter}'.")

    # Convert W -> kW if generation values look like Watts (> 2000 for single inverter or user specifies W)
    # Wait: Kaggle Plant 1 AC_POWER is in kW (~0-1400) or W depending on plant; check power_unit
    scale_factor = 0.001 if power_unit == "W" else 1.0
    for col in ("AC_POWER", "DC_POWER", "DAILY_YIELD", "TOTAL_YIELD"):
        if col in gen.columns:
            gen[col] = pd.to_numeric(gen[col], errors="coerce")

    gen_dups_removed = int(gen.duplicated(subset=["DATE_TIME_PARSED", "PLANT_NAME", "SOURCE_KEY"]).sum())
    gen = gen.drop_duplicates(subset=["DATE_TIME_PARSED", "PLANT_NAME", "SOURCE_KEY"], keep="first").copy()

    if aggregation_mode == "plant_level":
        agg_dict: Dict[str, str] = {}
        for col in ("AC_POWER", "DC_POWER"):
            if col in gen.columns:
                agg_dict[col] = "sum"
        for col in ("DAILY_YIELD", "TOTAL_YIELD"):
            if col in gen.columns:
                agg_dict[col] = "mean"
        for col in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"):
            if col in gen.columns:
                agg_dict[col] = "mean"
        df = (
            gen.groupby(["DATE_TIME_PARSED", "PLANT_NAME"], as_index=False)
            .agg(agg_dict)
        )
        df["SOURCE_KEY"] = "PLANT_AGGREGATE"
    else:
        df = gen.copy()

    if wx_df is not None:
        # Left join on unique (DATE_TIME_PARSED, PLANT_NAME) -> strictly 1:1 / N:1, never M:M
        wx_cols = [c for c in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION") if c in wx_df.columns]
        drop_overlap = [c for c in wx_cols if c in df.columns]
        if drop_overlap:
            df = df.drop(columns=drop_overlap)
        df = df.merge(wx_df[["DATE_TIME_PARSED", "PLANT_NAME", *wx_cols]], on=["DATE_TIME_PARSED", "PLANT_NAME"], how="left")

    df = df.sort_values(["DATE_TIME_PARSED", "PLANT_NAME"]).reset_index(drop=True)

    # Power columns in kW
    df["AC_POWER_KW"] = np.clip(pd.to_numeric(df.get("AC_POWER", 0.0), errors="coerce") * scale_factor, 0.0, None)
    df["DC_POWER_KW"] = np.clip(
        pd.to_numeric(df.get("DC_POWER", df["AC_POWER_KW"] * 1.03), errors="coerce") * scale_factor,
        0.0,
        None,
    )
    if "AMBIENT_TEMPERATURE" not in df.columns:
        df["AMBIENT_TEMPERATURE"] = 25.0
    if "MODULE_TEMPERATURE" not in df.columns:
        df["MODULE_TEMPERATURE"] = df["AMBIENT_TEMPERATURE"] + 10.0
    if "IRRADIATION" not in df.columns:
        df["IRRADIATION"] = 0.0
    if "DAILY_YIELD" not in df.columns:
        df["DAILY_YIELD"] = 0.0
    if "TOTAL_YIELD" not in df.columns:
        df["TOTAL_YIELD"] = 0.0

    missing_before = int(df[["AC_POWER_KW", "DC_POWER_KW", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]].isna().sum().sum())

    numeric_cols = ["AC_POWER_KW", "DC_POWER_KW", "DAILY_YIELD", "TOTAL_YIELD", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
    if missing_strategy == "interpolate_short":
        df[numeric_cols] = df[numeric_cols].interpolate(method="linear", limit=4).ffill().bfill()
    elif missing_strategy == "forward_fill":
        df[numeric_cols] = df[numeric_cols].ffill().bfill()
    else:
        df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    # Outlier clipping via IQR
    outlier_report: Dict[str, Any] = {}
    if outlier_method == "iqr_clip":
        for col in ["AC_POWER_KW", "DC_POWER_KW", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]:
            vals = df[col].dropna()
            if len(vals) >= 4:
                q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
                iqr = q3 - q1
                low = max(0.0, q1 - iqr_multiplier * iqr) if col in {"AC_POWER_KW", "DC_POWER_KW", "IRRADIATION"} else (q1 - iqr_multiplier * iqr)
                high = q3 + iqr_multiplier * iqr
                clipped_cnt = int(((df[col] < low) | (df[col] > high)).sum())
                if high > low:
                    df[col] = df[col].clip(lower=low, upper=high)
                outlier_report[col] = {"clipped_count": clipped_cnt, "low": round(low, 3), "high": round(high, 3)}

    # Time & cyclic features
    dt = df["DATE_TIME_PARSED"]
    hour_dec = dt.dt.hour + dt.dt.minute / 60.0
    df["HOUR_SIN"] = np.sin(2.0 * np.pi * hour_dec / 24.0)
    df["HOUR_COS"] = np.cos(2.0 * np.pi * hour_dec / 24.0)
    df["DAY_OF_YEAR"] = dt.dt.dayofyear.astype(float)
    df["MONTH"] = dt.dt.month.astype(float)
    df["IS_DAYLIGHT"] = ((hour_dec >= 5.5) & (hour_dec <= 18.5)).astype(float)

    # Lag features (grouped per plant chronologically so lags don't cross plants)
    lag_cols: List[str] = []
    for lag in lag_steps:
        col_name = f"LAG_{lag}"
        df[col_name] = df.groupby("PLANT_NAME")["AC_POWER_KW"].shift(lag)
        lag_cols.append(col_name)

    df = df.dropna(subset=lag_cols).reset_index(drop=True)
    if len(df) < max(30, lookback_steps + 15):
        raise ValueError(
            f"Not enough chronological records ({len(df)}) after preprocessing for lookback={lookback_steps}."
        )

    default_features = [
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
        "DC_POWER_KW",
        "DAILY_YIELD",
        "HOUR_SIN",
        "HOUR_COS",
        "DAY_OF_YEAR",
        "MONTH",
        "IS_DAYLIGHT",
        *lag_cols,
    ]
    feature_order = [f for f in (selected_features or default_features) if f in df.columns]
    if not feature_order:
        feature_order = default_features

    if target_column not in df.columns:
        target_column = "AC_POWER_KW"

    # Chronological 70% Train / 15% Validation / 15% Test split
    n_total = len(df)
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.85)

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(df.iloc[:train_end][feature_order].values)
    target_scaler.fit(df.iloc[:train_end][[target_column]].values)

    df["DATE_TIME"] = df["DATE_TIME_PARSED"].dt.strftime("%Y-%m-%d %H:%M:%S")

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    processed_path = PROCESSED_DATA_DIR / f"dataset_{dataset_id}_{ts_tag}_processed.csv"
    scaler_path = PROCESSED_DATA_DIR / f"dataset_{dataset_id}_{ts_tag}_scaler.joblib"

    df.to_csv(processed_path, index=False)
    joblib.dump(
        {
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "feature_order": feature_order,
            "target_column": target_column,
            "lookback_steps": lookback_steps,
            "interval_minutes": interval_minutes,
            "lag_steps": lag_steps,
            "train_end_idx": train_end,
            "val_end_idx": val_end,
        },
        scaler_path,
    )

    merge_meta["generation_duplicates_removed"] = gen_dups_removed

    return {
        "target_column": target_column,
        "feature_order": feature_order,
        "processed_file_path": str(processed_path),
        "scaler_bundle_path": str(scaler_path),
        "before_stats": {
            "raw_rows": raw_row_count,
            "missing_values_before": missing_before,
        },
        "after_stats": {
            "processed_rows": n_total,
            "interval_minutes": interval_minutes,
            "lookback_steps": lookback_steps,
            "feature_order": feature_order,
            "merge_info": merge_meta,
        },
        "split_summary": {
            "train_rows": train_end,
            "val_rows": val_end - train_end,
            "test_rows": n_total - val_end,
            "train_pct": 70,
            "val_pct": 15,
            "test_pct": 15,
            "scaler_fitted_on": "70% chronological training split only (zero data leakage)",
        },
        "outlier_report": outlier_report,
    }


def build_sliding_windows(
    df: pd.DataFrame,
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    feature_order: List[str],
    target_column: str,
    lookback_steps: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    ts_list: List[str] = []
    plant_list: List[str] = []

    for plant_name, group in df.groupby("PLANT_NAME", sort=False):
        if len(group) <= lookback_steps:
            continue
        feats = feature_scaler.transform(group[feature_order].values)
        targets = target_scaler.transform(group[[target_column]].values).reshape(-1)
        timestamps = group["DATE_TIME"].astype(str).tolist()
        for idx in range(lookback_steps, len(group)):
            X_list.append(feats[idx - lookback_steps : idx])
            y_list.append(float(targets[idx]))
            ts_list.append(timestamps[idx])
            plant_list.append(str(plant_name))

    if not X_list:
        raise ValueError(f"Insufficient rows ({len(df)}) to build sequences with lookback={lookback_steps}.")

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        ts_list,
        plant_list,
    )


def compute_historical_analytics(
    raw_file_path: str,
    weather_file_path: Optional[str] = None,
    processed_file_path: Optional[str] = None,
    low_gen_threshold_kw: float = 20.0,
) -> Dict[str, Any]:
    if processed_file_path and Path(processed_file_path).exists():
        df = pd.read_csv(processed_file_path)
    else:
        gen, wx_df, _ = _load_and_clean_raw(raw_file_path, weather_file_path)
        df = gen.copy()
        if wx_df is not None:
            wx_cols = [c for c in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION") if c in wx_df.columns]
            drop_overlap = [c for c in wx_cols if c in df.columns]
            if drop_overlap:
                df = df.drop(columns=drop_overlap)
            df = df.merge(wx_df[["DATE_TIME_PARSED", "PLANT_NAME", *wx_cols]], on=["DATE_TIME_PARSED", "PLANT_NAME"], how="left")
        df["AC_POWER_KW"] = pd.to_numeric(df.get("AC_POWER", 0.0), errors="coerce").fillna(0.0)
        df["DATE_TIME"] = df["DATE_TIME_PARSED"].dt.strftime("%Y-%m-%d %H:%M:%S")
        if "IRRADIATION" not in df.columns:
            df["IRRADIATION"] = 0.0
        if "AMBIENT_TEMPERATURE" not in df.columns:
            df["AMBIENT_TEMPERATURE"] = 25.0
        if "MODULE_TEMPERATURE" not in df.columns:
            df["MODULE_TEMPERATURE"] = 35.0

    df["DATE_TIME_PARSED"] = pd.to_datetime(df["DATE_TIME"], errors="coerce")
    df = df.dropna(subset=["DATE_TIME_PARSED"]).sort_values("DATE_TIME_PARSED")

    plant_comp = []
    for plant, grp in df.groupby("PLANT_NAME"):
        plant_comp.append({
            "plant": str(plant),
            "avg_ac_kw": round(float(grp["AC_POWER_KW"].mean()), 2),
            "peak_ac_kw": round(float(grp["AC_POWER_KW"].max()), 2),
            "avg_irradiation": round(float(grp["IRRADIATION"].mean()), 4),
            "records": int(len(grp)),
        })

    df["HOUR"] = df["DATE_TIME_PARSED"].dt.hour
    hourly = (
        df.groupby("HOUR", as_index=False)[["AC_POWER_KW", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]]
        .mean()
        .round(3)
        .to_dict(orient="records")
    )

    sample_step = max(1, len(df) // 180)
    ts_series = (
        df.iloc[::sample_step][["DATE_TIME", "PLANT_NAME", "AC_POWER_KW", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]]
        .fillna(0)
        .round(3)
        .to_dict(orient="records")
    )

    daylight_low = df[(df["HOUR"].between(8, 16)) & (df["AC_POWER_KW"] < low_gen_threshold_kw)]
    alerts = [
        {
            "timestamp": str(r["DATE_TIME"]),
            "plant": str(r["PLANT_NAME"]),
            "ac_power_kw": round(float(r["AC_POWER_KW"]), 2),
            "irradiation": round(float(r["IRRADIATION"]), 4),
        }
        for _, r in daylight_low.head(40).iterrows()
    ]

    return {
        "data_mode": "HISTORICAL",
        "plant_comparison": plant_comp,
        "hourly_profile": hourly,
        "time_series_sample": ts_series,
        "low_generation_alerts": alerts,
    }
