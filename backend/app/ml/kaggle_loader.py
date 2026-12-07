import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.config import KAGGLE_DATASET_SLUG, RAW_DATA_DIR, is_kaggle_configured


def safe_resolve_child(base_dir: Path, filename: str) -> Path:
    clean_name = Path(filename).name
    if not clean_name:
        raise ValueError("Invalid empty filename.")
    base = base_dir.resolve()
    target = (base / clean_name).resolve()
    if not str(target).startswith(str(base)):
        raise ValueError(f"Unsafe file path rejected: {filename}")
    return target


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[Path]:
    extracted: List[Path] = []
    base = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if not member_name or member_name.startswith("."):
                continue
            suffix = Path(member_name).suffix.lower()
            if suffix not in {".csv", ".xlsx", ".xls"}:
                continue
            out_path = (base / member_name).resolve()
            if not str(out_path).startswith(str(base)):
                raise ValueError(f"Unsafe zip member rejected: {member.filename}")
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            extracted.append(out_path)
    if not extracted:
        raise ValueError("ZIP archive contains no supported CSV or Excel files.")
    return extracted


def read_tabular_file(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported tabular file type: {suffix}")


def parse_solar_datetime(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    dt_dayfirst = pd.to_datetime(s, format="%d-%m-%Y %H:%M", errors="coerce")
    mask = dt_dayfirst.isna()
    if mask.any():
        dt_iso = pd.to_datetime(s[mask], errors="coerce")
        dt_dayfirst = dt_dayfirst.where(~mask, dt_iso)
    return dt_dayfirst


def _classify_df(df: pd.DataFrame, filename: str) -> str:
    cols = {str(c).strip().upper() for c in df.columns}
    has_gen = any(c in cols for c in ("AC_POWER", "DC_POWER", "DAILY_YIELD", "TOTAL_YIELD"))
    has_wx = any(c in cols for c in ("IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"))
    if has_gen and has_wx:
        return "combined"
    if has_wx:
        return "weather"
    if has_gen:
        return "generation"
    lower = filename.lower()
    if "weather" in lower:
        return "weather"
    return "generation"


def inspect_tabular_bundle(
    tabular_paths: List[Path],
    dataset_name: str,
    source_label: str = "Manual Upload",
) -> Dict[str, Any]:
    if not tabular_paths:
        raise ValueError("No CSV or Excel files provided.")

    gen_frames: List[pd.DataFrame] = []
    wx_frames: List[pd.DataFrame] = []
    file_manifests: List[Dict[str, Any]] = []
    plant_labels = set()

    for path in tabular_paths:
        df = read_tabular_file(path)
        df.columns = [str(c).strip().upper() for c in df.columns]
        role = _classify_df(df, path.name)
        lower_name = path.name.lower()
        if "plant_1" in lower_name or "plant1" in lower_name:
            plant_labels.add("Plant 1")
        elif "plant_2" in lower_name or "plant2" in lower_name:
            plant_labels.add("Plant 2")

        if "PLANT_ID" in df.columns:
            for pid in df["PLANT_ID"].dropna().unique().tolist():
                pid_str = str(pid)
                if "4135001" in pid_str:
                    plant_labels.add("Plant 1")
                elif "4136001" in pid_str:
                    plant_labels.add("Plant 2")
                else:
                    plant_labels.add(pid_str)

        file_manifests.append({
            "filename": path.name,
            "role": role,
            "rows": int(len(df)),
            "columns": list(df.columns),
        })

        if role == "weather":
            wx_frames.append(df)
        elif role == "combined":
            gen_frames.append(df)
            wx_cols = [c for c in ("DATE_TIME", "PLANT_ID", "SOURCE_KEY", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION") if c in df.columns]
            if len(wx_cols) >= 4:
                wx_frames.append(df[wx_cols].copy())
        else:
            gen_frames.append(df)

    if not gen_frames:
        raise ValueError("Could not identify any generation data file containing AC_POWER or DC_POWER.")

    bundle_dir = tabular_paths[0].parent
    combined_gen = pd.concat(gen_frames, ignore_index=True)
    raw_file_path = bundle_dir / "combined_generation.csv"
    combined_gen.to_csv(raw_file_path, index=False)

    weather_file_path: Optional[Path] = None
    if wx_frames:
        combined_wx = pd.concat(wx_frames, ignore_index=True)
        weather_file_path = bundle_dir / "combined_weather.csv"
        combined_wx.to_csv(weather_file_path, index=False)

    dt_series = parse_solar_datetime(combined_gen["DATE_TIME"]) if "DATE_TIME" in combined_gen.columns else pd.Series(dtype="datetime64[ns]")
    valid_dt = dt_series.dropna()
    date_start = valid_dt.min().isoformat() if not valid_dt.empty else None
    date_end = valid_dt.max().isoformat() if not valid_dt.empty else None

    all_cols = list(combined_gen.columns)
    if wx_frames:
        for col in combined_wx.columns:
            if col not in all_cols:
                all_cols.append(col)

    missing_summary = {col: int(combined_gen[col].isna().sum()) for col in combined_gen.columns}
    if wx_frames:
        for col in combined_wx.columns:
            if col not in missing_summary:
                missing_summary[col] = int(combined_wx[col].isna().sum())

    return {
        "name": dataset_name,
        "source": source_label,
        "file_role": "combined" if weather_file_path else "generation_only",
        "plant_label": ", ".join(sorted(plant_labels)) if plant_labels else "Plant 1",
        "raw_file_path": str(raw_file_path),
        "weather_file_path": str(weather_file_path) if weather_file_path else None,
        "record_count": int(len(combined_gen)),
        "date_start": date_start,
        "date_end": date_end,
        "available_features": all_cols,
        "missing_summary": missing_summary,
        "file_manifests": file_manifests,
    }


def download_kaggle_dataset(dataset_slug: str = KAGGLE_DATASET_SLUG, custom_name: Optional[str] = None) -> Dict[str, Any]:
    if not is_kaggle_configured():
        raise PermissionError(
            "Kaggle API credentials are not configured on the server. Set KAGGLE_USERNAME and KAGGLE_KEY in server environment variables or upload CSV/ZIP files manually."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest_dir = RAW_DATA_DIR / f"kaggle_{ts_tag}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(dataset_slug, path=str(dest_dir), unzip=True)

    tabular_paths = [
        p for p in sorted(dest_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    ]
    if not tabular_paths:
        raise ValueError("Downloaded Kaggle archive contained no CSV or Excel files.")

    return inspect_tabular_bundle(
        tabular_paths,
        dataset_name=custom_name or f"Kaggle ({dataset_slug})",
        source_label="Kaggle API",
    )
