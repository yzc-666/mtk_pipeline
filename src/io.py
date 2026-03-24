from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_parent_dir(file_path: str) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def load_tables(cfg: dict) -> Dict[str, pd.DataFrame]:
    paths = cfg["paths"]
    return {
        "collar": _read_csv_robust(paths["collar"]),
        "survey": _read_csv_robust(paths["survey"]),
        "assay": _read_csv_robust(paths["assay"]),
        "lithology": _read_csv_robust(paths["lithology"]),
    }


def _read_csv_robust(path: str) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    # Last attempt without explicit encoding for unusual files.
    return pd.read_csv(path, low_memory=False)


def _to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def normalize_tables(tables: Dict[str, pd.DataFrame], cfg: dict) -> Dict[str, pd.DataFrame]:
    hole_col = cfg["columns"]["hole_id"]
    au_col = cfg["columns"]["assay_au"]
    lith_col = cfg["columns"]["lithology"]

    collar = tables["collar"].copy()
    survey = tables["survey"].copy()
    assay = tables["assay"].copy()
    lith = tables["lithology"].copy()

    for df in (collar, survey, assay, lith):
        if hole_col in df.columns:
            df[hole_col] = df[hole_col].astype(str).str.strip()

    collar = _to_numeric(collar, ["EastUTM", "NorthUTM", "RLUTM", "AzimUTM", "Dip", "EOHDepth"])
    survey = _to_numeric(survey, ["DepthAt", "Dip", "AzimUTM"])
    assay = _to_numeric(assay, ["DepthFrom", "DepthTo", au_col])
    lith = _to_numeric(lith, ["DepthFrom", "DepthTo"])

    if lith_col in lith.columns:
        lith[lith_col] = lith[lith_col].astype(str).str.strip()

    tables_out: Dict[str, pd.DataFrame] = {
        "collar": collar,
        "survey": survey,
        "assay": assay,
        "lithology": lith,
    }
    return tables_out


def write_csv(df: pd.DataFrame, output_path: str) -> None:
    df.to_csv(output_path, index=False)

