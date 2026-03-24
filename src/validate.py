from __future__ import annotations

from typing import Dict

import pandas as pd


def _count_invalid_intervals(df: pd.DataFrame, from_col: str, to_col: str) -> int:
    return int(((df[from_col].isna()) | (df[to_col].isna()) | (df[from_col] >= df[to_col])).sum())


def run_validations(tables: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    hole_col = cfg["columns"]["hole_id"]
    au_col = cfg["columns"]["assay_au"]

    collar = tables["collar"]
    survey = tables["survey"]
    assay = tables["assay"]
    lith = tables["lithology"]

    missing_hole = {}
    base_holes = set(collar[hole_col].dropna().unique())
    for name, df in [("survey", survey), ("assay", assay), ("lithology", lith)]:
        missing_hole[name] = int((~df[hole_col].isin(base_holes)).sum())

    invalid_assay_interval = _count_invalid_intervals(assay, "DepthFrom", "DepthTo")
    invalid_lith_interval = _count_invalid_intervals(lith, "DepthFrom", "DepthTo")

    survey_missing_depth = int(survey["DepthAt"].isna().sum())
    assay_missing_au = int(assay[au_col].isna().sum()) if au_col in assay.columns else -1

    summary = {
        "missing_hole_refs": missing_hole,
        "invalid_assay_intervals": invalid_assay_interval,
        "invalid_lithology_intervals": invalid_lith_interval,
        "survey_missing_depth": survey_missing_depth,
        "assay_missing_au": assay_missing_au,
    }
    return {"summary": summary}

