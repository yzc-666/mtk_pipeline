from __future__ import annotations

import pandas as pd


def build_final_dataset(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    hole_col = cfg["columns"]["hole_id"]
    au_col = cfg["columns"]["assay_au"]
    lith_col = cfg["columns"]["lithology"]

    out = df.copy()
    keep_cols = [hole_col, "DepthFrom", "DepthTo", "mid_depth", "x", "y", "z", au_col, lith_col]
    keep_cols = [c for c in keep_cols if c in out.columns]
    out = out[keep_cols]

    if cfg["rules"].get("drop_missing_au", True) and au_col in out.columns:
        out = out[out[au_col].notna()].copy()

    if cfg["rules"].get("drop_invalid_intervals", True):
        if "DepthFrom" in out.columns and "DepthTo" in out.columns:
            out = out[(out["DepthFrom"] < out["DepthTo"]) & out["DepthFrom"].notna() & out["DepthTo"].notna()].copy()

    rename_map = {}
    if au_col in out.columns:
        rename_map[au_col] = "Au"
    if lith_col in out.columns:
        rename_map[lith_col] = "lithology"
    out = out.rename(columns=rename_map)

    ordered = [hole_col, "x", "y", "z", "Au", "lithology", "DepthFrom", "DepthTo", "mid_depth"]
    ordered = [c for c in ordered if c in out.columns]
    out = out[ordered].reset_index(drop=True)
    return out

