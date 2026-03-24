from __future__ import annotations

import numpy as np
import pandas as pd


def add_interval_mid_depth(df: pd.DataFrame, from_col: str, to_col: str) -> pd.DataFrame:
    out = df.copy()
    out["mid_depth"] = (out[from_col] + out[to_col]) / 2.0
    return out


def map_interval_mid_to_trace(
    interval_df: pd.DataFrame,
    trace_df: pd.DataFrame,
    hole_col: str = "HoleID",
    depth_col: str = "mid_depth",
) -> pd.DataFrame:
    """
    Map interval midpoint depth to nearest trace depth per hole.
    """
    result = []
    trace = trace_df.sort_values([hole_col, "depth"]).copy()
    for hole_id, g in interval_df.groupby(hole_col, sort=False):
        t = trace[trace[hole_col] == hole_id][["depth", "x", "y", "z"]]
        if t.empty:
            continue
        arr_depth = t["depth"].to_numpy()
        arr_x = t["x"].to_numpy()
        arr_y = t["y"].to_numpy()
        arr_z = t["z"].to_numpy()

        g2 = g.copy()
        q = g2[depth_col].to_numpy()
        idx = np.searchsorted(arr_depth, q, side="left")
        idx = np.clip(idx, 0, len(arr_depth) - 1)
        left_idx = np.clip(idx - 1, 0, len(arr_depth) - 1)
        choose_left = np.abs(arr_depth[left_idx] - q) < np.abs(arr_depth[idx] - q)
        final_idx = np.where(choose_left, left_idx, idx)

        g2["x"] = arr_x[final_idx]
        g2["y"] = arr_y[final_idx]
        g2["z"] = arr_z[final_idx]
        result.append(g2)

    if not result:
        return interval_df.iloc[0:0].copy()
    return pd.concat(result, ignore_index=True)


def map_lithology_midpoint(
    target_df: pd.DataFrame,
    lith_df: pd.DataFrame,
    hole_col: str = "HoleID",
    lith_col: str = "LithType",
) -> pd.DataFrame:
    """
    Assign lithology by checking whether target midpoint lies within lithology intervals.
    """
    out = target_df.copy()
    if "mid_depth" not in out.columns:
        out["mid_depth"] = (out["DepthFrom"] + out["DepthTo"]) / 2.0
    out[lith_col] = pd.NA

    for hole_id, g in out.groupby(hole_col, sort=False):
        l = lith_df[lith_df[hole_col] == hole_id]
        if l.empty:
            continue
        l = l.sort_values("DepthFrom")
        mids = g["mid_depth"].to_numpy()
        labels = []
        for md in mids:
            hit = l[(l["DepthFrom"] <= md) & (l["DepthTo"] > md)]
            labels.append(hit.iloc[0][lith_col] if not hit.empty else pd.NA)
        out.loc[g.index, lith_col] = labels
    return out

