from __future__ import annotations

import math
from typing import List

import numpy as np
import pandas as pd


def _deg2rad(v: float) -> float:
    return math.radians(float(v))


def _deltas_min_curve(md1: float, dip1: float, az1: float, md2: float, dip2: float, az2: float) -> tuple[float, float, float]:
    """
    Return delta East, delta North, delta Vertical (positive up) between two stations.
    """
    dmd = md2 - md1
    if dmd <= 0:
        return 0.0, 0.0, 0.0

    i1 = _deg2rad(90.0 - abs(dip1))
    i2 = _deg2rad(90.0 - abs(dip2))
    a1 = _deg2rad(az1)
    a2 = _deg2rad(az2)

    cos_dl = math.cos(i1) * math.cos(i2) + math.sin(i1) * math.sin(i2) * math.cos(a2 - a1)
    cos_dl = max(-1.0, min(1.0, cos_dl))
    dogleg = math.acos(cos_dl)

    rf = 1.0 if dogleg == 0 else (2.0 / dogleg) * math.tan(dogleg / 2.0)

    n = 0.5 * dmd * (math.sin(i1) * math.cos(a1) + math.sin(i2) * math.cos(a2)) * rf
    e = 0.5 * dmd * (math.sin(i1) * math.sin(a1) + math.sin(i2) * math.sin(a2)) * rf
    v = 0.5 * dmd * (math.cos(i1) + math.cos(i2)) * rf

    # Dip negative means downward in drilling convention; convert to Z down by sign inversion below.
    if dip1 < 0 and dip2 < 0:
        v = -abs(v)
    return e, n, v


def _interp_station(md: float, s1: pd.Series, s2: pd.Series) -> tuple[float, float]:
    t = 0.0 if s2["DepthAt"] == s1["DepthAt"] else (md - s1["DepthAt"]) / (s2["DepthAt"] - s1["DepthAt"])
    dip = float(s1["Dip"] + t * (s2["Dip"] - s1["Dip"]))
    az = float(s1["AzimUTM"] + t * (s2["AzimUTM"] - s1["AzimUTM"]))
    return dip, az


def _build_trace_for_hole(hole_id: str, collar_row: pd.Series, survey_hole: pd.DataFrame, step: float) -> pd.DataFrame:
    survey_hole = survey_hole.dropna(subset=["DepthAt", "Dip", "AzimUTM"]).copy()
    survey_hole = survey_hole.sort_values("DepthAt")

    if survey_hole.empty:
        return pd.DataFrame(columns=["HoleID", "depth", "x", "y", "z"])

    if float(survey_hole.iloc[0]["DepthAt"]) > 0:
        survey_hole = pd.concat(
            [
                pd.DataFrame(
                    [
                        {
                            "HoleID": hole_id,
                            "DepthAt": 0.0,
                            "Dip": collar_row["Dip"],
                            "AzimUTM": collar_row["AzimUTM"],
                        }
                    ]
                ),
                survey_hole,
            ],
            ignore_index=True,
        )

    e0 = float(collar_row["EastUTM"])
    n0 = float(collar_row["NorthUTM"])
    z0 = float(collar_row["RLUTM"])
    max_depth = float(max(survey_hole["DepthAt"].max(), collar_row.get("EOHDepth", survey_hole["DepthAt"].max())))
    if not np.isfinite(max_depth) or max_depth <= 0:
        max_depth = float(survey_hole["DepthAt"].max())

    sample_depths = np.arange(0.0, max_depth + step, step)
    stations = survey_hole.reset_index(drop=True)

    cur_e, cur_n, cur_z = e0, n0, z0
    out: List[dict] = [{"HoleID": hole_id, "depth": 0.0, "x": cur_e, "y": cur_n, "z": cur_z}]
    prev_md = 0.0
    prev_dip = float(stations.iloc[0]["Dip"])
    prev_az = float(stations.iloc[0]["AzimUTM"])

    for md in sample_depths[1:]:
        idx = stations["DepthAt"].searchsorted(md, side="right") - 1
        idx = max(0, min(idx, len(stations) - 1))
        if idx >= len(stations) - 1:
            cur_dip = float(stations.iloc[-1]["Dip"])
            cur_az = float(stations.iloc[-1]["AzimUTM"])
        else:
            s1 = stations.iloc[idx]
            s2 = stations.iloc[idx + 1]
            cur_dip, cur_az = _interp_station(md, s1, s2)

        de, dn, dz = _deltas_min_curve(prev_md, prev_dip, prev_az, float(md), cur_dip, cur_az)
        cur_e += de
        cur_n += dn
        cur_z += dz
        out.append({"HoleID": hole_id, "depth": float(md), "x": cur_e, "y": cur_n, "z": cur_z})

        prev_md, prev_dip, prev_az = float(md), cur_dip, cur_az

    return pd.DataFrame(out)


def build_all_traces(collar_df: pd.DataFrame, survey_df: pd.DataFrame, step: float = 1.0) -> pd.DataFrame:
    need_cols_collar = ["HoleID", "EastUTM", "NorthUTM", "RLUTM", "AzimUTM", "Dip"]
    need_cols_survey = ["HoleID", "DepthAt", "Dip", "AzimUTM"]

    collar = collar_df.dropna(subset=need_cols_collar).copy()
    survey = survey_df.dropna(subset=need_cols_survey).copy()

    traces = []
    for hole_id, c_rows in collar.groupby("HoleID", sort=False):
        collar_row = c_rows.iloc[0]
        s_rows = survey[survey["HoleID"] == hole_id]
        if s_rows.empty:
            s_rows = pd.DataFrame(
                [{"HoleID": hole_id, "DepthAt": 0.0, "Dip": collar_row["Dip"], "AzimUTM": collar_row["AzimUTM"]}]
            )
        traces.append(_build_trace_for_hole(hole_id, collar_row, s_rows, step=step))

    if not traces:
        return pd.DataFrame(columns=["HoleID", "depth", "x", "y", "z"])
    return pd.concat(traces, ignore_index=True)

