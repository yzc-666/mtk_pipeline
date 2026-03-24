from __future__ import annotations

from typing import Dict

import pandas as pd


def build_qa_report(
    tables: Dict[str, pd.DataFrame],
    trace_df: pd.DataFrame,
    final_df: pd.DataFrame,
    validation_result: dict,
) -> dict:
    report = {
        "input_shapes": {k: {"rows": int(v.shape[0]), "cols": int(v.shape[1])} for k, v in tables.items()},
        "trace_shape": {"rows": int(trace_df.shape[0]), "cols": int(trace_df.shape[1])},
        "final_shape": {"rows": int(final_df.shape[0]), "cols": int(final_df.shape[1])},
        "validation": validation_result["summary"],
    }
    if "Au" in final_df.columns:
        report["final_au_stats"] = {
            "count": int(final_df["Au"].notna().sum()),
            "mean": float(final_df["Au"].mean()),
            "min": float(final_df["Au"].min()),
            "max": float(final_df["Au"].max()),
        }
    if "lithology" in final_df.columns:
        report["final_lithology_top10"] = final_df["lithology"].value_counts(dropna=False).head(10).to_dict()
    return report

