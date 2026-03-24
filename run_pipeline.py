from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.interval_map import add_interval_mid_depth, map_interval_mid_to_trace, map_lithology_midpoint
from src.io import ensure_parent_dir, load_config, load_tables, normalize_tables, write_csv
from src.merge import build_final_dataset
from src.qa_report import build_qa_report
from src.survey import build_all_traces
from src.validate import run_validations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mt Kare: build (x, y, z, Au, lithology) dataset.")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.yaml"),
        help="Path to config YAML.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    tables = load_tables(cfg)
    tables = normalize_tables(tables, cfg)

    validation_result = run_validations(tables, cfg)
    print("[validate] done:", validation_result["summary"])

    trace_df = build_all_traces(
        collar_df=tables["collar"],
        survey_df=tables["survey"],
        step=float(cfg["processing"]["trace_step_m"]),
    )
    print(f"[trace] generated {len(trace_df):,} trace points")

    assay_df = add_interval_mid_depth(tables["assay"], from_col="DepthFrom", to_col="DepthTo")
    assay_xyz = map_interval_mid_to_trace(
        interval_df=assay_df,
        trace_df=trace_df,
        hole_col=cfg["columns"]["hole_id"],
        depth_col="mid_depth",
    )
    print(f"[assay->xyz] mapped {len(assay_xyz):,} intervals")

    lith_df = tables["lithology"]
    with_lith = map_lithology_midpoint(
        target_df=assay_xyz,
        lith_df=lith_df,
        hole_col=cfg["columns"]["hole_id"],
        lith_col=cfg["columns"]["lithology"],
    )
    print("[lithology] assigned lithology by midpoint interval lookup")

    final_df = build_final_dataset(with_lith, cfg)
    output_csv = cfg["output"]["final_csv"]
    ensure_parent_dir(output_csv)
    write_csv(final_df, output_csv)
    print(f"[output] final csv -> {output_csv}")

    qa_report = build_qa_report(
        tables=tables,
        trace_df=trace_df,
        final_df=final_df,
        validation_result=validation_result,
    )
    qa_json = cfg["output"]["qa_json"]
    ensure_parent_dir(qa_json)
    Path(qa_json).write_text(json.dumps(qa_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] qa json -> {qa_json}")

    print("[done] pipeline finished")


if __name__ == "__main__":
    main()

