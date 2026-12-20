"""Validate the full benchmark and write combined statistics and example panels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_scanned import (CHECKPOINTS, EXPECTED_COUNT, THRESHOLDS, draw_case,
                              summarize, write_csv, write_json)


METHOD_LABELS = {**{key: val[0] for key, val in CHECKPOINTS.items()},
                 "fgr_icp": "FGR + ICP", "fpfh_ransac_icp": "FPFH + RANSAC + ICP"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def quantiles(values) -> dict:
    p25, median, p75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {"min": float(np.min(values)), "p25": float(p25), "median": float(median),
            "p75": float(p75), "max": float(np.max(values))}


def reference_diagnostics(audit: list[dict]) -> dict:
    valid = [row for row in audit if row["status"] == "ok"]
    rotations, translations = [], []
    for row in valid:
        matrix = np.array(row["recorded_reference_mm"])
        cosine = (np.trace(matrix[:3, :3]) - 1) / 2
        rotations.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        translations.append(np.linalg.norm(matrix[:3, 3]))
    key_forward = "reference_forward_face_nn_rmse_mm"
    key_reverse = "reference_reverse_face_nn_rmse_mm"
    invert_cases = [{"pair_id": row["pair_id"], key_forward: row[key_forward], key_reverse: row[key_reverse]}
                    for row in valid if row[key_forward] > row[key_reverse]]
    return {
        "valid_reference_records": len(valid),
        "raw_rotation_angle_deg": quantiles(rotations),
        "count_raw_angle_over_25deg": int(np.count_nonzero(np.array(rotations) > 25)),
        "fraction_raw_angle_over_25deg": float(np.mean(np.array(rotations) > 25)),
        "raw_translation_vector_norm_mm": quantiles(translations),
        "packed_pair_scale_mm": quantiles([row["normalization_scale"] for row in valid]),
        key_forward: quantiles([row[key_forward] for row in valid]),
        key_reverse: quantiles([row[key_reverse] for row in valid]),
        "inverse_fit_better_cases": invert_cases,
        "reference_policy": "Use the stored A-to-B orientation for all pairs. Inverse fits are diagnostic only.",
    }


def max_threshold_ratio(row: dict) -> float:
    return max(row[key] / threshold for key, threshold in THRESHOLDS.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-output", required=True, type=Path)
    args = parser.parse_args()
    output = args.benchmark_output.resolve()
    stored = {**load_json(output / "summary.json"), **load_json(output / "control_summary.json")}
    config = load_json(output / "run_config.json")
    data_root = Path(config["data_root"])
    audit = load_json(output / "input_audit.json")
    summaries, examples = [], []
    for method, archived_summary in stored.items():
        rows = load_json(output / f"{method}_predictions.json")
        if [row["pair_id"] for row in rows] != list(range(EXPECTED_COUNT)):
            raise ValueError(f"Missing, duplicate, or misordered pair record for {method}")
        valid = [row for row in rows if row["status"] == "ok"]
        for row in valid:
            if row["success"] != (max_threshold_ratio(row) <= 1):
                raise ValueError(f"Recall flag disagrees with the fixed thresholds for {method}, pair {row['pair_id']}")
        summary = summarize(rows)
        if summary != archived_summary:
            raise ValueError(f"Summary and per-pair results differ for {method}")
        fallbacks = [row["pair_id"] for row in valid if row.get("control_info", {}).get("fgr_error")]
        summaries.append({
            "method": METHOD_LABELS[method], **{k: summary[k] for k in (
                "total", "valid_predictions", "registration_successes", "registration_failures", "recall_percent")},
            **{f"mean_{key}": summary["mean"][key] for key in (*THRESHOLDS, "translation_mm", "pose_rmse_mm")},
            "fgr_identity_ICP_fallback_count": len(fallbacks), "fgr_identity_ICP_fallback_cases": ",".join(map(str, fallbacks)),
        })
        passed = sorted((row for row in valid if row["success"]), key=lambda row: row["pose_rmse_normalized"])
        failed = sorted((row for row in valid if not row["success"]), key=lambda row: row["pose_rmse_normalized"])
        selected = {}
        if passed:
            selected["success"] = passed[len(passed) // 2]
            selected["failure"] = failed[len(failed) // 2]
        elif failed:
            selected["nearest_miss"] = min(failed, key=max_threshold_ratio)
        for status, row in selected.items():
            metric = {key: row[key] for key in THRESHOLDS}
            filename = f"{method}_{status}_{row['pair_id']:03d}.png"
            label = "closest failed prediction" if status == "nearest_miss" else status
            draw_case(data_root, row, METHOD_LABELS[method], label, output / filename)
            examples.append({"method": method, "status": status, "pair_id": row["pair_id"], "filename": filename,
                             **metric, "maximum_threshold_ratio": max_threshold_ratio(row)})
    write_csv(output / "all_method_summary.csv", summaries, list(summaries[0]))
    write_json(output / "reference_diagnostics.json", reference_diagnostics(audit))
    write_json(output / "qualitative_cases.json", examples)
    print(f"Validated all {len(stored)} × {EXPECTED_COUNT} retained records and wrote {len(examples)} example panels.")


if __name__ == "__main__":
    main()
