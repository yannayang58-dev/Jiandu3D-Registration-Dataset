"""Replay and summarize the archived standalone traditional methods."""

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys


METHODS = ("icp", "gicp", "fpfh_ransac", "fgr")
METRICS = ("R_error", "t_error", "rmse")
THRESHOLDS = (5.0, 0.05, 0.05)


def summarize(details_path, method):
    with details_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    scores = []
    for row in rows:
        if row["ok"].lower() in {"true", "1"}:
            values = tuple(float(row[field]) for field in METRICS)
            if all(math.isfinite(value) for value in values):
                scores.append(values)
    successes = sum(
        all(value <= limit for value, limit in zip(values, THRESHOLDS, strict=True))
        for values in scores
    )
    return {
        "method": method,
        "attempts": len(rows),
        "finite_poses": len(scores),
        "successes": successes,
        "recall_percent": 100 * successes / len(rows),
        **{
            field: mean(values[index] for values in scores) if scores else ""
            for index, field in enumerate(METRICS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    script = Path(__file__).resolve().parent / "synthetic_traditional/eval_Jiandu_traditional_npz.py"
    bootstrap = (
        "import runpy, sys, open3d; "
        "open3d.utility.random.seed(0); "
        "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    records = []
    for method in METHODS:
        destination = args.output / method
        subprocess.run(
            [
                sys.executable, "-c", bootstrap, str(script), "--data_root", str(args.data_root),
                "--out_dir", str(destination), "--split", "test", "--methods", method,
            ],
            env=environment,
            check=True,
        )
        records.append(summarize(destination / f"test_{method}_details.csv", method))
    with (args.output / "summary_all_attempts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
