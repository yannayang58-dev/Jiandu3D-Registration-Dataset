"""Pack the complete scanned test set in the archived evaluator's NPZ layout."""

import argparse
from pathlib import Path

import numpy as np

from evaluate_scanned import EXPECTED_COUNT, PACKED_POINTS, prepare_pair, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Destination fracture directory")
    parser.add_argument("--seed", type=int, default=20260602)
    args = parser.parse_args()

    folders = sorted((p for p in args.data_root.iterdir() if p.is_dir() and p.name.isdecimal()),
                     key=lambda p: int(p.name))
    if [int(folder.name) for folder in folders] != list(range(EXPECTED_COUNT)):
        raise ValueError(f"Expected all {EXPECTED_COUNT} scanned pairs.")
    pairs_dir = args.output / "test" / "scanned"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    entries = []
    for folder in folders:
        pair = prepare_pair(folder, rng)
        name = f"scanned_{int(folder.name):03d}"
        packed = pairs_dir / f"{name}.npz"
        transform = pair.reference.astype(np.float32)
        if pair.source.shape != (PACKED_POINTS, 3) or pair.target.shape != (PACKED_POINTS, 3):
            raise ValueError(f"Unexpected point count for {folder.name}")
        np.savez_compressed(
            packed, source=pair.source, target=pair.target, transform_gt=transform,
            R_gt=transform[:3, :3], t_gt=transform[:3, 3],
            norm_center=pair.center, norm_scale=np.array([pair.scale], dtype=np.float32),
            normalized=np.array([True]), category="scanned", sample_id=name, split="test",
            mode="fracture", pair_type="A_to_B",
        )
        entries.append({
            "relative_npz": packed.relative_to(args.output.parent).as_posix(),
            "sample_id": name, "pair_id": int(folder.name), "split": "test", "mode": "fracture",
            "category": "scanned", "pair_type": "A_to_B", "normalized": True,
            "source_path": pair.metadata["source_ply"], "target_path": pair.metadata["target_ply"],
            "gt_path": pair.metadata["reference_file"], "n_points": PACKED_POINTS,
        })
    write_json(args.output / "test_manifest.json", entries)
    print(f"Packed {len(entries)} scanned pairs in {args.output}", flush=True)


if __name__ == "__main__":
    main()
