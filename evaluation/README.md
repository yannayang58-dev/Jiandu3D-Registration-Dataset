# Reproduce the registration benchmark

Use the processed fracture-surface archive from [Zenodo record 20666764](https://doi.org/10.5281/zenodo.20666764) and the extracted `scan_real_0.zip` from [Zenodo record 20796878](https://doi.org/10.5281/zenodo.20796878). Keep the official JSON manifests with the processed files.

The saved-poses workflow also needs `3DJiandu-benchmark-artifacts.zip` from the authors' benchmark supplement. Extract it to `out/artifacts` so the saved poses are under `out/artifacts/archived_predictions`. To run the learned baselines again, extract the five frozen weights in `3DJiandu-checkpoints.zip` to `checkpoints`. These bundles are separate from the source code.

## Score the saved poses

Install Python 3.10 or newer with NumPy, SciPy, and PyTorch to pack the scans. Run commands from the repository root. The scoring step itself requires only NumPy.

```sh
python evaluation/prepare_archived_scanned.py --data-root data/scan_real_0 --output out/scans/fracture --seed 20260602
python evaluation/rescore_fixed_points.py --synthetic-input data/Jiandu_ModelNetStyle/fracture --scanned-input out/scans/fracture --scanned-references data/scan_real_0 --benchmark out/artifacts/archived_predictions --output out/scores
```

The scorer accepts the processed tar archive in place of the extracted synthetic directory. It reports rotation error in degrees, normalized translation error, normalized pose RMSE and registration recall. Success requires RE at most 5 degrees, TE at most 0.05 and pose RMSE at most 0.05. Pose RMSE uses the same 2,048 stored source points for every method. The recall denominator includes attempts that return no pose. The scorer writes aggregate and per-pair results for the archived scanned benchmark and the separate synthetic re-evaluation. The output folders named table3 and table4 record that re-evaluation. Tables 3–5 in the manuscript retain the original synthetic reports.

## Recreate the predictions

The learned runs used PyTorch 2.6.0, with CUDA 11.8 for the synthetic benchmark and CPU for the scanned benchmark. The traditional runs used Open3D 0.19.0. The scripts also require NumPy, SciPy and tqdm. See [baseline parameters](BASELINES.md).

```sh
python evaluation/evaluate_synthetic_npz.py --data-root data/Jiandu_ModelNetStyle/fracture --checkpoint-root checkpoints --output out/predictions/full_published_synthetic --expected-count 1835 --device cuda
python evaluation/run_traditional.py data/Jiandu_ModelNetStyle/fracture out/predictions/synthetic_traditional
python evaluation/evaluate_archived_scanned_learned.py --data-root out/scans/fracture --checkpoint-root checkpoints --output out/predictions/archived_protocol_108/learned --device cpu
python evaluation/run_traditional.py out/scans/fracture out/predictions/archived_protocol_108/traditional
```

For the separate synthetic refinement re-evaluation, run the refinement script with each of `dcp`, `prnet`, `rpmnet` and `rienet`, replacing both occurrences of `dcp` in the example. The separate selected-case replay scores each pose on all 2,048 source points.

```sh
python evaluation/synthetic_icp/run_refinement.py --data-root data/Jiandu_ModelNetStyle/fracture --predictions out/predictions/full_published_synthetic/dcp_predictions.json --method dcp --output out/predictions/synthetic_icp
python evaluation/evaluate_selected_synthetic.py --dataset data/Jiandu_ModelNetStyle/fracture --checkpoints checkpoints --output out/predictions/selected_synthetic_results.csv
```

Run the saved-poses scoring command with `--benchmark out/predictions` to score these outputs under the current protocol. The training example in `scripts/train_Jiandu.py` documents an earlier, separate protocol.

## Figures and diagnostics

The morphology script retains its historical filename, plot_figure9.py. Figure 8 in the revised manuscript uses that comparison. The script takes the extracted scanned dataset, the selected synthetic descriptor CSV and the archived feature extractor. The extractor writes the descriptor columns from the fracture clouds. Use the synthetic sample selection documented in the manuscript when preparing the synthetic CSV.

The archived scanned-alignment plotter creates the earlier measured cases used in Figure 10. The following commands assume the official scanned archive is extracted and the saved-pose bundle has the directory layout shown above.

```sh
python evaluation/plot_figure9.py --comparison-script evaluation/archived_code/compare_fracture_realism_nested.py --scanned-root data/scan_real_0 --synthetic-features out/synthetic_descriptors.csv --output out/figure8.png
python evaluation/plot_archived_scanned_registration.py --raw data/scan_real_0 --archive out/artifacts/archived_predictions/archived_protocol_108 --learned out/artifacts/archived_predictions/archived_protocol_108/learned --output out/figure10.png
```

The plotting and descriptor utilities use matplotlib, pandas, Pillow and scikit-learn as well as the numerical dependencies listed above. Run individual scripts with --help for their input and output options.

## Exploratory code

This directory also includes the later geometry-initialized, triangle-distance, body-guided and wide-pose fine-tuning experiments, plus code for auditing the scanned references and summarizing earlier comparisons. These scripts document development experiments separate from the archived fixed-point baseline. The scored archived figures and summary outputs are distributed separately.
