# 3DJiandu registration code

3DJiandu provides a benchmark for aligning scanned wooden-proxy fragments and synthetic Jiandu-style fragments.

- [Benchmark evaluation](evaluation/README.md) covers scan preparation, traditional and learned baselines, archived-pose scoring on 2,048 fixed source points, and figure and diagnostic scripts.
- [Synthetic cutting example](generation/README.md) generates small pairs in the four fracture modes using a simplified geometric model.
- [Historical training](scripts/train_Jiandu.py) and [perturbation](scripts/add_perturbation.py) examples document the earlier workflow.

## Dataset

The [canonical and processed dataset](https://doi.org/10.5281/zenodo.20666764) contains assembled synthetic fragments and predefined registration splits. The [perturbed and scanned dataset](https://doi.org/10.5281/zenodo.20796878) contains perturbed synthetic point clouds and 108 released scan entries. Use the JSON manifests when selecting the processed splits.

The [evaluation instructions](evaluation/README.md) describe the separate benchmark outputs and model weights used for the archived runs.
