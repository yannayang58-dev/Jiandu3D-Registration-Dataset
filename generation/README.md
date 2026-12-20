# Synthetic cutting example

`generate_example.py` creates an intact curved strip and divides it into two fragments. The four modes illustrate a crosswise cut (`transverse`), an inclined crosswise cut (`oblique`), a split along the strip (`longitudinal`), and a cut whose top and bottom contours differ (`mixed`). The example uses explicit geometric surfaces in place of the full dataset-generation pipeline. It omits the bond-damage and fibre-guidance modules, environmental degradation, lettering, and registration perturbations.

Use Python 3.10 or newer with NumPy installed.

```sh
python generation/generate_example.py --mode transverse --seed 42 --chip --output demo/transverse
python generation/generate_example.py --mode oblique --seed 42 --output demo/oblique
python generation/generate_example.py --mode longitudinal --seed 42 --output demo/longitudinal
python generation/generate_example.py --mode mixed --seed 42 --output demo/mixed
```

`--chip` opens a localized gap near one end of a transverse or oblique cut. `--spacing` sets the nominal spacing in millimetres and defaults to 0.6. The seed controls the cut and the two samples of its opposing faces.

The script writes five ASCII PLY files in the selected directory. `intact.ply` is the starting strip. Each `fragment_A.ply` or `fragment_B.ply` contains the retained exterior and its new cut face. The `fracture_A.ply` and `fracture_B.ply` files contain just those cut faces. The `fracture` vertex property is 1 for a cut-face point and 0 for an exterior point. All files use millimetres and share the assembled coordinate frame.
