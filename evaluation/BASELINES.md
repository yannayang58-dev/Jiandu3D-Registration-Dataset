# Baseline parameters

| Configuration | Settings used for the comparative runs |
| --- | --- |
| Point-to-point ICP | Identity initialization, maximum correspondence distance 0.08, up to 50 iterations |
| GICP | Identity initialization, maximum correspondence distance 0.08, up to 50 iterations |
| FPFH preprocessing | Voxel size 0.03, normal radius 0.06 with up to 30 neighbours, feature radius 0.15 with up to 100 neighbours |
| FPFH+RANSAC | Mutual feature matches, four correspondences per sample, distance threshold 0.045, edge-length check 0.9, up to 40,000 iterations, confidence 0.999 |
| FGR | Same FPFH settings, maximum correspondence distance 0.045, remaining settings as in Open3D 0.19.0 |
| Learned models | AdamW, initial LR \(5 \times 10^{-5}\), cosine annealing to \(2.5 \times 10^{-6}\), weight decay \(10^{-4}\), maximum gradient norm 0.5, mixed precision disabled |
| 1,024-point checkpoints | Batch size 8, up to 120 epochs, 512-point cap per side for the Chamfer term |
| 2,048-point PRNet checkpoint | Batch size 4, up to 160 epochs, 1,024-point cap per side for the Chamfer term |
| Training data | Random point subsampling with seed 20260602 using the packed synthetic inputs. No additional rigid-pose augmentation in the archived loader |
| Training objective | Geodesic rotation, Smooth L1 translation and bidirectional trimmed Chamfer with weights 2/10/1. Chamfer retains 80% of the shortest distances in each direction. Auxiliary intermediate pose loss has weight 0.2 where available |
| Standalone benchmark reproducibility | Open3D 0.19.0 in one isolated process per traditional method, seed 0. Shared packed scanner inputs use seed 20260602 |

Distances for the comparative registration methods are in pair-normalized coordinates. The archival case study in Table 5 uses its own inference sampling and refinement settings, implemented in the accompanying case-study scripts. All final scores use the shared 2,048-point source set for each pair.
