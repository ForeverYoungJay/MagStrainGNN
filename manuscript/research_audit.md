# Research audit: FCDA-GAT for polycrystal magnetostriction

## Audit scope

This audit covers the repository at the time of writing (21 August 2026), the raw dataset under `data/`, all completed `test_metrics.json` files, the completed field-holdout and double-OOD protocols, and the completed true high-field extrapolation protocol. The audit distinguishes exploratory runs, fair baselines, and results that can support a manuscript-level claim.

## Dataset and protocol facts

- 492 microstructures are available; each has a grain graph and a 4- or 5-point effective magnetostriction curve.
- The raw files contain one isolated all-zero placeholder node per structure; the production physics representation removes it.
- There are 87,981 non-placeholder grains, with 12-297 grains per structure.
- Field levels are 100, 200, 300, 400, 500, 600, 800 and 1000.
- The strict structure protocol uses structure-level 70/15/15 splits, train-only normalization, all non-negative response points, and five split seeds.
- The original-paper-compatible protocol uses point-level K-fold splitting and all-data normalization. It is retained only as a reproduction track and is not evidence of structure-level generalization.
- Field holdout leaves a field level out while retaining the same structures. It tests field interpolation on observed microstructures.
- Double OOD leaves both structure IDs and a field level out. It tests simultaneous structure and field shift.
- The extrapolation protocol leaves `H=1000` out and uses at most `H=800` for training, so it is a genuine high-field extrapolation experiment.

## Fixed representation and physical convention

The manuscript should state the convention explicitly: DREAM.3D/Bunge `(phi1, Phi, phi2)` ZXZ, radians, cubic-high `m-3m`, and DREAM.3D passive orientation matrices satisfying `v_crystal = g @ v_sample`. For directed edge `i -> j`, `Delta g = g_j @ g_i.T`; cubic disorientation is reduced over 24 proper cubic rotations.

The physics proxy is a high-field orientation-derived descriptor, not a replacement for the phase-field solver. With `H || sample x`, `a_i = g_i[:,0]` and

`lambda_sat,i = 3 lambda_111 (a1^2 a2^2 + a2^2 a3^2 + a3^2 a1^2)`.

The graph proxy is the volume-weighted mean of the node proxy. The material-scale value uses `lambda_111 = 1.64e-3`; a dimensionless version gives indistinguishable results, showing that the orientation pattern rather than the absolute scale is being learned.

## Evidence hierarchy

### Primary claims supported by completed experiments

1. A physics-informed representation substantially improves strict structure-holdout prediction relative to both the original paper GCN implementation and the base FCDA-GAT.
2. Physics proxy descriptors are the dominant source of improvement in true high-field double-OOD extrapolation.
3. Field-conditioned dual attention has a large advantage over GCN when the field level is unseen but the microstructure has been observed.
4. In true high-field double-OOD extrapolation, FCDA+proxy has the lowest mean RMSE and wins all five structure splits, but the cluster-bootstrap CI for its difference from GCN slightly overlaps zero.

### Claims supported only with qualification

1. FCDA+proxy is not clearly superior to GCN+proxy on IID structure holdout; GCN+proxy is numerically slightly better.
2. DeepSets and degree-preserving rewiring show that exact adjacency is not a dominant information source for this effective macroscopic target under the tested OOD conditions.
3. Attention can be exported and visualized, but attention faithfulness has not yet been tested by intervention. The manuscript therefore calls attention outputs `field-dependent diagnostics`, not causal physical explanations.

### Claims that should not be made

- Do not claim universal superiority of attention over GCN.
- Do not call the 800-field experiment extrapolation; 800 lies inside the available field range. It is field holdout/interpolation.
- Do not claim that the proxy reconstructs the phase-field equations or full finite-field magnetization dynamics.
- Do not claim that canonical quaternion edges improve performance; they did not.
- Do not claim exact grain adjacency is necessary; the rewiring and DeepSets controls do not support that claim.
- Do not use the point-level K-fold scores as the main generalization result because the same microstructures occur across train and test points and normalization uses all data.

## Main numerical results

All values below are mean +/- sample standard deviation over five seeds. RMSE, MAE and MARE are in physical magnetostriction units; MARE is dimensionless.

| Protocol / model | RMSE | MAE | R2 | MARE |
|---|---:|---:|---:|---:|
| Strict structure holdout, paper-corrected GCN | 4.576e-4 +/- 3.764e-5 | 3.614e-4 +/- 2.997e-5 | -0.321 +/- 0.116 | 0.610 +/- 0.038 |
| Strict structure holdout, GitHub GCN | 5.079e-4 +/- 1.947e-5 | 4.042e-4 +/- 1.688e-5 | -0.639 +/- 0.199 | 0.687 +/- 0.086 |
| Strict structure holdout, base FCDA | 2.541e-4 +/- 4.116e-5 | 1.880e-4 +/- 3.850e-5 | 0.591 +/- 0.096 | - |
| Strict structure holdout, FCDA+node/graph proxy | 2.115e-4 +/- 1.405e-5 | 1.497e-4 +/- 1.193e-5 | 0.717 +/- 0.025 | 0.253 +/- 0.022 |
| Strict structure holdout, GCN+node/graph proxy | 2.092e-4 +/- 1.711e-5 | 1.481e-4 +/- 1.410e-5 | 0.724 +/- 0.027 | 0.250 +/- 0.016 |
| High-field double OOD, FCDA+proxy, H=1000 | 1.227e-4 +/- 4.067e-5 | 8.346e-5 +/- 1.312e-5 | 0.887 +/- 0.078 | 0.121 +/- 0.027 |
| High-field double OOD, GCN+proxy, H=1000 | 1.312e-4 +/- 3.728e-5 | 9.065e-5 +/- 1.947e-5 | 0.873 +/- 0.073 | 0.132 +/- 0.036 |
| High-field double OOD, FCDA without proxy, H=1000 | 2.274e-4 +/- 1.078e-4 | 1.778e-4 +/- 9.997e-5 | 0.588 +/- 0.403 | 0.253 +/- 0.128 |
| High-field double OOD, DeepSets+proxy, H=1000 | 1.247e-4 +/- 4.024e-5 | 8.451e-5 +/- 1.568e-5 | 0.882 +/- 0.078 | 0.122 +/- 0.029 |

## OOD interpretation

Field holdout on observed microstructures gives FCDA+proxy RMSE values of 7.01e-5, 7.03e-5, 7.40e-5 and 8.08e-5 for held-out fields 300, 500, 600 and 800, respectively. The corresponding GCN+proxy values are 9.16e-5, 9.73e-5, 1.18e-4 and 1.24e-4. Across 20 field-by-seed comparisons, FCDA wins 19.

By contrast, double OOD at 300 gives 3.165e-4 for FCDA and 3.165e-4 for GCN; at 800 it gives 1.467e-4 for FCDA and 1.457e-4 for GCN. These are not statistically distinguishable. At 1000, which is outside the training field range, FCDA averages 1.227e-4 versus 1.312e-4 for GCN and wins all five seeds. Structure-cluster bootstrap for FCDA minus GCN gives a 95% CI of [-2.14e-5, 3.49e-6], so the manuscript must describe this as a consistent numerical improvement rather than definitive statistical superiority.

## Negative and limiting evidence

- Positive-rate integral parameterization enforces zero monotonic violations but increases strict-holdout RMSE to approximately 3.28e-4.
- Quaternion edge variants do not improve over the scalar edge representation; canonical quaternion edges are approximately 2.49e-4 without proxy and 2.21e-4 with proxy.
- PGADA and multi-field cross-attention do not exceed the simpler proxy representation.
- Proxy-only MLP has RMSE approximately 2.84e-4 on strict structure holdout, so the proxy is not sufficient without a learned structural model.
- The rewired-graph high-field double-OOD control is 1.474e-4 versus 1.467e-4 for the real graph, indicating a small topology contribution under this target and protocol.

## Reproducibility audit

The code records configuration, normalization, split manifest, environment, history, checkpoint and test metrics. The newly completed extrapolation runs also record per-structure predictions. The project tests cover geometry, cubic symmetry, proxy construction, protocol resolution, double-OOD splitting, rewiring and model forward/backward passes.

Remaining gaps before submission:

1. Attention faithfulness by orientation intervention has not been run.
2. Grain-number OOD and a nested learning curve have not been run.
3. Historical runs do not all contain per-structure predictions, so cluster bootstrap is available only for the new extrapolation protocol.
4. The source phase-field data and original authors' full simulation provenance should be cited and archived alongside the code before publication.
5. The author list, affiliations, funding and data repository accession are not present in the repository and must be filled by the authors.

## Decision

The project is ready for a manuscript centered on physics-informed representation and distribution-shift evaluation. It is not ready to claim a universally superior graph architecture or attention-based physical explanation. The strongest story is: a compact orientation-derived proxy improves structure and field extrapolation; field-conditioned attention is especially useful for interpolation on observed structures and shows a consistent, though not yet statistically decisive, advantage in true high-field double-OOD extrapolation.
