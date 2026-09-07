# Physics-informed field-conditioned graph learning for magnetostriction of polycrystals

## Abstract

Predicting the effective response of a polycrystal from its grain-scale microstructure is attractive as a surrogate for expensive phase-field simulations, but the evaluation of such surrogates is often confounded by overlap between microstructures and response conditions in the training and test sets. Here we develop a field-conditioned dual-attention graph neural network (FCDA-GAT) for effective magnetostriction and audit it under structure holdout, field holdout, simultaneous structure-and-field shift, and high-field extrapolation. The model represents a microstructure using grain nodes, crystallographic and volumetric edge descriptors, and two magnetic-field-conditioned attention stages. We add a node- and graph-level orientation-derived high-field magnetostriction proxy as a representation prior rather than as a replacement for the phase-field model. Under strict structure holdout, the proxy reduces the FCDA-GAT RMSE from 2.541 x 10^-4 to 2.115 x 10^-4, while a physics-informed GCN gives 2.092 x 10^-4. When a field level is withheld but the microstructures remain observed, FCDA-GAT reduces RMSE by 23-37% relative to the corresponding GCN across four held-out fields. In a stricter double-OOD extrapolation in which test microstructures are unseen and H=1000 lies above the training range H<=800, FCDA-GAT with the proxy achieves 1.227 x 10^-4 RMSE, compared with 1.312 x 10^-4 for the physics-informed GCN, and wins all five structure splits. A structure-clustered bootstrap interval nevertheless overlaps zero for this FCDA-GAT versus GCN difference, so the result is reported as a consistent numerical advantage rather than definitive statistical superiority. The proxy itself is decisive: removing it increases extrapolation RMSE by approximately 46%, with a bootstrap interval entirely below zero. These results establish a bounded surrogate-learning strategy in which orientation-derived physical descriptors provide the main cross-distribution inductive bias, while field-conditioned attention is most useful for response-condition transfer.

## Introduction

Polycrystalline properties emerge from the coupled effects of crystallographic orientation, grain size and the spatial arrangement of neighbouring grains. This multiscale dependence makes direct simulation expensive while creating an opportunity for data-driven surrogates that operate on microstructure representations. In the motivating dataset, effective magnetostriction of Terfenol-D polycrystals is obtained from phase-field simulations over 492 three-dimensional microstructures and multiple magnetic-field levels. The original graph-neural-network study established that a grain graph can predict effective magnetostriction with an error of approximately 10% and can provide grain-level attribution, but its point-level split allows observations from the same microstructure to occur in both training and test sets [1].

The central methodological issue is therefore not only interpolation accuracy. A useful surrogate must be tested under the shifts that occur when a new microstructure, a new loading condition, or both are presented. Recent polycrystal GNN studies have moved toward scalable grain-level prediction, anisotropic loading-direction transfer and physics-inspired graph representations [2-4]. These developments motivate a stricter question for magnetostriction: which information is responsible for transfer across microstructures and magnetic fields, and does field conditioning provide a benefit beyond a strong physics-informed non-attentional baseline?

We address this question with a field-conditioned dual-attention graph neural network. The local message-passing attention and the global grain-pooling attention both receive the magnetic field, allowing the model to change its effective grain interactions as the response condition changes. To stabilize extrapolation, we introduce an orientation-derived high-field magnetostriction proxy at both node and graph scales. The proxy is deliberately used as a representation prior: it supplies a physically interpretable response scale but does not attempt to reproduce finite-field phase-field dynamics.

The study is organized around an explicit distribution-shift matrix. We compare FCDA-GAT with a corrected paper GCN, a physics-informed GCN, and a permutation-invariant DeepSets control. We report strict structure holdout, field holdout on observed microstructures, simultaneous structure-and-field double OOD, and a genuine high-field extrapolation in which H=1000 is withheld and the training range ends at H=800. We further test whether exact grain adjacency is necessary using degree-preserving graph rewiring and distinguish predictive attention diagnostics from validated explanations.

## Results

### A reproducible graph representation and evaluation matrix

Each microstructure is represented as a graph whose nodes are non-placeholder grains. Node features use periodic sine/cosine encodings of DREAM.3D/Bunge ZXZ Euler angles and a logarithmic grain-volume feature. Directed edges use cubic-symmetry-reduced disorientation angle, absolute log-volume difference, normalized volume difference and degree difference. The orientation convention is DREAM.3D passive rotation, with `v_crystal = g v_sample` and directed relative orientation `Delta g = g_j g_i^T`. These definitions are fixed across all experiments.

The dataset contains 492 structures, 87,981 non-placeholder grains and four or five response points per structure. The production structure-holdout protocol splits microstructure IDs at 70/15/15, fits normalization only on training structures and repeats the split for five seeds. The point-level protocol matching the original paper is retained as a reproduction track rather than a generalization benchmark. Field holdout removes one field level while retaining structures; double OOD removes both a field level and all test structure IDs. For high-field extrapolation, H=1000 is held out and all training fields are at most 800.

### Physics-informed descriptors improve strict structure holdout

The high-field proxy is derived from the sample-field direction expressed in each crystal frame. For a passive orientation matrix g and field along sample x, `a=g[:,0]`; the node proxy is `3 lambda_111 (a1^2 a2^2 + a2^2 a3^2 + a3^2 a1^2)`, and the graph proxy is its volume-weighted mean. This descriptor is intentionally limited to a crystallographic high-field scale and is not treated as a finite-field constitutive law.

On strict structure holdout, base FCDA-GAT gives an RMSE of 2.541 x 10^-4. Adding the node and graph proxies reduces RMSE to 2.115 x 10^-4, a reduction of approximately 16.8%. The physics-informed GCN is slightly better at 2.092 x 10^-4, with overlapping seed variation. The proxy-only MLP reaches 2.837 x 10^-4, showing that the descriptor alone is insufficient and that a learned structural representation remains necessary. Node-only and graph-only variants are weaker than the combined representation. Dimensionless and material-scaled proxies are indistinguishable, indicating that the learned signal is primarily the orientation pattern rather than the absolute value of the material constant.

### Field-conditioned attention transfers across observed microstructures

To isolate response-condition transfer, we withhold one field level while retaining the microstructures in the training set. For held-out fields 300, 500, 600 and 800, FCDA-GAT with the physics proxy gives RMSE values of 7.01 x 10^-5, 7.03 x 10^-5, 7.40 x 10^-5 and 8.08 x 10^-5, respectively. The corresponding physics-informed GCN values are 9.16 x 10^-5, 9.73 x 10^-5, 1.18 x 10^-4 and 1.24 x 10^-4. FCDA-GAT wins 19 of 20 field-by-seed comparisons, with an aggregate paired mean difference of -3.37 x 10^-5. This result supports a bounded claim: conditioning local and global aggregation on the field is useful for interpolating response curves of observed microstructures.

### Double OOD separates field transfer from structure transfer

When both structure IDs and a field level are withheld, the FCDA advantage becomes much smaller. At H=300, FCDA-GAT and GCN+proxy give 3.165 x 10^-4 and 3.165 x 10^-4 RMSE, respectively. At H=800, they give 1.467 x 10^-4 and 1.457 x 10^-4. These results indicate that the strong field-holdout advantage does not automatically transfer to unseen microstructures. The physics proxy supplies a much stronger cross-structure signal than field conditioning alone.

This distinction is important for interpreting the model. Field-conditioned attention is not a universal replacement for a strong invariant representation. Instead, the two components address different aspects of the problem: the proxy provides orientation-derived inductive bias for structure transfer, whereas field conditioning helps the model adapt its aggregation to a changed response condition.

### High-field double-OOD extrapolation

We next withhold H=1000 while restricting the training range to H<=800, and simultaneously hold out the test structures. This is the strictest completed test in the study because the model must extrapolate beyond the observed field range on microstructures it has never seen. FCDA-GAT with the proxy achieves 1.227 x 10^-4 RMSE and 0.887 R2. The physics-informed GCN achieves 1.312 x 10^-4 RMSE and 0.873 R2. FCDA-GAT has lower RMSE in all five structure splits and a mean reduction of 6.5%. The structure-clustered bootstrap interval for the FCDA-GCN RMSE difference is [-2.14 x 10^-5, 3.49 x 10^-6], which slightly overlaps zero. We therefore interpret the result as a consistent numerical advantage, not as conclusive statistical superiority.

Removing the proxy increases FCDA-GAT RMSE to 2.274 x 10^-4 and reduces R2 to 0.588. The paired reduction is 1.047 x 10^-4, with a structure-clustered 95% bootstrap interval of [-1.244 x 10^-4, -8.624 x 10^-5]. Thus the strongest supported conclusion from the extrapolation experiment is the value of the physical representation prior, not an unconditional claim that attention is superior to GCN.

### Set and rewired-graph controls constrain the role of topology

DeepSets+proxy, which pools grain representations without using adjacency, reaches 1.247 x 10^-4 RMSE in high-field double OOD, close to FCDA-GAT. Degree-preserving rewiring changes the precise graph connectivity while preserving grain count, degree sequence and node features; the rewired FCDA model reaches 1.474 x 10^-4 compared with 1.467 x 10^-4 for the real graph in the H=800 double-OOD protocol. These controls do not support a claim that exact adjacency is essential for the macroscopic effective magnetostriction target. Rather, the dominant transferable information appears to be the distribution of orientation, volume and proxy descriptors, with local connectivity providing at most a modest increment under these tests.

### Ablations define the useful and unhelpful extensions

Several architectural extensions were evaluated but did not improve the main proxy model. Positive-rate integral output enforces monotonicity by construction but degrades strict-holdout accuracy. Canonical quaternion and symmetry-orbit edge descriptors do not improve the scalar edge baseline. Physics-guided attention, multi-field cross-attention, virtual-node variants and extra topology features are weaker or unstable across seeds. These negative results motivate the final design choice: retain the compact orientation-derived proxy and field-conditioned dual attention, and stop expanding the architecture without a new evidence-based hypothesis.

## Discussion

This audit produces three conclusions. First, the most reproducible source of improvement is a physics-informed representation prior. It reduces error under structure holdout and is decisive under simultaneous structure-and-high-field extrapolation. The proxy does not encode the full phase-field dynamics, but it provides a correct crystallographic scale for the high-field response and substantially reduces extrapolation failure.

Second, field-conditioned dual attention has a specific rather than universal role. Its advantage is strongest when the model must interpolate the response condition for microstructures already represented in the training set. Under unseen structure and unseen field, FCDA-GAT is competitive with, and in the strict high-field test numerically better than, the physics-informed GCN, but the current confidence interval does not support a categorical architecture claim. This boundary should be viewed as a result: response-condition transfer and structure transfer are separable sources of generalization.

Third, the set and rewiring controls temper the interpretation of the graph. For this effective macroscopic target, exact grain adjacency is not the dominant transferable signal in the completed experiments. This does not imply that adjacency is physically irrelevant in general; it means that its incremental value is small relative to orientation and volume statistics for this dataset, target quantity and field protocol.

The work also clarifies what is meant by interpretability. The implementation exports field-resolved grain and edge attention, but no intervention-based faithfulness test has yet been completed. Attention maps should therefore be reported as model diagnostics. They should not be described as causal grain importance without orientation interventions, gradient comparisons or perturbation curves.

The main limitations are the size and provenance of the available dataset, the synthetic phase-field origin of the labels, the single field direction and material parameterization, and the limited number of independent structure splits. The high-field bootstrap interval for FCDA versus GCN also shows that the current evidence is not sufficient for a universal superiority claim. Future work should add nested learning curves, grain-number OOD, field-direction transfer and intervention-based attention faithfulness, while preserving structure-level separation and train-only normalization.

## Conclusion

We established and audited a graph surrogate for polycrystal magnetostriction under explicit distribution shifts. The central advance is a bounded combination of orientation-derived physics descriptors and field-conditioned graph aggregation. The physics proxy is the dominant source of structure and high-field extrapolation robustness, reducing true high-field double-OOD RMSE by approximately 46%. Field-conditioned dual attention is especially effective for unseen-field interpolation on observed microstructures and gives a consistent numerical advantage in the strict high-field double-OOD experiment, although its superiority over a physics-informed GCN is not statistically decisive at the present sample size. Set and rewired-graph controls show that exact adjacency is not the primary transferable signal for the current macroscopic target. The resulting framework is therefore best understood as a physics-informed surrogate with condition-adaptive aggregation, not as a universally superior attention architecture or a replacement for phase-field simulation.

## Methods

### Data and target

The study uses the publicly described collection of 492 three-dimensional polycrystalline microstructures for Terfenol-D magnetostriction [1]. Each structure is supplied as `feature.txt`, `neighbor.txt` and `property.txt`. The six raw node columns are grain ID, three Euler angles, volume and stored degree; the adjacency matrix defines grain contact; `property.txt` contains magnetic field and effective magnetostriction. One isolated all-zero placeholder node is removed from the production physics representation. Response curves contain four or five field levels. No response values are modified.

### Orientation and edge descriptors

Euler angles are interpreted as DREAM.3D/Bunge ZXZ radians. The orientation matrix is passive, `v_crystal=g v_sample`. For edge i to j, the relative orientation is `Delta g=g_j g_i^T`. The disorientation angle is minimized over the 24 proper cubic rotations. The default edge vector is `[theta/pi, |Delta log V|, |Vi-Vj|/(Vi+Vj), |di-dj|]`. Optional quaternion features were evaluated as controls and not retained in the final model.

### Physics proxy

For field along sample x, the field direction in crystal coordinates is the first column of the passive orientation matrix. We calculate `lambda_sat,i = 3 lambda_111 (a1^2 a2^2 + a2^2 a3^2 + a3^2 a1^2)` with `lambda_111=1.64 x 10^-3`, and use the volume-weighted graph mean as a graph-level descriptor. A dimensionless proxy omitting the material scale is evaluated as a control. These features are concatenated with learned node and graph representations; they are not used as a hard output constraint.

### FCDA-GAT

The node encoder maps each node vector to a 32-dimensional hidden representation. Each of two residual edge-aware attention layers computes a head-wise score from source and target node states, edge embedding and a field embedding. The aggregated node state is then pooled with a second field-conditioned attention over grains. The graph representation and field embedding are passed to a scalar readout. The loss is curve-level MSE plus a soft monotonicity term of weight 0.05 in the default structure protocol. Positive-rate integral models are evaluated separately and are not part of the final model.

### Baselines and controls

The original paper GCN is reimplemented with the corrected message-passing formula and separately matched to the repository architecture. The physics-informed GCN uses the same node and graph proxy but removes edge features, field-conditioned local attention and field-conditioned pooling. DeepSets uses a volume-weighted sum of independently encoded grains and no adjacency. The rewired control applies degree-preserving double-edge swaps and recomputes edge descriptors. All models use the same splits, normalization scope and five seeds within each protocol.

### Evaluation and statistics

Metrics are physical-unit RMSE, MAE, R2 and MARE. Monotonic pair and curve violation rates are reported descriptively. Seed means use sample standard deviation. For the completed high-field extrapolation protocol, per-structure predictions are stored. Paired bootstrap resamples test structure IDs within each seed and averages the five seed-level RMSE differences; the reported interval is the 2.5th to 97.5th percentile of 20,000 bootstrap replicates.

### Reproducibility

Configurations, split manifests, normalization statistics, environments, histories, checkpoints and metrics are written under `outputs/`. The source code and protocols are maintained in the project repository. Before submission, the authors should archive the exact raw-data provenance, phase-field input files, software versions and a public repository commit.

## Data availability

The graph files and phase-field-derived response data used here are derived from the dataset associated with Dai et al. [1]. The final submission should provide a persistent repository accession for the exact processed data, split manifests and trained checkpoints. At present, this accession is not recorded in the project repository.

## Code availability

The project repository contains the data loader, geometry conventions, proxy construction, models, protocols, tests and Slurm scripts. The final submission should replace the local repository path with a public versioned repository URL and release the commit used for the manuscript.

## Author contributions, funding and competing interests

To be completed by the authors. These metadata are not present in the project files and must not be inferred.

## Tables

### Table 1 | Data, representation and evaluation protocols

| Component | Definition |
|---|---|
| Structures | 492 three-dimensional microstructures |
| Non-placeholder grains | 87,981 |
| Grain count per structure | 12-297 |
| Field levels | 100, 200, 300, 400, 500, 600, 800, 1000 |
| Orientation | DREAM.3D/Bunge ZXZ, radians, passive matrix |
| Crystal symmetry | cubic-high `m-3m` |
| Default node input | periodic Euler encoding, log volume |
| Default edge input | disorientation angle, volume and degree contrasts |
| Physics prior | node and volume-weighted graph high-field proxy |
| Main split | structure-level 70/15/15, train-only normalization, five seeds |
| Field holdout | one field withheld, structures observed |
| Double OOD | structure IDs and one field withheld |
| Extrapolation | H=1000 test, H<=800 training, unseen structures |

### Table 2 | Strict structure-holdout performance

| Model | RMSE | MAE | R2 | MARE |
|---|---:|---:|---:|---:|
| Paper-corrected GCN | 4.576e-4 +/- 3.764e-5 | 3.614e-4 +/- 2.997e-5 | -0.321 +/- 0.116 | 0.610 +/- 0.038 |
| GitHub GCN | 5.079e-4 +/- 1.947e-5 | 4.042e-4 +/- 1.688e-5 | -0.639 +/- 0.199 | 0.687 +/- 0.086 |
| Base FCDA-GAT | 2.541e-4 +/- 4.116e-5 | 1.880e-4 +/- 3.850e-5 | 0.591 +/- 0.096 | - |
| FCDA-GAT + node/graph proxy | 2.115e-4 +/- 1.405e-5 | 1.497e-4 +/- 1.193e-5 | 0.717 +/- 0.025 | 0.253 +/- 0.022 |
| GCN + node/graph proxy | 2.092e-4 +/- 1.711e-5 | 1.481e-4 +/- 1.410e-5 | 0.724 +/- 0.027 | 0.250 +/- 0.016 |

Values are mean +/- sample standard deviation across five structure split seeds. The paper-compatible point-level results are intentionally not included in this table because they use a different, leaky evaluation protocol.

### Table 3 | Field-holdout interpolation on observed microstructures

| Held-out field | FCDA-GAT + proxy RMSE | GCN + proxy RMSE | Relative FCDA reduction |
|---:|---:|---:|---:|
| 300 | 7.013e-5 +/- 9.784e-6 | 9.159e-5 +/- 9.210e-6 | 23.4% |
| 500 | 7.034e-5 +/- 9.736e-6 | 9.730e-5 +/- 1.615e-5 | 27.7% |
| 600 | 7.397e-5 +/- 1.777e-5 | 1.177e-4 +/- 3.153e-5 | 37.2% |
| 800 | 8.079e-5 +/- 8.070e-6 | 1.236e-4 +/- 2.804e-5 | 34.6% |

The four held-out fields lie within the available field range and are therefore interpolation tests. The aggregate paired comparison has 19 FCDA wins in 20 field-by-seed comparisons.

### Table 4 | Double OOD and high-field extrapolation

| Protocol | Model | RMSE | MAE | R2 | MARE |
|---|---|---:|---:|---:|---:|
| Double OOD, H=300 | FCDA + proxy | 3.165e-4 +/- 1.599e-5 | 2.789e-4 +/- 1.569e-5 | 0.186 +/- 0.123 | 0.335 +/- 0.030 |
| Double OOD, H=300 | GCN + proxy | 3.165e-4 +/- 2.927e-5 | 2.764e-4 +/- 3.001e-5 | 0.167 +/- 0.250 | 0.331 +/- 0.033 |
| Double OOD, H=800 | FCDA + proxy | 1.467e-4 +/- 1.383e-5 | 9.820e-5 +/- 1.167e-5 | 0.808 +/- 0.043 | 0.150 +/- 0.018 |
| Double OOD, H=800 | GCN + proxy | 1.457e-4 +/- 1.664e-5 | 9.232e-5 +/- 8.080e-6 | 0.810 +/- 0.049 | 0.141 +/- 0.014 |
| High-field double OOD, H=1000 | FCDA + proxy | 1.227e-4 +/- 4.067e-5 | 8.346e-5 +/- 1.312e-5 | 0.887 +/- 0.078 | 0.121 +/- 0.027 |
| High-field double OOD, H=1000 | GCN + proxy | 1.312e-4 +/- 3.728e-5 | 9.065e-5 +/- 1.947e-5 | 0.873 +/- 0.073 | 0.132 +/- 0.036 |

The H=1000 test is the only completed field extrapolation experiment. H=300 and H=800 are within-range field holdouts under the available field grid.

### Table 5 | High-field extrapolation controls

| Model | RMSE | MAE | R2 | MARE |
|---|---:|---:|---:|---:|
| FCDA + proxy | 1.227e-4 +/- 4.067e-5 | 8.346e-5 +/- 1.312e-5 | 0.887 +/- 0.078 | 0.121 +/- 0.027 |
| FCDA without proxy | 2.274e-4 +/- 1.078e-4 | 1.778e-4 +/- 9.997e-5 | 0.588 +/- 0.403 | 0.253 +/- 0.128 |
| DeepSets + proxy | 1.247e-4 +/- 4.024e-5 | 8.451e-5 +/- 1.568e-5 | 0.882 +/- 0.078 | 0.122 +/- 0.029 |
| FCDA + degree-preserving rewiring, H=800 double OOD | 1.474e-4 +/- 1.485e-5 | 9.766e-5 +/- 1.171e-5 | 0.806 +/- 0.043 | 0.149 +/- 0.019 |

The rewired-graph row uses the H=800 double-OOD protocol, not the H=1000 extrapolation protocol.

## Figure captions

### Figure 1 | Study design and distribution-shift matrix.

Schematic of the workflow from phase-field-derived microstructure files to grain graphs, orientation-derived proxy descriptors, field-conditioned graph encoding and effective magnetostriction prediction. The evaluation matrix separates structure holdout, field holdout on observed structures, double OOD and high-field extrapolation. No single split is used as a proxy for all generalization claims.

### Figure 2 | Geometry and physics-informed representation.

Definition of the passive DREAM.3D/Bunge orientation convention, cubic-symmetry-reduced directed relative orientation, default edge descriptors and the node/graph high-field magnetostriction proxy. The proxy is shown as a representation prior rather than as a finite-field replacement for the phase-field solver.

### Figure 3 | Strict structure-holdout comparison.

Test-set parity plots and error distributions for the corrected paper GCN, GitHub GCN, base FCDA-GAT, FCDA-GAT with node/graph proxy and physics-informed GCN across five structure split seeds. Report physical-unit RMSE, MAE, R2 and MARE; show seed means with sample-standard-deviation intervals.

### Figure 4 | Field-holdout interpolation.

Response curves and aggregate error by held-out field for FCDA-GAT+proxy and GCN+proxy. The test structures are observed during training; only the field level is withheld. Distinguish this within-range interpolation experiment from the high-field extrapolation in Fig. 5.

### Figure 5 | Double OOD and high-field extrapolation.

Performance under simultaneous structure and field shift, including the H=1000 test condition with training fields limited to H<=800. Show per-seed RMSE, structure-cluster bootstrap intervals for FCDA minus GCN, and the effect of removing the physics proxy. The figure should make clear that the proxy effect is statistically stronger than the FCDA-GCN difference.

### Figure 6 | Set and topology controls.

Comparison of FCDA-GAT, DeepSets and degree-preserving rewired graphs. The analysis tests whether the target is driven primarily by grain-set statistics and crystallographic descriptors or by exact adjacency. Attention maps, if shown, should be labelled as field-dependent diagnostics; intervention-based faithfulness is not established by the current experiments.

## References

1. Dai, M., Demirel, M. F., Liang, Y. & Hu, J.-M. Graph neural networks for an accurate and interpretable prediction of the properties of polycrystalline materials. *npj Computational Materials* **7**, 103 (2021). https://doi.org/10.1038/s41524-021-00574-w
2. Hestroffer, J. M., Charpagne, M.-A., Latypov, M. I. & Beyerlein, I. J. Graph neural networks for efficient learning of mechanical properties of polycrystals. *Computational Materials Science* **217**, 111894 (2023). https://doi.org/10.1016/j.commatsci.2022.111894
3. Hu, G. & Latypov, M. I. AnisoGNN: Graph neural networks generalizing to anisotropic properties of polycrystals. *Computational Materials Science* **243**, 113121 (2024). https://doi.org/10.1016/j.commatsci.2024.113121
4. Sim, G.-J., Lee, M.-G. & Latypov, M. I. FIP-GNN: Graph neural networks for scalable prediction of grain-level fatigue indicator parameters. arXiv:2406.08682 (2024). https://doi.org/10.48550/arXiv.2406.08682
5. Zaheer, M. et al. Deep Sets. In *Advances in Neural Information Processing Systems* **30**, 3391-3401 (2017). https://papers.nips.cc/paper/6931-deep-sets.pdf
6. Jain, S. & Wallace, B. C. Attention is not Explanation. In *Proceedings of NAACL-HLT*, 3543-3556 (2019). https://doi.org/10.18653/v1/N19-1357
7. Ying, R. et al. GNNExplainer: Generating explanations for graph neural networks. In *Advances in Neural Information Processing Systems* **32** (2019). https://arxiv.org/abs/1903.03894
