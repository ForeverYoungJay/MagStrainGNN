# MagStrainGNN

**Predicting magnetostriction in Terfenol-D polycrystals from grain orientations, grain contacts and the applied magnetic field.**

FCDA-GAT uses the field to weight messages between neighbouring grains and to pool grains into a single prediction. An optional physics proxy estimates each grain’s high-field response from its crystal orientation. Its volume-weighted average gives the model a reference scale for the whole polycrystal.

![FCDA-GAT converts a polycrystal into a grain graph, conditions two attention stages on the magnetic field and evaluates transfer to new structures and fields.](manuscript/figures/figure1.png)

*The grain section, attention weights and response points are schematic.* [Full figure caption](manuscript/figures/figure1_caption.md)

## Selected results

Mean test RMSE in **ppm** across five seeds on phase-field simulations of 492 microstructures. Lower is better. Each row uses a different test population. A dash indicates a comparison omitted here.

| Prediction task | FCDA-GAT | FCDA-GAT + proxy | GCN + proxy | DeepSets + proxy |
|---|---:|---:|---:|---:|
| New structures, full curves | 254.1 | 211.5 | 209.2 | — |
| Known structures, held-out field H = 800 | — | 80.8 | 123.6 | — |
| New structures, H = 1000 after training at H ≤ 800 | 227.4 | 122.7 | 131.2 | 124.7 |

Adding the proxy reduced FCDA-GAT’s high-field extrapolation error by **46%**. The gap to GCN with the same proxy was smaller. FCDA-GAT had lower RMSE in all five extrapolation splits, though the reported 95% bootstrap interval for the difference included zero. On full curves for new structures, GCN with the proxy had slightly lower mean error.

[Per-seed results](manuscript/results_summary.json) · [Extrapolation protocol](configs/extrapolation_protocol.json) · [Model implementation](fcda_gat/model.py)

## 项目概览

Field-Conditioned Dual-Attention Polycrystal GNN（FCDA-GAT）把当前的 492 个多晶结构直接组织成“图 + 整条磁场响应曲线”，无需重新运行相场模拟。

## 已实现内容

- 清除 `feature.txt` 与 `neighbor.txt` 中一致出现的孤立全零占位节点。
- Euler 角使用 `sin/cos` 周期编码；晶粒体积使用 `log(V)`。
- 从现有取向、体积、degree 自动构造 4 维边特征：cubic-high m-3m 对称约化的 disorientation angle、`|ΔlogV|`、相对体积差和 `|Δdegree|`。
- 两层小型 edge-aware 动态注意力；每条边的注意力显式依赖外磁场。
- 磁场条件的全局 grain-attention pooling。
- 每个结构的 4–5 个磁场点作为一条曲线进入同一个 batch，并使用 MSE + 可调软单调约束。
- 按结构而非 `(结构, 磁场)` 切分 train/validation/test；归一化统计量只从训练结构拟合。
- 支持导出每个磁场下的 grain attention 和 local edge attention，供后续可解释性作图。

默认配置使用不含 degree 的 7 维节点输入，因为全量审计确认 degree 与邻接矩阵行和完全重复。`configs/full_features.json` 提供包含 degree 的 8 维消融版本。

## 环境和数据审计

推荐在独立环境安装。安装动作不会自动启动训练：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m fcda_gat.cli audit --data-root data
```

当前数据审计结果：492 个结构均通过形状检查；492 个都含一个孤立全零节点；442 条曲线有 5 个点、50 条有 4 个点；439/492 条曲线严格非递减。因此单调约束是软约束，默认权重仅为 `0.05`，原始非单调标签不会被修改。

## 训练

只有显式运行以下命令才会开始训练：

```bash
fcda-gat train --config configs/default.json
```

输出目录保存：固定结构级 split、仅由训练集拟合的 normalization、最佳 checkpoint、训练历史和物理单位下的 test RMSE/MAE。完整特征消融使用：

```bash
fcda-gat train --config configs/full_features.json
```

正式实验协议位于 `configs/protocol.json`，包括 FCDA-GAT、GCN 晚融合、edge-aware GATv2 晚融合、plain GATv2 晚融合、六项消融，以及 topology / volume pooling / virtual node / positive-rate integral / saturation physics proxy / symmetry-aware quaternion edge 六类新增结构实验；每项使用 5 个结构级 split seed。以下命令只检查并列出实验，不会训练：

```bash
fcda-gat plan --protocol configs/protocol.json
```

之后若只运行一个明确实验：

```bash
fcda-gat train-one --protocol configs/protocol.json --experiment fcda_gat --seed 42
```

所有已完成运行可汇总为跨 seed 的 mean ± sample standard deviation；未完成运行会被明确列出：

```bash
fcda-gat summarize --protocol configs/protocol.json
```

测试指标包括物理单位 RMSE、MAE、R²、相邻磁场点单调违例率和发生违例的曲线比例。

## 原论文修正版复现

`configs/original_protocol.json` 将原论文基线拆成两种实现来源和两种数据协议。`paper_corrected_gcn_*` 严格使用修正版论文的公式与表 1（ReLU、`5→60→3`、2000 epochs、`1e-4`）；`github_corrected_gcn_*` 严格使用作者仓库当前的 `model.py` 与最优 `hyper/20.json`（Sigmoid、`5→80→3`、1500 epochs、`5e-4`）。两者都执行修正后的邻居消息传递。

`*_paper_compatible` 删除 123 个负响应点，得到论文的 2287 点；按原代码以 seed 123 做点级 10 折划分，使用第 8 折验证、第 9 折测试，并用全数据拟合标签标准化。该轨仅用于复现论文 MARE，明确保留了同一结构跨 split 和全数据归一化的信息泄漏。`*_structure_holdout` 则保留全部 2410 点、按结构 70/15/15 切分且只用训练结构拟合标签标准化，用于和 FCDA-GAT 做无泄漏比较。所有测试输出均增加论文定义的 `MARE = Σ|y-y_hat| / Σ|y|`。

Viper MI300A 上的正式五-seed 结果已经完成。论文公式版在点级兼容协议下得到 MARE `9.22% ± 0.80%`（其中 seed 2026 为 `8.11%`）；在严格结构级留出下，其 RMSE 为 `(4.576 ± 0.376)×10⁻⁴`、R² 为 `-0.321 ± 0.116`。相同五个结构 split 上，`full_node_features` 的 RMSE 为 `(2.402 ± 0.229)×10⁻⁴`、R² 为 `0.634 ± 0.066`，RMSE 相对低 `47.3%`，五个 split 全胜。完整逐 seed 指标保存在 `outputs/`，集群日志保存在 `remote_logs/`。

`configs/paper_point_fcda_protocol.json` 在完全相同的原始 GCN 点级 KFold 上评估默认 FCDA-GAT 和含 degree 的 full-node 版本：固定 split seed 123、删除负响应、使用 fold 8/9 作为 validation/test，并保留原协议的全数据归一化。Viper MI300A 五-seed结果中，默认版本得到 RMSE `(0.645 ± 0.062)×10⁻⁴`、MARE `7.57% ± 0.78%`、R² `0.969 ± 0.006`；full-node版本得到 RMSE `(0.626 ± 0.053)×10⁻⁴`、MARE `7.42% ± 0.79%`、R² `0.971 ± 0.005`。该结果只用于点级协议下的同口径模型对照，不能替代结构级泛化结果。

`configs/canonical_proxy_protocol.json` 是围绕当前最佳 `node_graph_physics_proxy` 和有效的 `canonical_quat_edges` 设计的第二阶段验证协议。它不再继续堆 virtual node / topology / hard monotonic integration，而是回答两个问题：第一，canonical quaternion edge 的收益是否来自完整相对取向以及 cubic symmetry canonicalization；第二，node/graph physics proxy 的收益是否来自真实取向-响应对应关系，而不是多加一个数值通道。协议包含 `raw_quat_edges`、`canonical_quat_node_graph_proxy`、`dimensionless_node_graph_proxy`、node/graph shuffled proxy controls、`proxy_only_mlp`、`gcn_node_graph_proxy` 和 `edge_gatv2_node_graph_proxy` 等 15 个实验，每项 5 个 structure-holdout seeds。该协议设置了独立 `output_root: outputs/canonical_proxy`，避免与主协议中同名对照实验互相覆盖。

`configs/pgada_protocol.json` 是第三阶段方法实验，用于检验 **Physics-Guided Adaptive Dual-Attention** 是否能在 `GCN + node/graph proxy` 强基线附近保持性能，同时提供 field-conditioned attention 的结构和解释性。它包含 5 个实验：当前 `node_graph_physics_proxy`、`pgada_local_physics`、`pgada_local_global_physics`、最终 `pgada_residual_adaptive`，以及 `gcn_node_graph_proxy` 强基线。该协议使用独立 `output_root: outputs/pgada`。

`configs/mfpa_protocol.json` 是 multi-field 方法实验。它不再把同一个微结构复制成多个独立 `(G,H)` 样本，而是用 `multi_field_gat` 每个 graph 编码一次，再用每个磁场 token 和 graph-level physics proxy 构造 query，对 grain embeddings 做 cross-attention，一次预测整条响应曲线。协议还包含一个很小的 field-token self-attention 版本，以及 `proxy_anchored_residual_attention` 备选分解模型。该协议使用独立 `output_root: outputs/mfpa`。

| 协议名称 | 检验内容 |
| --- | --- |
| `fcda_gat` | 完整双重磁场条件模型 |
| `gcn_late_fusion` | GCN + mean pooling，磁场仅进入 readout |
| `gatv2_late_fusion` | edge-aware GATv2，局部/全局表示不依赖磁场 |
| `plain_gatv2_late_fusion` | 无边特征的 GATv2 晚融合 |
| `ablate_edge_features` | 去掉四维物理边特征 |
| `ablate_local_field` | 局部 attention 不接收磁场 |
| `ablate_global_field` | grain pooling 不接收磁场 |
| `ablate_monotonic_loss` | 单调正则权重设为零 |
| `ablate_cubic_symmetry` | 使用未做晶体对称约化的 misorientation |
| `full_node_features` | 将重复的 degree 加回节点输入 |
| `topology_degree_features` | 将 degree 作为显式拓扑特征加入 physics 表征 |
| `structural_node_features` | 加入 degree、local clustering、邻居平均 degree、2-hop count |
| `volume_attention_pooling` | grain attention 的 softmax 引入原始晶粒体积先验 |
| `field_virtual_node` | 每层加入磁场条件 virtual node 做全局信息交换 |
| `structural_volume_virtual_node` | 同时使用结构特征、体积感知 pooling 和 virtual node |
| `positive_rate_integral` | 预测正增长率并积分，结构上保证磁场响应单调且 λ(H=0)=0 |
| `structural_volume_virtual_rate_integral` | 结构特征、体积感知 pooling、virtual node 与正增长率积分的组合模型 |
| `node_physics_proxy` | 将论文高场饱和公式得到的 `λ_sat,i` 加为节点物理特征 |
| `graph_physics_proxy` | 将体积加权 `P_sat(G)` 加为 graph-level readout 特征 |
| `node_graph_physics_proxy` | 同时使用节点级 `λ_sat,i` 和图级 `P_sat(G)` |
| `structural_physics_virtual_rate_integral` | 结构特征、体积感知 pooling、virtual node、正增长率积分和 saturation proxy 的组合模型 |
| `canonical_quat_edges` | 保留原 edge 标量，并加入最小角 canonical disorientation quaternion 的 sign-invariant `vech(q qᵀ)` |
| `symmetry_orbit_edges` | 保留原 edge 标量，并加入 cubic double-coset + grain-exchange orbit 的 angle-weighted sign-invariant 统计 |
| `structural_physics_orbit_rate_integral` | 结构特征、physics proxy、symmetry-orbit edge、体积感知 pooling、virtual node 和正增长率积分的组合模型 |

## 在代码中导出 Attention

训练完成并载入 checkpoint 后，可以对单个 `GraphCurve` 调用：

```python
from fcda_gat.explain import export_attention

export_attention(model, graph, stats, "outputs/attention/structure-1.npz", device)
```

NPZ 内含原始 grain ID、磁场、物理单位预测、`grain_attention[field, grain]`、边两端原始 grain ID，以及最后一层按 head 平均的 `local_attention[field, edge]`。

## 双重 OOD 与无图控制

`configs/double_ood_protocol.json` 增加了结构和磁场同时留出的严格协议。先按 microstructure ID 划分结构，再从训练结构中删除 `test_field`；验证集只保留 `validation_field`，测试集只保留 `test_field`。因此测试样本同时满足 `G_test` 未见、`H_test` 未见，训练归一化仍只使用训练结构。

该协议比较 `FCDA+proxy`、`GCN+proxy` 和 permutation-invariant `DeepSets+proxy`。DeepSets 保留节点输入和体积加权集合聚合，但完全不使用邻接关系，可用于区分全局晶粒/取向统计与局部邻域信息。`data.rewire_edges=true` 提供 degree-preserving double-edge swap 控制；它保持节点、晶粒数和 degree 分布不变，只替换邻接关系并重新计算边取向描述。

Viper 上可提交：

```bash
sbatch cluster/viper_double_ood.slurm
```

## 需要确认的物理约定

正式约定固定为 **DREAM.3D/Bunge `(φ1, Φ, φ2)` Z-X-Z、弧度制、cubic-high m-3m**。orientation matrix `g` 是 DREAM.3D passive rotation，满足 `v_crystal = g @ v_sample`；有向边 `i → j` 的相对取向定义为 `Δg = g_j @ g_i.T`。m-3m 的 orientation disorientation 使用 24 个 proper rotations 约化（反演不产生额外的取向旋转）。这些约定均写入配置并在加载时校验。

高场饱和 physics proxy 使用同一 passive matrix：外场方向 `H || sample x` 在晶体坐标中的方向余弦为 `a_i = g_i[:, 0]`。按原论文 Terfenol-D 参数 `λ100=0`、`λ111=1.64×10⁻³`，节点级 proxy 为 `λ_sat,i = 3 λ111 (a1²a2² + a2²a3² + a3²a1²)`，图级 proxy 为体积加权平均 `P_sat(G)=Σ V_i λ_sat,i / Σ V_i`。该 proxy 只作为取向导出的高场响应尺度，不声称重建完整有限磁场 phase-field 曲线。

Quaternion edge 不替换现有 symmetry-reduced scalar misorientation，而是作为增量特征拼接到 `[θ_dis, ΔlogV, ΔV/(Vi+Vj), Δd]` 后面。`canonical_quat_edges` 使用最小角 double-coset representative 的 `vech(q qᵀ)` 作为 E1 对照；`symmetry_orbit_edges` 枚举 cubic `24×24` double-coset 并加入 inverse orbit 表示 grain exchange，再对完整 orbit 的 `vech(q qᵀ)` 做最小角偏置的 soft mean/std，避免单一 canonical branch 在 fundamental-zone 边界附近跳变。

第二阶段 quaternion 对照额外提供 `raw_quat_edges`：使用未做 cubic symmetry reduction 的 relative quaternion 的 sign-invariant `vech(q qᵀ)`。因此可以比较 `edge_angle_only_control` → `raw_quat_edges` → `canonical_quat_edges`，判断收益来自 scalar angle 之外的 rotation-axis information，还是来自 symmetry-aware canonicalization。

## 测试

```bash
python -m unittest discover -s tests -v
```

几何测试不依赖训练；模型和 loss 测试需要 PyTorch。项目不会在导入、审计或测试数据格式时隐式启动训练。

## Raven GPU smoke run

`cluster/raven_smoke.slurm` 使用 raven 的 `gpu` 分区、单张 A100 和官方 CUDA 11.6 / PyTorch 1.11 模块，只运行 `configs/smoke.json` 中的 3 个 epoch。它与正式 300-epoch 配置及 120-run 协议完全分离。

smoke 通过后，`cluster/raven_protocol.slurm` 以 Slurm array 执行完整的 24×5 协议，单项独占一张 A100，最大并发数为 8。数组索引按“实验在外、seed 在内”的固定顺序映射，并由 `train-one` 再次解析同一份 `configs/protocol.json`，避免脚本与实验配置发生漂移。第二阶段 canonical/proxy 协议可用 `cluster/raven_canonical_proxy.slurm` 或 `cluster/viper_canonical_proxy.slurm` 提交。PGADA 小协议可用 `cluster/raven_pgada.slurm` 或 `cluster/viper_pgada.slurm` 提交。MFPA multi-field 小协议可用 `cluster/raven_mfpa.slurm` 或 `cluster/viper_mfpa.slurm` 提交。
