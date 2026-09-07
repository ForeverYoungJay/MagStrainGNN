from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import ModelConfig
from .data import CurveBatch


def segment_softmax(scores: Tensor, index: Tensor, segments: int, log_prior: Tensor | None = None) -> Tensor:
    """Softmax over rows sharing a segment index, independently per head."""
    expanded = index[:, None].expand_as(scores)
    # A head-wise global shift cancels exactly inside each segment softmax and
    # avoids Tensor.scatter_reduce_, which Raven's PyTorch 1.11 predates.
    if log_prior is not None:
        scores = scores + log_prior[:, None]
    shifted = (scores - scores.max(dim=0, keepdim=True).values).clamp_min(-80.0)
    exp_scores = torch.exp(shifted)
    denominators = scores.new_zeros((segments, scores.shape[1]))
    denominators.scatter_add_(0, expanded, exp_scores)
    return exp_scores / denominators[index].clamp_min(1e-12)


class MLP(nn.Sequential):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0):
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )


class FieldConditionedEdgeAttention(nn.Module):
    """Edge-aware dynamic attention whose scores explicitly depend on field."""

    def __init__(
        self, hidden_dim: int, edge_dim: int, field_dim: int, heads: int,
        dropout: float, use_edge_features: bool = True,
        condition_on_field: bool = True,
        physics_guided: bool = False,
        residual_prior: bool = False,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.use_edge_features = use_edge_features
        self.condition_on_field = condition_on_field
        self.physics_guided = physics_guided
        self.residual_prior = residual_prior
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_score = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.field_score = nn.Linear(field_dim, hidden_dim, bias=False)
        self.attention_vector = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attention_vector)
        self.activation = nn.LeakyReLU(0.2)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        if self.physics_guided:
            self.physics_score = MLP(4, hidden_dim, heads, dropout)
            self.physics_gate = MLP(field_dim + 2, hidden_dim, heads, dropout)
        if self.residual_prior:
            self.residual_gate = MLP(field_dim + 2, hidden_dim, heads, dropout)

    def forward(
        self,
        h: Tensor,
        edge_index: Tensor,
        edge_embedding: Tensor,
        field_nodes: Tensor,
        edge_attr: Tensor | None = None,
        node_proxy: Tensor | None = None,
        graph_proxy_nodes: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        source, target = edge_index
        if not self.use_edge_features:
            edge_embedding = torch.zeros_like(edge_embedding)
        local_field = field_nodes[target]
        if not self.condition_on_field:
            local_field = torch.zeros_like(local_field)
        query = self.query(h[target]).view(-1, self.heads, self.head_dim)
        key = self.key(h[source]).view(-1, self.heads, self.head_dim)
        edge_score = self.edge_score(edge_embedding).view(-1, self.heads, self.head_dim)
        field_score = self.field_score(local_field).view(-1, self.heads, self.head_dim)
        # GATv2 ordering: transform the query-dependent pair before applying the
        # attention vector. Edge and external-field terms live inside the same
        # dynamic score rather than being appended after graph encoding.
        pair = self.activation(query + key + edge_score + field_score)
        logits = torch.sum(pair * self.attention_vector[None, :, :], dim=-1)
        if self.physics_guided:
            if edge_attr is None or node_proxy is None or graph_proxy_nodes is None:
                raise ValueError("physics-guided attention requires edge_attr, node_proxy and graph_proxy_nodes")
            p_source = node_proxy[source]
            p_target = node_proxy[target]
            theta = edge_attr[:, 0]
            physics_inputs = torch.stack([p_source, p_target, torch.abs(p_source - p_target), theta], dim=-1)
            physics_logits = self.physics_score(physics_inputs)
            gate_inputs = torch.cat([
                local_field,
                graph_proxy_nodes[target, None],
                p_target[:, None],
            ], dim=-1)
            logits = logits + torch.sigmoid(self.physics_gate(gate_inputs)) * physics_logits
        attention = segment_softmax(logits, target, h.shape[0])
        if self.residual_prior:
            if node_proxy is None or graph_proxy_nodes is None:
                raise ValueError("residual attention requires node_proxy and graph_proxy_nodes")
            degree = torch.bincount(target, minlength=h.shape[0]).to(h.dtype).clamp_min(1.0)
            prior = degree[target].reciprocal()[:, None].expand_as(attention)
            gate_inputs = torch.cat([
                local_field,
                graph_proxy_nodes[target, None],
                node_proxy[target, None],
            ], dim=-1)
            rho = torch.sigmoid(self.residual_gate(gate_inputs))
            attention = (1.0 - rho) * prior + rho * attention
        values = self.value(h[source]).view(-1, self.heads, self.head_dim)
        messages = attention.unsqueeze(-1) * values
        aggregated = h.new_zeros((h.shape[0], self.heads, self.head_dim))
        aggregated.scatter_add_(
            0,
            target[:, None, None].expand_as(messages),
            messages,
        )
        update = self.output(aggregated.flatten(1))
        return self.norm(h + self.dropout(update)), attention


class ResidualGCNLayer(nn.Module):
    """Small degree-normalized GCN layer for the late-fusion baseline."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: Tensor,
        edge_index: Tensor,
        edge_embedding: Tensor,
        field_nodes: Tensor,
        edge_attr: Tensor | None = None,
        node_proxy: Tensor | None = None,
        graph_proxy_nodes: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        del edge_embedding, field_nodes, edge_attr, node_proxy, graph_proxy_nodes
        source, target = edge_index
        degree = torch.bincount(target, minlength=h.shape[0]).to(h.dtype).clamp_min(1.0)
        weights = torch.rsqrt(degree[source] * degree[target])
        messages = self.message(h[source]) * weights[:, None]
        aggregated = h.new_zeros(h.shape)
        aggregated.scatter_add_(0, target[:, None].expand_as(messages), messages)
        return self.norm(h + self.dropout(self.output(aggregated))), weights[:, None]


@dataclass
class ModelOutput:
    prediction: Tensor
    local_attention: list[Tensor] | None = None
    grain_attention: Tensor | None = None


class FCDAGAT(nn.Module):
    """Field-Conditioned Dual-Attention Polycrystal GNN."""

    def __init__(self, node_dim: int, config: ModelConfig):
        super().__init__()
        self.node_physics_feature_index = config.node_physics_feature_index
        self.graph_physics_feature_index = config.graph_physics_feature_index
        self.node_encoder = MLP(node_dim, config.hidden_dim, config.hidden_dim, config.dropout)
        self.edge_encoder = MLP(config.edge_input_dim, config.edge_dim, config.edge_dim, config.dropout)
        self.field_encoder = MLP(1, config.field_dim, config.field_dim, config.dropout)
        if config.message_passing == "attention":
            self.layers = nn.ModuleList([
                FieldConditionedEdgeAttention(
                    config.hidden_dim, config.edge_dim, config.field_dim,
                    config.heads, config.dropout, config.use_edge_features,
                    config.condition_local_on_field,
                    config.physics_guided_local_attention,
                    config.residual_attention_prior,
                )
                for _ in range(config.layers)
            ])
        elif config.message_passing == "gcn":
            self.layers = nn.ModuleList([
                ResidualGCNLayer(config.hidden_dim, config.dropout)
                for _ in range(config.layers)
            ])
        else:
            raise ValueError(f"Unsupported message passing: {config.message_passing}")
        self.pooling = config.pooling
        self.condition_global_on_field = config.condition_global_on_field
        self.use_virtual_node = config.use_virtual_node
        self.output_parameterization = config.output_parameterization
        self.pool_node = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.pool_field = nn.Linear(config.field_dim, config.hidden_dim, bias=False)
        self.pool_score = nn.Linear(config.hidden_dim, 1, bias=False)
        if config.pooling == "physics_query_attention":
            self.physics_query = MLP(
                config.field_dim + config.graph_feature_dim,
                config.hidden_dim,
                config.hidden_dim,
                config.dropout,
            )
            self.physics_key = MLP(config.hidden_dim + 1, config.hidden_dim, config.hidden_dim, config.dropout)
            self.physics_value = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        if self.use_virtual_node:
            self.virtual_init = nn.Linear(config.field_dim, config.hidden_dim)
            self.virtual_update = MLP(
                config.hidden_dim * 2 + config.field_dim,
                config.hidden_dim,
                config.hidden_dim,
                config.dropout,
            )
            self.virtual_to_node = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
            self.virtual_norm = nn.LayerNorm(config.hidden_dim)
            self.virtual_node_norm = nn.LayerNorm(config.hidden_dim)
        self.readout = MLP(
            config.hidden_dim + config.field_dim + config.graph_feature_dim,
            config.hidden_dim,
            1,
            config.dropout,
        )
        self.rate_activation = nn.Softplus()
        self.register_buffer("response_mean", torch.zeros(()))
        self.register_buffer("response_std", torch.ones(()))

    def configure_output_normalization(self, response_mean: float, response_std: float) -> None:
        self.response_mean.fill_(float(response_mean))
        self.response_std.fill_(float(response_std))

    def _positive_rate_integral(self, raw_rate: Tensor, field: Tensor, curve_ptr: Tensor) -> Tensor:
        rate = self.rate_activation(raw_rate)
        prediction = torch.empty_like(rate)
        zero_offset = -self.response_mean / self.response_std.clamp_min(1e-30)
        for start, end in zip(curve_ptr[:-1].tolist(), curve_ptr[1:].tolist()):
            if end <= start:
                continue
            local_field = field[start:end]
            local_rate = rate[start:end]
            local_prediction = torch.empty_like(local_rate)
            local_prediction[0] = zero_offset
            if end - start > 1:
                delta_h = (local_field[1:] - local_field[:-1]).clamp_min(0.0)
                increments = 0.5 * (local_rate[:-1] + local_rate[1:]) * delta_h
                local_prediction[1:] = zero_offset + torch.cumsum(increments, dim=0)
            prediction[start:end] = local_prediction
        return prediction

    def forward(self, batch: CurveBatch, return_attention: bool = False) -> ModelOutput:
        h = self.node_encoder(batch.x)
        edge_embedding = self.edge_encoder(batch.edge_attr)
        field_embedding = self.field_encoder(batch.field[:, None])
        field_nodes = field_embedding[batch.node_graph]
        node_proxy = batch.x[:, self.node_physics_feature_index]
        if batch.graph_features.numel():
            graph_proxy = batch.graph_features[:, self.graph_physics_feature_index]
            graph_proxy_nodes = graph_proxy[batch.node_graph]
        else:
            graph_proxy = batch.field.new_zeros(batch.field.shape)
            graph_proxy_nodes = batch.x.new_zeros(batch.x.shape[0])
        volume = batch.volume.clamp_min(1e-12)
        volume_attention = volume[:, None] / h.new_zeros((batch.field.shape[0], 1)).scatter_add_(
            0,
            batch.node_graph[:, None],
            volume[:, None],
        )[batch.node_graph].clamp_min(1e-12)
        virtual = self.virtual_init(field_embedding) if self.use_virtual_node else None
        local_attention = [] if return_attention else None
        for layer in self.layers:
            h, attention = layer(
                h, batch.edge_index, edge_embedding, field_nodes,
                batch.edge_attr, node_proxy, graph_proxy_nodes,
            )
            if virtual is not None:
                pooled = h.new_zeros((batch.field.shape[0], h.shape[1]))
                pooled.scatter_add_(0, batch.node_graph[:, None].expand_as(h), volume_attention * h)
                virtual = self.virtual_norm(
                    virtual + self.virtual_update(torch.cat([virtual, pooled, field_embedding], dim=-1))
                )
                h = self.virtual_node_norm(h + self.virtual_to_node(virtual[batch.node_graph]))
            if local_attention is not None:
                local_attention.append(attention)

        pool_field = field_nodes
        if not self.condition_global_on_field:
            pool_field = torch.zeros_like(pool_field)
        if self.pooling in {"attention", "volume_attention"}:
            pool_logits = self.pool_score(torch.tanh(
                self.pool_node(h) + self.pool_field(pool_field)
            ))
        elif self.pooling == "physics_query_attention":
            query_inputs = [field_embedding]
            if batch.graph_features.numel():
                query_inputs.append(batch.graph_features)
            query = self.physics_query(torch.cat(query_inputs, dim=-1))
            key = self.physics_key(torch.cat([h, node_proxy[:, None]], dim=-1))
            pool_logits = torch.sum(query[batch.node_graph] * key, dim=-1, keepdim=True) / (h.shape[1] ** 0.5)
        elif self.pooling == "mean":
            pool_logits = h.new_zeros((h.shape[0], 1))
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")
        log_prior = torch.log(volume) if self.pooling == "volume_attention" else None
        grain_attention = segment_softmax(pool_logits, batch.node_graph, batch.field.shape[0], log_prior)
        graph_embedding = h.new_zeros((batch.field.shape[0], h.shape[1]))
        pooled_values = self.physics_value(h) if self.pooling == "physics_query_attention" else h
        graph_embedding.scatter_add_(
            0,
            batch.node_graph[:, None].expand_as(pooled_values),
            grain_attention * pooled_values,
        )
        readout_inputs = [graph_embedding, field_embedding]
        if batch.graph_features.numel():
            readout_inputs.append(batch.graph_features)
        raw_prediction = self.readout(torch.cat(readout_inputs, dim=-1)).squeeze(-1)
        if self.output_parameterization == "positive_rate_integral":
            prediction = self._positive_rate_integral(raw_prediction, batch.field, batch.curve_ptr)
        else:
            prediction = raw_prediction
        return ModelOutput(
            prediction=prediction,
            local_attention=local_attention,
            grain_attention=grain_attention if return_attention else None,
        )


class OriginalCorrectedGCN(nn.Module):
    """Author-corrected fixed-width GCN used by the paper/GitHub baselines."""

    def __init__(self, node_dim: int, config: ModelConfig):
        super().__init__()
        if node_dim != 5:
            raise ValueError("OriginalCorrectedGCN requires the original five node features")
        self.max_nodes = config.max_nodes
        self.layer1 = nn.Linear(node_dim, config.original_hidden1)
        self.layer2 = nn.Linear(config.original_hidden1, config.original_hidden2)
        self.activation = nn.Sigmoid() if config.original_activation == "sigmoid" else nn.ReLU()
        self.readout = nn.Sequential(
            nn.Linear(self.max_nodes * config.original_hidden2 + 1, 1024),
            nn.ReLU(),
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def _dense_inputs(self, batch: CurveBatch) -> tuple[Tensor, Tensor]:
        graph_count = batch.field.numel()
        counts = torch.bincount(batch.node_graph, minlength=graph_count)
        if int(counts.max()) > self.max_nodes:
            raise ValueError("A graph exceeds max_nodes")
        offsets = torch.cumsum(counts, dim=0) - counts
        slots = torch.arange(batch.x.shape[0], device=batch.x.device) - offsets[batch.node_graph]
        x = batch.x.new_zeros((graph_count, self.max_nodes, batch.x.shape[1]))
        x[batch.node_graph, slots] = batch.x
        adjacency = batch.x.new_zeros((graph_count, self.max_nodes, self.max_nodes))
        source, target = batch.edge_index
        graph_index = batch.node_graph[source]
        source_slot = source - offsets[graph_index]
        target_slot = target - offsets[graph_index]
        adjacency[graph_index, target_slot, source_slot] = 1.0
        adjacency[batch.node_graph, slots, slots] = 1.0
        degree = adjacency.sum(dim=1)
        inv_sqrt = torch.where(degree > 0, degree.rsqrt(), torch.zeros_like(degree))
        adjacency = inv_sqrt[:, :, None] * adjacency * inv_sqrt[:, None, :]
        return x, adjacency

    def _sparse_message(self, x: Tensor, batch: CurveBatch) -> Tensor:
        """Apply the same normalized adjacency as the dense reference code."""
        source, target = batch.edge_index
        nodes = torch.arange(x.shape[0], device=x.device)
        source = torch.cat([source, nodes])
        target = torch.cat([target, nodes])
        degree = torch.bincount(target, minlength=x.shape[0]).to(x.dtype)
        weights = torch.rsqrt(degree[source] * degree[target])
        messages = x[source] * weights[:, None]
        aggregated = x.new_zeros(x.shape)
        aggregated.scatter_add_(0, target[:, None].expand_as(messages), messages)
        return aggregated

    def forward(self, batch: CurveBatch, return_attention: bool = False) -> ModelOutput:
        del return_attention
        h = self.activation(self.layer1(self._sparse_message(batch.x, batch)))
        h = self.activation(self.layer2(self._sparse_message(h, batch)))
        graph_count = batch.field.numel()
        counts = torch.bincount(batch.node_graph, minlength=graph_count)
        offsets = torch.cumsum(counts, dim=0) - counts
        slots = torch.arange(h.shape[0], device=h.device) - offsets[batch.node_graph]
        # In the source implementation, a padded row is multiplied by a zero
        # adjacency row before layer2. Its final value is therefore activation(b2).
        padding = self.activation(self.layer2.bias).view(1, 1, -1)
        dense = padding.expand(graph_count, self.max_nodes, -1).clone()
        dense[batch.node_graph, slots] = h
        prediction = self.readout(torch.cat([dense.flatten(1), batch.field[:, None]], dim=1)).squeeze(-1)
        return ModelOutput(prediction=prediction)


class ProxyMLP(nn.Module):
    """Graph-level proxy-only baseline using ``[graph_features, H]``."""

    def __init__(self, node_dim: int, config: ModelConfig):
        super().__init__()
        del node_dim
        if config.graph_feature_dim < 1:
            raise ValueError("ProxyMLP requires graph-level features")
        self.field_encoder = MLP(1, config.field_dim, config.field_dim, config.dropout)
        self.readout = MLP(
            config.graph_feature_dim + config.field_dim,
            config.hidden_dim,
            1,
            config.dropout,
        )

    def forward(self, batch: CurveBatch, return_attention: bool = False) -> ModelOutput:
        del return_attention
        field_embedding = self.field_encoder(batch.field[:, None])
        prediction = self.readout(torch.cat([batch.graph_features, field_embedding], dim=-1)).squeeze(-1)
        return ModelOutput(prediction=prediction)


class DeepSets(nn.Module):
    """Permutation-invariant grain-set baseline without adjacency information."""

    def __init__(self, node_dim: int, config: ModelConfig):
        super().__init__()
        self.node_encoder = MLP(node_dim, config.hidden_dim, config.hidden_dim, config.dropout)
        self.field_encoder = MLP(1, config.field_dim, config.field_dim, config.dropout)
        self.readout = MLP(
            config.hidden_dim + config.field_dim + config.graph_feature_dim,
            config.hidden_dim,
            1,
            config.dropout,
        )

    def forward(self, batch: CurveBatch, return_attention: bool = False) -> ModelOutput:
        del return_attention
        h = self.node_encoder(batch.x)
        volume = batch.volume.clamp_min(1e-12)
        denominator = h.new_zeros((batch.field.shape[0], 1)).scatter_add_(
            0, batch.node_graph[:, None], volume[:, None]
        )[batch.node_graph].clamp_min(1e-12)
        weights = volume[:, None] / denominator
        pooled = h.new_zeros((batch.field.shape[0], h.shape[1]))
        pooled.scatter_add_(0, batch.node_graph[:, None].expand_as(h), weights * h)
        inputs = [pooled, self.field_encoder(batch.field[:, None])]
        if batch.graph_features.numel():
            inputs.append(batch.graph_features)
        return ModelOutput(prediction=self.readout(torch.cat(inputs, dim=-1)).squeeze(-1))


class MultiFieldGAT(nn.Module):
    """Encode each graph once, then query grains with all field tokens."""

    def __init__(self, node_dim: int, config: ModelConfig):
        super().__init__()
        if config.graph_feature_dim < 1:
            raise ValueError("MultiFieldGAT requires graph-level physics features")
        self.node_physics_feature_index = config.node_physics_feature_index
        self.field_self_attention = config.field_self_attention
        self.node_encoder = MLP(node_dim, config.hidden_dim, config.hidden_dim, config.dropout)
        self.edge_encoder = MLP(config.edge_input_dim, config.edge_dim, config.edge_dim, config.dropout)
        self.field_encoder = MLP(1, config.field_dim, config.field_dim, config.dropout)
        self.layers = nn.ModuleList([
            FieldConditionedEdgeAttention(
                config.hidden_dim, config.edge_dim, config.field_dim,
                config.heads, config.dropout, config.use_edge_features,
                condition_on_field=False,
            )
            for _ in range(config.layers)
        ])
        self.query = MLP(
            config.field_dim + config.graph_feature_dim,
            config.hidden_dim,
            config.hidden_dim,
            config.dropout,
        )
        self.key = MLP(config.hidden_dim + 1, config.hidden_dim, config.hidden_dim, config.dropout)
        self.value = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        if self.field_self_attention:
            self.field_attention = nn.MultiheadAttention(
                embed_dim=config.hidden_dim,
                num_heads=2,
                dropout=config.dropout,
                batch_first=False,
            )
            self.field_norm = nn.LayerNorm(config.hidden_dim)
        self.readout = MLP(
            config.hidden_dim + config.field_dim + config.graph_feature_dim,
            config.hidden_dim,
            1,
            config.dropout,
        )

    def forward(self, batch: CurveBatch, return_attention: bool = False) -> ModelOutput:
        h = self.node_encoder(batch.x)
        edge_embedding = self.edge_encoder(batch.edge_attr)
        zero_field_nodes = h.new_zeros((h.shape[0], self.field_encoder[-1].out_features))
        local_attention = [] if return_attention else None
        for layer in self.layers:
            h, attention = layer(h, batch.edge_index, edge_embedding, zero_field_nodes, batch.edge_attr)
            if local_attention is not None:
                local_attention.append(attention)

        field_embedding = self.field_encoder(batch.field[:, None])
        graph_features_for_field = batch.graph_features[batch.field_graph]
        queries = self.query(torch.cat([field_embedding, graph_features_for_field], dim=-1))
        node_proxy = batch.x[:, self.node_physics_feature_index].unsqueeze(-1)
        keys = self.key(torch.cat([h, node_proxy], dim=-1))
        values = self.value(h)

        outputs: list[Tensor] = []
        attentions: list[Tensor] = []
        for graph_index, (start, end) in enumerate(zip(batch.curve_ptr[:-1].tolist(), batch.curve_ptr[1:].tolist())):
            node_mask = batch.node_graph == graph_index
            local_keys = keys[node_mask]
            local_values = values[node_mask]
            local_queries = queries[start:end]
            scores = local_queries @ local_keys.T / (h.shape[1] ** 0.5)
            weights = torch.softmax(scores, dim=-1)
            z = weights @ local_values
            if self.field_self_attention and z.shape[0] > 1:
                attended, _ = self.field_attention(z[:, None, :], z[:, None, :], z[:, None, :])
                z = self.field_norm(z + attended[:, 0, :])
            readout_inputs = torch.cat([
                z,
                field_embedding[start:end],
                graph_features_for_field[start:end],
            ], dim=-1)
            outputs.append(self.readout(readout_inputs).squeeze(-1))
            if return_attention:
                attentions.append(weights.reshape(-1, 1))
        return ModelOutput(
            prediction=torch.cat(outputs),
            local_attention=local_attention,
            grain_attention=torch.cat(attentions) if return_attention and attentions else None,
        )


class ProxyAnchoredResidualFCDA(nn.Module):
    """Learn a proxy-only coarse trend plus an FCDA residual correction."""

    def __init__(self, node_dim: int, config: ModelConfig):
        super().__init__()
        self.coarse = ProxyMLP(node_dim, config)
        self.residual = FCDAGAT(node_dim, config)

    def configure_output_normalization(self, response_mean: float, response_std: float) -> None:
        self.residual.configure_output_normalization(response_mean, response_std)

    def forward(self, batch: CurveBatch, return_attention: bool = False) -> ModelOutput:
        coarse = self.coarse(batch).prediction
        residual = self.residual(batch, return_attention=return_attention)
        return ModelOutput(
            prediction=coarse + residual.prediction,
            local_attention=residual.local_attention,
            grain_attention=residual.grain_attention,
        )


def build_model(node_dim: int, config: ModelConfig) -> nn.Module:
    if config.architecture == "original_gcn":
        return OriginalCorrectedGCN(node_dim, config)
    if config.architecture == "proxy_mlp":
        return ProxyMLP(node_dim, config)
    if config.architecture == "deepsets":
        return DeepSets(node_dim, config)
    if config.architecture == "multi_field_gat":
        return MultiFieldGAT(node_dim, config)
    if config.architecture == "proxy_residual_fcda":
        return ProxyAnchoredResidualFCDA(node_dim, config)
    return FCDAGAT(node_dim, config)
