import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import (
    GATConv,
    GINEConv,
    HeteroConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import softmax


SUBGRAPH_NODE_TYPES = ["drug", "disease", "side_effect", "target"]
TYPE_TO_INDEX = {node_type: idx for idx, node_type in enumerate(SUBGRAPH_NODE_TYPES)}
METAPATH_ROLE_DIM = 8
GLOBAL_RELATION_DIM = 6
STRUCTURAL_DIM = 3
SUBGRAPH_EDGE_TYPES = [
    ("drug", "drug_interacts", "drug"),
    ("drug", "treats", "disease"),
    ("disease", "rev_treats", "drug"),
    ("drug", "causes_se", "side_effect"),
    ("side_effect", "rev_causes_se", "drug"),
    ("target", "target_interacts", "target"),
    ("target", "assoc_disease", "disease"),
    ("disease", "rev_assoc_disease", "target"),
    ("drug", "interacts", "target"),
    ("target", "rev_interacts", "drug"),
]

MACCS_FP_DIM = 167
MAX_TRUNCATED_SEQ_LEN = 513  # max_len(512) + 2 = 514; after removing BOS, max length is 513


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


class PairSubgraphGATEncoder(nn.Module):
    """Two-layer relation-aware heterogeneous GAT encoder for local relational subgraphs."""

    def __init__(self, hidden_dim=128, dropout=0.20, heads=4, num_layers=2):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by heads={heads}")

        input_dim = (
            len(SUBGRAPH_NODE_TYPES)
            + 2
            + STRUCTURAL_DIM
            + METAPATH_ROLE_DIM
            + GLOBAL_RELATION_DIM
        )
        self.input_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        out_channels = hidden_dim // heads
        for _ in range(num_layers):
            self.convs.append(
                HeteroConv(
                    {
                        edge_type: GATConv(
                            (hidden_dim, hidden_dim),
                            out_channels,
                            heads=heads,
                            concat=True,
                            dropout=dropout,
                            add_self_loops=False,
                        )
                        for edge_type in SUBGRAPH_EDGE_TYPES
                    },
                    aggr="sum",
                )
            )
            self.norms.append(
                nn.ModuleDict(
                    {node_type: nn.LayerNorm(hidden_dim) for node_type in SUBGRAPH_NODE_TYPES}
                )
            )

        self.query_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_gate = nn.Linear(hidden_dim, hidden_dim)
        self.query_gate = nn.Linear(hidden_dim, hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def get_batch(store):
        batch = getattr(store, "batch", None)
        if batch is None:
            return torch.zeros(store.num_nodes, dtype=torch.long, device=store.node_id.device)
        return batch

    @staticmethod
    def build_anchor(store):
        return torch.cat(
            [
                store.is_source.float().unsqueeze(-1),
                store.is_target.float().unsqueeze(-1),
            ],
            dim=-1,
        )

    def build_structural_features(self, store, graph_max_hops):
        batch = self.get_batch(store)
        max_hops = graph_max_hops[batch].unsqueeze(-1).clamp_min(1.0)
        return torch.cat(
            [
                store.min_depth.float().unsqueeze(-1) / max_hops,
                store.max_depth.float().unsqueeze(-1) / max_hops,
                store.dist_to_target.float().unsqueeze(-1) / max_hops,
            ],
            dim=-1,
        )

    def build_input_dict(self, subgraphs):
        x_dict = {}
        for node_type in SUBGRAPH_NODE_TYPES:
            store = subgraphs[node_type]
            num_nodes = int(store.num_nodes)
            features = torch.zeros(
                (
                    num_nodes,
                    len(SUBGRAPH_NODE_TYPES)
                    + 2
                    + STRUCTURAL_DIM
                    + METAPATH_ROLE_DIM
                    + GLOBAL_RELATION_DIM,
                ),
                dtype=torch.float32,
                device=store.node_id.device,
            )
            if num_nodes > 0:
                features[:, TYPE_TO_INDEX[node_type]] = 1.0
                features[:, len(SUBGRAPH_NODE_TYPES) : len(SUBGRAPH_NODE_TYPES) + 2] = (
                    self.build_anchor(store)
                )
                structural_start = len(SUBGRAPH_NODE_TYPES) + 2
                role_start = structural_start + STRUCTURAL_DIM
                relation_start = role_start + METAPATH_ROLE_DIM
                features[:, structural_start:role_start] = self.build_structural_features(
                    store, subgraphs.max_hops.float()
                )
                features[:, role_start:relation_start] = store.metapath_role.float()
                features[:, relation_start:] = store.global_relation_degree.float()
            x_dict[node_type] = self.input_mlp(features)
        return x_dict

    def get_query_states(self, x_dict, subgraphs, num_graphs):
        hidden_dim = next(iter(x_dict.values())).size(-1)
        query_drug = next(iter(x_dict.values())).new_zeros((num_graphs, hidden_dim))
        query_target = next(iter(x_dict.values())).new_zeros((num_graphs, hidden_dim))

        drug_store = subgraphs["drug"]
        drug_batch = self.get_batch(drug_store)
        drug_mask = drug_store.is_source.bool()
        if drug_mask.any():
            query_drug[drug_batch[drug_mask]] = x_dict["drug"][drug_mask]

        target_store = subgraphs["target"]
        target_batch = self.get_batch(target_store)
        target_mask = target_store.is_target.bool()
        if target_mask.any():
            query_target[target_batch[target_mask]] = x_dict["target"][target_mask]

        return query_drug, query_target

    def build_query_repr(self, query_drug, query_target):
        interaction = query_drug * query_target
        diff = torch.abs(query_drug - query_target)
        return self.query_proj(torch.cat([query_drug, query_target, interaction, diff], dim=-1))

    def build_attention_context(self, x_dict, subgraphs, query_repr, num_graphs):
        all_x = []
        all_batch = []
        for node_type in SUBGRAPH_NODE_TYPES:
            x = x_dict[node_type]
            batch = self.get_batch(subgraphs[node_type])
            all_x.append(x)
            all_batch.append(batch)

        node_x = torch.cat(all_x, dim=0)
        node_batch = torch.cat(all_batch, dim=0)
        node_query = query_repr[node_batch]

        attn_logits = self.attn_score(
            torch.tanh(self.node_gate(node_x) + self.query_gate(node_query))
        ).squeeze(-1)
        attn_weights = softmax(attn_logits, node_batch, num_nodes=num_graphs)
        return global_add_pool(node_x * attn_weights.unsqueeze(-1), node_batch, size=num_graphs)

    def forward(self, subgraphs):
        num_graphs = int(subgraphs.num_graphs)
        x_dict = self.build_input_dict(subgraphs)

        for conv, norm_dict in zip(self.convs, self.norms):
            updated = conv(x_dict, subgraphs.edge_index_dict)
            next_x_dict = {}
            for node_type in SUBGRAPH_NODE_TYPES:
                prev_x = x_dict[node_type]
                cur_x = updated.get(node_type)
                if cur_x is None:
                    next_x_dict[node_type] = prev_x
                else:
                    next_x_dict[node_type] = norm_dict[node_type](prev_x + F.gelu(cur_x))
            x_dict = next_x_dict

        query_drug, query_target = self.get_query_states(x_dict, subgraphs, num_graphs)
        query_repr = self.build_query_repr(query_drug, query_target)
        context_repr = self.build_attention_context(x_dict, subgraphs, query_repr, num_graphs)
        return self.output_proj(torch.cat([query_repr, context_repr], dim=-1))


class DrugEncoder(nn.Module):
    """3-layer GINE drug molecular encoder fused with 167-dim MACCS pharmacophore fingerprints."""

    def __init__(self, hidden_dim=128, dropout=0.20, edge_dim=6, num_layers=3, fp_dim=MACCS_FP_DIM):
        super().__init__()
        self.num_layers = int(num_layers)
        self.fp_dim = int(fp_dim)
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers + 1))
        self.node_projection = nn.Sequential(
            nn.Linear(62, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        def make_mlp():
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.convs = nn.ModuleList(
            [GINEConv(make_mlp(), edge_dim=edge_dim) for _ in range(self.num_layers)]
        )
        self.graph_global_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fp_encoder = nn.Sequential(
            nn.Linear(self.fp_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.fp_atom_context = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.fp_atom_logit = nn.Parameter(torch.tensor(-1.73460106))  # sigmoid ~ 0.15
        self.fp_fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.global_out_norm = nn.LayerNorm(hidden_dim)

    def _extract_fp_matrix(self, drugs, size: int, ref: torch.Tensor) -> torch.Tensor:
        fp = getattr(drugs, "fp", None)
        if fp is None or fp.numel() == 0:
            return ref.new_zeros((size, self.fp_dim))
        return fp.to(dtype=ref.dtype, device=ref.device).view(size, self.fp_dim)

    def forward(self, drugs, num_graphs: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.node_projection(drugs.x.float())
        hidden = h0
        layer_states = [hidden]
        edge_attr = drugs.edge_attr.float()
        for conv in self.convs:
            hidden = hidden + conv(hidden, drugs.edge_index, edge_attr)
            layer_states.append(hidden)

        layer_weights = torch.softmax(self.layer_logits, dim=0)
        atom_raw = sum(weight * state for weight, state in zip(layer_weights, layer_states))

        size = int(num_graphs) if num_graphs is not None else int(drugs.batch.max().item()) + 1
        fp_mat = self._extract_fp_matrix(drugs, size=size, ref=h0)
        fp_repr = self.fp_encoder(fp_mat)

        fp_atom_scale = torch.sigmoid(self.fp_atom_logit)
        atom_states = atom_raw + fp_atom_scale * self.fp_atom_context(fp_repr)[drugs.batch]

        pooled_mean = global_mean_pool(atom_states, drugs.batch, size=size)
        pooled_max = global_max_pool(atom_states, drugs.batch, size=size)
        pooled_max = torch.where(torch.isfinite(pooled_max), pooled_max, torch.zeros_like(pooled_max))
        pooled_init = global_mean_pool(h0, drugs.batch, size=size)
        graph_global = self.graph_global_proj(
            torch.cat([pooled_mean, pooled_max, pooled_init], dim=-1)
        )

        fp_gate = self.fp_fusion_gate(torch.cat([graph_global, fp_repr], dim=-1))
        drug_global = self.global_out_norm((1.0 - fp_gate) * graph_global + fp_gate * fp_repr)
        return atom_states, drug_global

    def get_layer_weights(self):
        return torch.softmax(self.layer_logits.detach(), dim=0)


class ConvRegionBlock(nn.Module):
    """Depthwise-separable 1D convolution block with LayerNorm for local residue context."""

    def __init__(self, hidden_dim: int, kernel_size: int, dropout: float):
        super().__init__()
        self.depthwise = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim,
        )
        self.pointwise = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, channel_first: torch.Tensor) -> torch.Tensor:
        out = self.pointwise(self.depthwise(channel_first)).transpose(1, 2)
        return self.drop(self.act(self.norm(out)))


class TargetEncoder(nn.Module):
    """Multi-scale ESM-2 residue encoder with global mean/max pooling."""

    def __init__(self, hidden_dim=128, dropout=0.20, kernels=(3, 5, 9)):
        super().__init__()
        self.token_projection = nn.Sequential(
            nn.Linear(1280, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.region_encoders = nn.ModuleList(
            [ConvRegionBlock(hidden_dim, kernel_size=k, dropout=dropout) for k in kernels]
        )
        self.scale_selector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(kernels)),
        )
        self.global_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.region_alpha_logit = nn.Parameter(torch.tensor(-1.38629436))

    @staticmethod
    def build_masked_sequence(targets):
        sequence = targets[:, 1:, :].float()
        mask = sequence.abs().sum(dim=-1) > 0
        lengths = mask.long().sum(dim=1)
        has_eos = (lengths > 0) & (lengths < MAX_TRUNCATED_SEQ_LEN)
        if has_eos.any():
            eos_positions = lengths[has_eos] - 1
            mask[has_eos, eos_positions] = False
        return sequence, mask

    @staticmethod
    def masked_mean(states, mask):
        count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(states.dtype)
        return (states * mask.unsqueeze(-1)).sum(dim=1) / count

    @staticmethod
    def masked_max(states, mask):
        masked = states.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        vals = masked.max(dim=1).values
        return torch.where(torch.isfinite(vals), vals, torch.zeros_like(vals))

    def forward(self, targets):
        sequence, mask = self.build_masked_sequence(targets)
        base_states = self.token_projection(sequence) * mask.unsqueeze(-1)
        base_global = self.masked_mean(base_states, mask)

        channel_first = base_states.transpose(1, 2)
        region_states = torch.stack(
            [encoder(channel_first) for encoder in self.region_encoders],
            dim=1,
        )
        scale_weights = torch.softmax(self.scale_selector(base_global), dim=-1)
        selected_regions = (region_states * scale_weights[:, :, None, None]).sum(dim=1)
        region_alpha = torch.sigmoid(self.region_alpha_logit)
        residue_states = (base_states + region_alpha * selected_regions) * mask.unsqueeze(-1)

        pooled_mean = self.masked_mean(residue_states, mask)
        pooled_max = self.masked_max(residue_states, mask)
        target_global = self.global_projection(torch.cat([pooled_mean, pooled_max], dim=-1))
        return residue_states, mask, scale_weights, region_alpha, target_global


class AtomResidueInteraction(nn.Module):
    """Multi-head scaled bidirectional atom-residue joint attention."""

    def __init__(self, hidden_dim=128, dropout=0.20, num_heads=4):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.atom_query = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )
        self.residue_key = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )
        self.log_temperature = nn.Parameter(torch.zeros(num_heads))
        self.head_logits = nn.Parameter(torch.zeros(num_heads))

    def forward(self, atom_states, atom_batch, residue_states, residue_mask):
        num_atoms = atom_states.size(0)
        num_graphs, seq_len, _ = residue_states.shape

        atom_queries = self.atom_query(atom_states).view(num_atoms, self.num_heads, self.head_dim)
        residue_keys = self.residue_key(residue_states).view(
            num_graphs, seq_len, self.num_heads, self.head_dim
        )

        temperatures = self.log_temperature.exp().clamp(0.25, 4.0)
        score_scales = (math.sqrt(self.head_dim) * temperatures).view(self.num_heads, 1, 1)
        head_weights = torch.softmax(self.head_logits, dim=0).view(self.num_heads, 1, 1)

        joint_attention = atom_states.new_zeros((num_atoms, seq_len))

        for graph_index in range(num_graphs):
            atom_indices = torch.nonzero(atom_batch == graph_index, as_tuple=False).squeeze(-1)
            residue_indices = torch.nonzero(residue_mask[graph_index], as_tuple=False).squeeze(-1)
            if atom_indices.numel() == 0 or residue_indices.numel() == 0:
                continue

            q_local = atom_queries[atom_indices].permute(1, 0, 2)
            k_local = residue_keys[graph_index, residue_indices].permute(1, 0, 2)
            local_logits = torch.bmm(q_local, k_local.transpose(1, 2)) / score_scales

            atom_to_residue = torch.softmax(local_logits, dim=-1)
            residue_to_atom = torch.softmax(local_logits, dim=-2)
            head_joint = torch.sqrt((atom_to_residue * residue_to_atom).clamp_min(1e-12))
            head_joint = head_joint / head_joint.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

            local_joint = (head_weights * head_joint).sum(dim=0)
            local_joint = local_joint / local_joint.sum().clamp_min(1e-8)
            joint_attention[atom_indices[:, None], residue_indices[None, :]] = local_joint

        atom_attention = joint_attention.sum(dim=1)
        residue_attention = residue_states.new_zeros(residue_mask.shape)
        residue_attention.index_add_(0, atom_batch, joint_attention)
        mean_temperature = temperatures.mean()
        return joint_attention, atom_attention, residue_attention, mean_temperature


class VirtualSubgraphGenerator(nn.Module):
    """Generates latent virtual subgraph representations from drug, target, and pair features."""

    def __init__(self, hidden_dim=128, dropout=0.20):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.refine = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, drug_repr: torch.Tensor, target_repr: torch.Tensor, pair_repr: torch.Tensor
    ) -> torch.Tensor:
        h = self.proj(torch.cat([drug_repr, target_repr, pair_repr], dim=-1))
        return self.out_norm(h + self.refine(h))


class NetModel(nn.Module):
    """LRS-DTI with real-subgraph distillation and availability-driven inference.

    - During training (when real subgraphs are provided), both the real-subgraph branch
      and the virtual-subgraph branch run for joint supervision and distillation.
    - At inference time, the shared fusion head routes solely by subgraph availability:
      uses real_subgraph_repr when subgraphs are provided (warm-start), and seamlessly
      substitutes virtual_subgraph_repr when subgraphs is None (cold-start).
    """

    def __init__(
        self,
        hidden_dim=128,
        dropout=0.20,
        drug_layers=3,
        protein_kernels=(3, 5, 9),
        interaction_heads=4,
        kd_temp=2.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.kd_temp = float(kd_temp)

        self.drug_encoder = DrugEncoder(
            hidden_dim=hidden_dim, dropout=dropout, num_layers=drug_layers
        )
        self.target_encoder = TargetEncoder(
            hidden_dim=hidden_dim, dropout=dropout, kernels=protein_kernels
        )
        self.atom_residue_interaction = AtomResidueInteraction(
            hidden_dim=hidden_dim, dropout=dropout, num_heads=interaction_heads
        )
        self.subgraph_encoder = PairSubgraphGATEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.virtual_subgraph_gen = VirtualSubgraphGenerator(
            hidden_dim=hidden_dim, dropout=dropout
        )

        self.joint_drug_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.joint_target_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fusion_transform = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.pair_predictor = nn.Linear(hidden_dim, 2)
        self.subgraph_predictor = nn.Linear(hidden_dim, 2)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.apply(init_weights)

    @staticmethod
    def pair_features(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.cat([left, right, left * right, torch.abs(left - right)], dim=-1)

    def fuse_and_score(
        self, pair_repr: torch.Tensor, rel_repr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inter = self.fusion_transform(self.pair_features(pair_repr, rel_repr))
        gate = self.fusion_gate(torch.cat([pair_repr, rel_repr], dim=-1))
        fused = self.fusion_norm((1.0 - gate) * pair_repr + gate * inter)
        return self.scorer(fused), gate

    def compute_guidance_losses(
        self,
        virtual_sub_repr: torch.Tensor,
        real_sub_repr: torch.Tensor,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = virtual_sub_repr.sum() * 0.0
        target_sub = real_sub_repr.detach()
        cos_loss = 1.0 - F.cosine_similarity(virtual_sub_repr, target_sub, dim=-1)
        l1_loss = F.smooth_l1_loss(virtual_sub_repr, target_sub, reduction="none").mean(dim=-1)
        feat_per_sample = cos_loss + 0.5 * l1_loss

        if labels is None:
            return feat_per_sample.mean(), zero

        with torch.no_grad():
            t_probs = torch.softmax(teacher_logits.detach(), dim=-1)
            s_probs = torch.softmax(student_logits.detach(), dim=-1)
            t_true = t_probs.gather(1, labels.view(-1, 1)).squeeze(1)
            s_true = s_probs.gather(1, labels.view(-1, 1)).squeeze(1)
            feat_weights = 0.2 + 0.8 * t_true
            kd_mask = (t_true > 0.5) & (t_true > s_true)

        feat_loss = (feat_per_sample * feat_weights).sum() / feat_weights.sum().clamp_min(1e-6)

        if kd_mask.any():
            temp = max(self.kd_temp, 0.5)
            s_log_prob = F.log_softmax(student_logits[kd_mask] / temp, dim=-1)
            t_soft_prob = F.softmax(teacher_logits[kd_mask].detach() / temp, dim=-1)
            kd_loss = F.kl_div(s_log_prob, t_soft_prob, reduction="batchmean") * (temp * temp)
        else:
            kd_loss = zero

        return feat_loss, kd_loss

    def forward(
        self,
        drugs,
        targets,
        pairs,
        subgraphs=None,
        labels: Optional[torch.Tensor] = None,
    ):
        batch_drugs = Batch.from_data_list(drugs[pairs[:, 0]])
        batch_targets = targets[pairs[:, 1]]
        num_graphs = int(batch_targets.size(0))
        device = batch_targets.device

        atom_states, drug_global = self.drug_encoder(batch_drugs, num_graphs=num_graphs)
        residue_states, residue_mask, scale_weights, scale_alpha, target_global = (
            self.target_encoder(batch_targets)
        )
        joint_attention, atom_attention, residue_attention, temperature = (
            self.atom_residue_interaction(
                atom_states,
                batch_drugs.batch,
                residue_states,
                residue_mask,
            )
        )

        joint_drug = global_add_pool(
            atom_states * atom_attention.unsqueeze(-1),
            batch_drugs.batch,
            size=num_graphs,
        )
        joint_target = (residue_states * residue_attention.unsqueeze(-1)).sum(dim=1)
        drug_repr = self.joint_drug_projection(torch.cat([joint_drug, drug_global], dim=-1))
        target_repr = self.joint_target_projection(torch.cat([joint_target, target_global], dim=-1))
        pair_repr = self.pair_encoder(self.pair_features(drug_repr, target_repr))
        pair_logits = self.pair_predictor(pair_repr)

        # Virtual subgraph branch (always computed; used when real subgraph is unavailable)
        virtual_subgraph_repr = self.virtual_subgraph_gen(drug_repr, target_repr, pair_repr)
        student_logits, student_gate = self.fuse_and_score(pair_repr, virtual_subgraph_repr)

        # Availability-driven routing: use real subgraph when provided, else fall back to virtual subgraph
        if subgraphs is not None:
            real_subgraph_repr = self.subgraph_encoder(subgraphs)
            has_evidence = torch.ones((num_graphs,), dtype=torch.bool, device=device)
            subgraph_logits = self.subgraph_predictor(real_subgraph_repr)
            teacher_logits, teacher_gate = self.fuse_and_score(pair_repr, real_subgraph_repr)
            if self.training:
                feat_distill_loss, kd_loss = self.compute_guidance_losses(
                    virtual_sub_repr=virtual_subgraph_repr,
                    real_sub_repr=real_subgraph_repr,
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    labels=labels,
                )
            else:
                feat_distill_loss = pair_repr.sum() * 0.0
                kd_loss = pair_repr.sum() * 0.0
            main_logits = teacher_logits
            active_gate = teacher_gate
        else:
            has_evidence = torch.zeros((num_graphs,), dtype=torch.bool, device=device)
            subgraph_logits = pair_repr.new_zeros((num_graphs, 2))
            teacher_logits = student_logits
            teacher_gate = student_gate
            feat_distill_loss = pair_repr.sum() * 0.0
            kd_loss = pair_repr.sum() * 0.0
            main_logits = student_logits
            active_gate = student_gate

        gate_mean_scalar = active_gate.detach().mean()

        return {
            "main_logits": main_logits,
            "student_logits": student_logits,
            "teacher_logits": teacher_logits,
            "pair_logits": pair_logits,
            "subgraph_logits": subgraph_logits,
            "residual_gate": active_gate,
            "residual_alpha": gate_mean_scalar,
            "target_scale_weights": scale_weights,
            "target_scale_alpha": scale_alpha,
            "atom_residue_attention": joint_attention,
            "drug_atom_attention": atom_attention,
            "target_residue_attention": residue_attention,
            "drug_node_batch": batch_drugs.batch,
            "target_residue_mask": residue_mask,
            "interaction_temperature": temperature,
            "has_subgraph_evidence": has_evidence,
            "feat_distill_loss": feat_distill_loss,
            "kd_loss": kd_loss,
        }
