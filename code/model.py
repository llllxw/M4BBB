import os
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, GlobalAttention, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import to_dense_batch
from transformers import AutoModel

from fingerprint_features import DEFAULT_ECFP_BITS, DEFAULT_MACCS_BITS, DEFAULT_RDK_BITS


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MOLFORMER_PATH = os.path.join(BASE_DIR, "models", "molformer", "MoLFormer-XL-both-10pct")
DEFAULT_CHEMBERTA3_PATH = os.path.join(
    BASE_DIR,
    "models",
    "chemberta",
    "DeepChem_ChemBERTa-100M-MLM",
)
DEFAULT_ROBERTA_ZINC_480M_PATH = os.path.join(BASE_DIR, "models", "roberta_zinc_480m")
DEFAULT_DESCRIPTOR_DIM = 26
DEFAULT_FINGERPRINT_DIM = DEFAULT_ECFP_BITS + DEFAULT_MACCS_BITS + DEFAULT_RDK_BITS
FINGERPRINT_FEATURE_SET_DIMS = {
    "combined": DEFAULT_FINGERPRINT_DIM,
    "ecfp": DEFAULT_ECFP_BITS,
    "maccs": DEFAULT_MACCS_BITS,
    "rdk": DEFAULT_RDK_BITS,
    "ecfp_maccs": DEFAULT_ECFP_BITS + DEFAULT_MACCS_BITS,
    "ecfp_rdk": DEFAULT_ECFP_BITS + DEFAULT_RDK_BITS,
    "maccs_rdk": DEFAULT_MACCS_BITS + DEFAULT_RDK_BITS,
}


def get_fingerprint_feature_dim(feature_set: str) -> int:
    if feature_set not in FINGERPRINT_FEATURE_SET_DIMS:
        raise ValueError(
            f"Unsupported fingerprint_feature_set: {feature_set}. "
            f"Expected one of {sorted(FINGERPRINT_FEATURE_SET_DIMS)}."
        )
    return FINGERPRINT_FEATURE_SET_DIMS[feature_set]


def select_fingerprint_feature_set(fingerprint_feat: torch.Tensor, feature_set: str) -> torch.Tensor:
    ecfp_end = DEFAULT_ECFP_BITS
    maccs_end = ecfp_end + DEFAULT_MACCS_BITS
    if feature_set == "combined":
        return fingerprint_feat
    if feature_set == "ecfp":
        return fingerprint_feat[..., :ecfp_end]
    if feature_set == "maccs":
        return fingerprint_feat[..., ecfp_end:maccs_end]
    if feature_set == "rdk":
        return fingerprint_feat[..., maccs_end:]
    if feature_set == "ecfp_maccs":
        return fingerprint_feat[..., :maccs_end]
    if feature_set == "ecfp_rdk":
        return torch.cat([fingerprint_feat[..., :ecfp_end], fingerprint_feat[..., maccs_end:]], dim=-1)
    if feature_set == "maccs_rdk":
        return fingerprint_feat[..., ecfp_end:]
    raise ValueError(
        f"Unsupported fingerprint_feature_set: {feature_set}. "
        f"Expected one of {sorted(FINGERPRINT_FEATURE_SET_DIMS)}."
    )


def build_mlp(input_dim, hidden_dim, output_dim, dropout):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


class MoLFormerEncoder(nn.Module):
    def __init__(
        self,
        model_name_or_path=DEFAULT_MOLFORMER_PATH,
        pool="cls",
        trainable=True,
    ):
        super().__init__()
        self.pool = pool
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=True,
            deterministic_eval=True,
        )
        self.output_dim = self.encoder.config.hidden_size
        if not trainable:
            self.encoder.requires_grad_(False)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        if self.pool == "cls":
            return outputs.last_hidden_state[:, 0]
        if self.pool == "pooler":
            return outputs.pooler_output
        if self.pool == "mean":
            mask = attention_mask.unsqueeze(-1).type_as(outputs.last_hidden_state)
            masked = outputs.last_hidden_state * mask
            denom = mask.sum(dim=1).clamp(min=1.0)
            return masked.sum(dim=1) / denom
        raise ValueError(f"Unsupported smiles pooling mode: {self.pool}")


class ChemBERTaEncoder(nn.Module):
    def __init__(
        self,
        model_name_or_path=DEFAULT_CHEMBERTA3_PATH,
        pool="cls",
        trainable=True,
    ):
        super().__init__()
        self.pool = pool
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        self.output_dim = self.encoder.config.hidden_size
        if not trainable:
            self.encoder.requires_grad_(False)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        if self.pool == "cls":
            return outputs.last_hidden_state[:, 0]
        if self.pool == "pooler":
            pooler_output = getattr(outputs, "pooler_output", None)
            if pooler_output is None:
                raise ValueError("ChemBERTa-3 does not expose pooler_output. Use smiles_pool='cls' or 'mean'.")
            return pooler_output
        if self.pool == "mean":
            mask = attention_mask.unsqueeze(-1).type_as(outputs.last_hidden_state)
            masked = outputs.last_hidden_state * mask
            denom = mask.sum(dim=1).clamp(min=1.0)
            return masked.sum(dim=1) / denom
        raise ValueError(f"Unsupported smiles pooling mode: {self.pool}")


class RobertaZincEncoder(nn.Module):
    def __init__(
        self,
        model_name_or_path=DEFAULT_ROBERTA_ZINC_480M_PATH,
        pool="mean",
        trainable=True,
    ):
        super().__init__()
        self.pool = pool
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        self.output_dim = self.encoder.config.hidden_size
        if not trainable:
            self.encoder.requires_grad_(False)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        if self.pool == "cls":
            return outputs.last_hidden_state[:, 0]
        if self.pool == "pooler":
            pooler_output = getattr(outputs, "pooler_output", None)
            if pooler_output is None:
                raise ValueError("roberta_zinc_480m does not expose pooler_output. Use smiles_pool='cls' or 'mean'.")
            return pooler_output
        if self.pool == "mean":
            mask = attention_mask.unsqueeze(-1).type_as(outputs.last_hidden_state)
            masked = outputs.last_hidden_state * mask
            denom = mask.sum(dim=1).clamp(min=1.0)
            return masked.sum(dim=1) / denom
        raise ValueError(f"Unsupported smiles pooling mode: {self.pool}")


class GINEEncoder(nn.Module):
    def __init__(
        self,
        node_dim=78,
        edge_dim=12,
        hidden_dim=192,
        num_layers=4,
        jk_mode="cat",
        readout="attn+mean+max",
        use_virtual_node=True,
        virtual_node_dropout=None,
        dropout=0.15,
    ):
        super().__init__()
        if jk_mode != "cat":
            raise ValueError(f"Only jk_mode='cat' is supported, got: {jk_mode}")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.jk_mode = jk_mode
        self.dropout = dropout
        self.use_virtual_node = use_virtual_node
        self.virtual_node_dropout = dropout if virtual_node_dropout is None else virtual_node_dropout
        self.readout_modes = self._normalize_readout(readout)

        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            conv_mlp = build_mlp(hidden_dim, hidden_dim, hidden_dim, dropout)
            self.convs.append(GINEConv(conv_mlp, edge_dim=hidden_dim))
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        self.virtualnode_embedding = None
        self.virtualnode_mlps = nn.ModuleList()
        if self.use_virtual_node:
            self.virtualnode_embedding = nn.Embedding(1, hidden_dim)
            nn.init.constant_(self.virtualnode_embedding.weight.data, 0)
            for _ in range(num_layers - 1):
                self.virtualnode_mlps.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.LayerNorm(hidden_dim),
                        nn.Dropout(self.virtual_node_dropout),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(self.virtual_node_dropout),
                    )
                )

        self.jk_dim = hidden_dim * num_layers
        self.attn_pool = None
        if "attn" in self.readout_modes:
            gate_nn = nn.Sequential(
                nn.Linear(self.jk_dim, self.jk_dim // 2),
                nn.GELU(),
                nn.Linear(self.jk_dim // 2, 1),
            )
            self.attn_pool = GlobalAttention(gate_nn=gate_nn)

        self.output_dim = self.jk_dim * len(self.readout_modes)

    @staticmethod
    def _normalize_readout(readout):
        if isinstance(readout, str):
            parts = [part.strip() for part in readout.split("+") if part.strip()]
        elif isinstance(readout, Sequence):
            parts = [str(part).strip() for part in readout if str(part).strip()]
        else:
            raise TypeError("readout must be a string or sequence of strings")

        valid = {"attn", "mean", "max"}
        invalid = [part for part in parts if part not in valid]
        if invalid:
            raise ValueError(f"Unsupported readout modes: {invalid}")
        if not parts:
            raise ValueError("At least one readout mode must be provided")
        return parts

    def _pool(self, x, batch):
        pooled = []
        for mode in self.readout_modes:
            if mode == "attn":
                pooled.append(self.attn_pool(x, batch))
            elif mode == "mean":
                pooled.append(global_mean_pool(x, batch))
            elif mode == "max":
                pooled.append(global_max_pool(x, batch))
        return torch.cat(pooled, dim=-1)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        virtual_node = None
        if self.use_virtual_node:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            virtual_node = self.virtualnode_embedding(
                torch.zeros(num_graphs, dtype=torch.long, device=x.device)
            )

        layer_outputs = []
        for layer_idx, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if virtual_node is not None:
                x = x + virtual_node[batch]
            residual = x
            x = conv(x, edge_index, edge_attr)
            x = norm(x)
            x = F.gelu(x + residual)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outputs.append(x)

            if virtual_node is not None and layer_idx < self.num_layers - 1:
                virtual_update = global_add_pool(x, batch) + virtual_node
                virtual_node = virtual_node + self.virtualnode_mlps[layer_idx](virtual_update)

        if self.jk_mode == "cat":
            x = torch.cat(layer_outputs, dim=-1)

        return self._pool(x, batch)


class GraphGPSLayer(nn.Module):
    def __init__(self, hidden_dim=192, edge_dim=192, num_heads=4, dropout=0.15):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"GraphGPSLayer requires hidden_dim divisible by num_heads, got hidden_dim={hidden_dim}, num_heads={num_heads}"
            )
        self.dropout = dropout
        self.local_conv = GINEConv(build_mlp(hidden_dim, hidden_dim, hidden_dim, dropout), edge_dim=edge_dim)
        self.local_norm = nn.BatchNorm1d(hidden_dim)
        self.global_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        residual = x
        local_out = self.local_conv(x, edge_index, edge_attr)
        local_out = self.local_norm(local_out)
        local_out = F.gelu(local_out)

        dense_x, mask = to_dense_batch(x, batch)
        attn_out, _ = self.global_attn(
            query=dense_x,
            key=dense_x,
            value=dense_x,
            key_padding_mask=~mask,
            need_weights=False,
        )
        global_out = attn_out[mask]

        x = residual + F.dropout(local_out, p=self.dropout, training=self.training)
        x = x + F.dropout(global_out, p=self.dropout, training=self.training)
        x = self.attn_norm(x)

        ffn_residual = x
        x = self.ffn(x)
        x = ffn_residual + F.dropout(x, p=self.dropout, training=self.training)
        x = self.ffn_norm(x)
        return x


class GraphGPSEncoder(nn.Module):
    def __init__(
        self,
        node_dim=78,
        edge_dim=12,
        hidden_dim=192,
        num_layers=4,
        jk_mode="cat",
        readout="attn+mean+max",
        use_virtual_node=False,
        virtual_node_dropout=None,
        dropout=0.15,
        global_attn_heads=4,
    ):
        super().__init__()
        if jk_mode != "cat":
            raise ValueError(f"Only jk_mode='cat' is supported, got: {jk_mode}")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.jk_mode = jk_mode
        self.dropout = dropout
        self.use_virtual_node = use_virtual_node
        self.virtual_node_dropout = dropout if virtual_node_dropout is None else virtual_node_dropout
        self.readout_modes = self._normalize_readout(readout)

        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GraphGPSLayer(
                    hidden_dim=hidden_dim,
                    edge_dim=hidden_dim,
                    num_heads=global_attn_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.virtualnode_embedding = None
        self.virtualnode_mlps = nn.ModuleList()
        if self.use_virtual_node:
            self.virtualnode_embedding = nn.Embedding(1, hidden_dim)
            nn.init.constant_(self.virtualnode_embedding.weight.data, 0)
            for _ in range(num_layers - 1):
                self.virtualnode_mlps.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.LayerNorm(hidden_dim),
                        nn.Dropout(self.virtual_node_dropout),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(self.virtual_node_dropout),
                    )
                )

        self.jk_dim = hidden_dim * num_layers
        self.attn_pool = None
        if "attn" in self.readout_modes:
            gate_nn = nn.Sequential(
                nn.Linear(self.jk_dim, self.jk_dim // 2),
                nn.GELU(),
                nn.Linear(self.jk_dim // 2, 1),
            )
            self.attn_pool = GlobalAttention(gate_nn=gate_nn)

        self.output_dim = self.jk_dim * len(self.readout_modes)

    @staticmethod
    def _normalize_readout(readout):
        if isinstance(readout, str):
            parts = [part.strip() for part in readout.split("+") if part.strip()]
        elif isinstance(readout, Sequence):
            parts = [str(part).strip() for part in readout if str(part).strip()]
        else:
            raise TypeError("readout must be a string or sequence of strings")

        valid = {"attn", "mean", "max"}
        invalid = [part for part in parts if part not in valid]
        if invalid:
            raise ValueError(f"Unsupported readout modes: {invalid}")
        if not parts:
            raise ValueError("At least one readout mode must be provided")
        return parts

    def _pool(self, x, batch):
        pooled = []
        for mode in self.readout_modes:
            if mode == "attn":
                pooled.append(self.attn_pool(x, batch))
            elif mode == "mean":
                pooled.append(global_mean_pool(x, batch))
            elif mode == "max":
                pooled.append(global_max_pool(x, batch))
        return torch.cat(pooled, dim=-1)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        virtual_node = None
        if self.use_virtual_node:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            virtual_node = self.virtualnode_embedding(
                torch.zeros(num_graphs, dtype=torch.long, device=x.device)
            )

        layer_outputs = []
        for layer_idx, layer in enumerate(self.layers):
            if virtual_node is not None:
                x = x + virtual_node[batch]
            x = layer(x, edge_index, edge_attr, batch)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outputs.append(x)

            if virtual_node is not None and layer_idx < self.num_layers - 1:
                virtual_update = global_add_pool(x, batch) + virtual_node
                virtual_node = virtual_node + self.virtualnode_mlps[layer_idx](virtual_update)

        if self.jk_mode == "cat":
            x = torch.cat(layer_outputs, dim=-1)

        return self._pool(x, batch)


class LinearAttentionBlock(nn.Module):
    def __init__(self, hidden_dim=192, dropout=0.15):
        super().__init__()
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _phi(x):
        return F.elu(x) + 1.0

    def forward(self, x, batch):
        dense_x, mask = to_dense_batch(x, batch)
        q = self._phi(self.q_proj(dense_x))
        k = self._phi(self.k_proj(dense_x))
        v = self.v_proj(dense_x)

        mask_float = mask.unsqueeze(-1).type_as(q)
        q = q * mask_float
        k = k * mask_float
        v = v * mask_float

        kv = torch.einsum("bnh,bnm->bhm", k, v)
        k_sum = k.sum(dim=1)
        denom = torch.einsum("bnh,bh->bn", q, k_sum).clamp(min=1e-6).unsqueeze(-1)
        attn = torch.einsum("bnh,bhm->bnm", q, kv) / denom
        attn = self.out_proj(attn)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        dense_out = self.norm(dense_x + attn)
        return dense_out[mask]


class CoAtGINLayer(nn.Module):
    def __init__(self, hidden_dim=192, edge_dim=192, num_hops=3, dropout=0.15):
        super().__init__()
        self.num_hops = num_hops
        self.dropout = dropout
        self.local_conv = GINEConv(build_mlp(hidden_dim, hidden_dim, hidden_dim, dropout), edge_dim=edge_dim)
        self.local_norm = nn.BatchNorm1d(hidden_dim)
        self.global_attn = LinearAttentionBlock(hidden_dim=hidden_dim, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        local = x
        for _ in range(self.num_hops):
            local_residual = local
            local = self.local_conv(local, edge_index, edge_attr)
            local = self.local_norm(local)
            local = F.gelu(local + local_residual)
            local = F.dropout(local, p=self.dropout, training=self.training)

        x = self.global_attn(local, batch)
        ffn_residual = x
        x = self.ffn(x)
        x = ffn_residual + F.dropout(x, p=self.dropout, training=self.training)
        x = self.ffn_norm(x)
        return x


class CoAtGINEncoder(nn.Module):
    def __init__(
        self,
        node_dim=78,
        edge_dim=12,
        hidden_dim=192,
        num_layers=4,
        jk_mode="cat",
        readout="attn+mean+max",
        use_virtual_node=True,
        virtual_node_dropout=None,
        dropout=0.15,
        num_hops=3,
    ):
        super().__init__()
        if jk_mode != "cat":
            raise ValueError(f"Only jk_mode='cat' is supported, got: {jk_mode}")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.jk_mode = jk_mode
        self.dropout = dropout
        self.use_virtual_node = use_virtual_node
        self.virtual_node_dropout = dropout if virtual_node_dropout is None else virtual_node_dropout
        self.readout_modes = self._normalize_readout(readout)

        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                CoAtGINLayer(
                    hidden_dim=hidden_dim,
                    edge_dim=hidden_dim,
                    num_hops=num_hops,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.virtualnode_embedding = None
        self.virtualnode_mlps = nn.ModuleList()
        if self.use_virtual_node:
            self.virtualnode_embedding = nn.Embedding(1, hidden_dim)
            nn.init.constant_(self.virtualnode_embedding.weight.data, 0)
            for _ in range(num_layers - 1):
                self.virtualnode_mlps.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.LayerNorm(hidden_dim),
                        nn.Dropout(self.virtual_node_dropout),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(self.virtual_node_dropout),
                    )
                )

        self.jk_dim = hidden_dim * num_layers
        self.attn_pool = None
        if "attn" in self.readout_modes:
            gate_nn = nn.Sequential(
                nn.Linear(self.jk_dim, self.jk_dim // 2),
                nn.GELU(),
                nn.Linear(self.jk_dim // 2, 1),
            )
            self.attn_pool = GlobalAttention(gate_nn=gate_nn)

        self.output_dim = self.jk_dim * len(self.readout_modes)

    @staticmethod
    def _normalize_readout(readout):
        if isinstance(readout, str):
            parts = [part.strip() for part in readout.split("+") if part.strip()]
        elif isinstance(readout, Sequence):
            parts = [str(part).strip() for part in readout if str(part).strip()]
        else:
            raise TypeError("readout must be a string or sequence of strings")

        valid = {"attn", "mean", "max"}
        invalid = [part for part in parts if part not in valid]
        if invalid:
            raise ValueError(f"Unsupported readout modes: {invalid}")
        if not parts:
            raise ValueError("At least one readout mode must be provided")
        return parts

    def _pool(self, x, batch):
        pooled = []
        for mode in self.readout_modes:
            if mode == "attn":
                pooled.append(self.attn_pool(x, batch))
            elif mode == "mean":
                pooled.append(global_mean_pool(x, batch))
            elif mode == "max":
                pooled.append(global_max_pool(x, batch))
        return torch.cat(pooled, dim=-1)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        virtual_node = None
        if self.use_virtual_node:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            virtual_node = self.virtualnode_embedding(
                torch.zeros(num_graphs, dtype=torch.long, device=x.device)
            )

        layer_outputs = []
        for layer_idx, layer in enumerate(self.layers):
            if virtual_node is not None:
                x = x + virtual_node[batch]
            x = layer(x, edge_index, edge_attr, batch)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outputs.append(x)

            if virtual_node is not None and layer_idx < self.num_layers - 1:
                virtual_update = global_add_pool(x, batch) + virtual_node
                virtual_node = virtual_node + self.virtualnode_mlps[layer_idx](virtual_update)

        if self.jk_mode == "cat":
            x = torch.cat(layer_outputs, dim=-1)

        return self._pool(x, batch)


def build_graph_encoder(
    backbone="coatgin",
    node_dim=78,
    edge_dim=12,
    hidden_dim=192,
    num_layers=4,
    readout="attn+mean+max",
    dropout=0.15,
    virtual_node_dropout=None,
):
    if backbone == "gine":
        return GINEEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            readout=readout,
            use_virtual_node=False,
            virtual_node_dropout=virtual_node_dropout,
            dropout=dropout,
        )
    if backbone == "gine-vn":
        return GINEEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            readout=readout,
            use_virtual_node=True,
            virtual_node_dropout=virtual_node_dropout,
            dropout=dropout,
        )
    if backbone == "graphgps-gine":
        return GraphGPSEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            readout=readout,
            use_virtual_node=False,
            virtual_node_dropout=virtual_node_dropout,
            dropout=dropout,
        )
    if backbone == "coatgin":
        return CoAtGINEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            readout=readout,
            use_virtual_node=True,
            virtual_node_dropout=virtual_node_dropout,
            dropout=dropout,
            num_hops=3,
        )
    raise ValueError(f"Unsupported graph backbone: {backbone}")


class SimpleGatedFusion(nn.Module):
    def __init__(self, input_dims, fused_dim=256, dropout=0.15):
        super().__init__()
        self.fused_dim = fused_dim
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, fused_dim),
                    nn.GELU(),
                    nn.LayerNorm(fused_dim),
                    nn.Dropout(dropout),
                )
                for input_dim in input_dims
            ]
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(fused_dim * len(input_dims)),
            nn.Linear(fused_dim * len(input_dims), fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, len(input_dims)),
        )

    def forward(self, *modalities):
        projected = [proj(modality) for proj, modality in zip(self.projections, modalities)]
        gate_logits = self.gate(torch.cat(projected, dim=-1))
        gate_weights = torch.softmax(gate_logits, dim=-1)
        stacked = torch.stack(projected, dim=1)
        fused = (stacked * gate_weights.unsqueeze(-1)).sum(dim=1)
        return fused, gate_weights


class FlatConcatFusion(nn.Module):
    def __init__(self, input_dims, fused_dim=256, dropout=0.15):
        super().__init__()
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, fused_dim),
                    nn.GELU(),
                    nn.LayerNorm(fused_dim),
                    nn.Dropout(dropout),
                )
                for input_dim in input_dims
            ]
        )
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(fused_dim * len(input_dims)),
            nn.Linear(fused_dim * len(input_dims), fused_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim * 2, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
        )

    def forward(self, *modalities):
        projected = [proj(modality) for proj, modality in zip(self.projections, modalities)]
        fused = self.fusion_mlp(torch.cat(projected, dim=-1))
        return fused, None


class StructuralBackboneFusion(nn.Module):
    def __init__(
        self,
        graph_input_dim,
        smiles_input_dim,
        unimol_input_dim,
        shared_dim=256,
        dropout=0.15,
        cross_modal_mode="vector_interaction",
        use_3d=True,
        three_d_fusion_mode="gated",
    ):
        super().__init__()
        self.shared_dim = shared_dim
        self.cross_modal_mode = cross_modal_mode
        self.use_3d = bool(use_3d)
        self.three_d_fusion_mode = str(three_d_fusion_mode)

        self.proj_g = nn.Sequential(
            nn.Linear(graph_input_dim, shared_dim),
            nn.GELU(),
            nn.LayerNorm(shared_dim),
            nn.Dropout(dropout),
        )
        self.proj_s = nn.Sequential(
            nn.Linear(smiles_input_dim, shared_dim),
            nn.GELU(),
            nn.LayerNorm(shared_dim),
            nn.Dropout(dropout),
        )
        self.proj_3 = nn.Sequential(
            nn.Linear(unimol_input_dim, shared_dim),
            nn.GELU(),
            nn.LayerNorm(shared_dim),
            nn.Dropout(dropout),
        )
        if cross_modal_mode == "token_attention":
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=shared_dim,
                num_heads=4,
                dropout=dropout,
                batch_first=True,
            )
            self.interaction_mlp = None
        elif cross_modal_mode == "vector_interaction":
            self.cross_attention = None
            self.interaction_mlp = nn.Sequential(
                nn.LayerNorm(shared_dim * 4),
                nn.Linear(shared_dim * 4, shared_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(shared_dim * 2, shared_dim),
            )
        else:
            raise ValueError(
                f"Unsupported cross_modal_mode: {cross_modal_mode}. "
                "Expected 'token_attention' or 'vector_interaction'."
            )
        self.gs_norm = nn.LayerNorm(shared_dim)
        self.inject_gate = nn.Sequential(
            nn.LayerNorm(shared_dim * 2),
            nn.Linear(shared_dim * 2, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, 1),
        )
        self.concat_3d_proj = nn.Sequential(
            nn.LayerNorm(shared_dim * 2),
            nn.Linear(shared_dim * 2, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim),
        )
        self.struct_norm = nn.LayerNorm(shared_dim)

    @staticmethod
    def _vector_norm(x):
        if x is None:
            return None
        return torch.linalg.norm(x, dim=-1)

    def forward(self, graph_embed, smiles_embed, unimol_embed=None):
        h_g = self.proj_g(graph_embed)
        h_s = self.proj_s(smiles_embed)

        attention_summary = None
        if self.cross_modal_mode == "token_attention":
            attn_output, attn_weights = self.cross_attention(
                query=h_g.unsqueeze(1),
                key=h_s.unsqueeze(1),
                value=h_s.unsqueeze(1),
                need_weights=True,
            )
            interaction = attn_output.squeeze(1)
            attention_summary = attn_weights.mean(dim=(-1, -2))
        else:
            interaction = self.interaction_mlp(
                torch.cat([h_g, h_s, h_g * h_s, torch.abs(h_g - h_s)], dim=-1)
            )

        h_gs = self.gs_norm(h_g + interaction)
        if self.use_3d and unimol_embed is not None:
            h_3 = self.proj_3(unimol_embed)
            if self.three_d_fusion_mode == "gated":
                a_3 = torch.sigmoid(self.inject_gate(torch.cat([h_gs, h_3], dim=-1)))
                h_struct = self.struct_norm(h_gs + a_3 * h_3)
            elif self.three_d_fusion_mode == "concat":
                a_3 = torch.ones(h_gs.size(0), 1, device=h_gs.device, dtype=h_gs.dtype)
                h_struct = self.struct_norm(self.concat_3d_proj(torch.cat([h_gs, h_3], dim=-1)))
            else:
                raise ValueError(
                    f"Unsupported three_d_fusion_mode: {self.three_d_fusion_mode}. "
                    "Expected 'gated' or 'concat'."
                )
        else:
            h_3 = None
            a_3 = torch.zeros(h_gs.size(0), 1, device=h_gs.device, dtype=h_gs.dtype)
            h_struct = self.struct_norm(h_gs)

        diagnostics = {
            "a_3": a_3,
            "norm_h_struct": self._vector_norm(h_struct),
            "norm_h_3": self._vector_norm(h_3)
            if h_3 is not None
            else torch.zeros(h_struct.size(0), device=h_struct.device, dtype=h_struct.dtype),
        }
        if attention_summary is not None:
            diagnostics["attn_mean"] = attention_summary
        return h_struct, diagnostics


class PriorConditioner(nn.Module):
    def __init__(
        self,
        fingerprint_input_dim,
        descriptor_input_dim,
        shared_dim=256,
        descriptor_proj_dim=128,
        dropout=0.15,
        use_prior_conditioning=True,
        use_fp_residual=True,
        fp_modality_dropout_p=0.20,
    ):
        super().__init__()
        self.use_prior_conditioning = bool(use_prior_conditioning)
        self.use_fp_residual = bool(use_fp_residual)
        self.fp_modality_dropout_p = float(fp_modality_dropout_p)
        if not 0.0 <= self.fp_modality_dropout_p < 1.0:
            raise ValueError(
                f"fp_modality_dropout_p must be in [0, 1), got {self.fp_modality_dropout_p}"
            )

        self.fp_proj = nn.Sequential(
            nn.Linear(fingerprint_input_dim, shared_dim),
            nn.GELU(),
            nn.LayerNorm(shared_dim),
            nn.Dropout(dropout),
        )
        self.desc_proj = nn.Sequential(
            nn.Linear(descriptor_input_dim, descriptor_proj_dim),
            nn.GELU(),
            nn.LayerNorm(descriptor_proj_dim),
            nn.Dropout(dropout),
        )
        self.prior_mlp = nn.Sequential(
            nn.LayerNorm(shared_dim + descriptor_proj_dim),
            nn.Linear(shared_dim + descriptor_proj_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.LayerNorm(shared_dim),
        )
        self.gamma_beta = nn.Linear(shared_dim, shared_dim * 2)
        self.cond_norm = nn.LayerNorm(shared_dim)
        self.fp_residual_proj = nn.Sequential(
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.LayerNorm(shared_dim),
        )
        self.fp_gate = nn.Sequential(
            nn.LayerNorm(shared_dim * 2),
            nn.Linear(shared_dim * 2, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, 1),
        )
        self.output_norm = nn.LayerNorm(shared_dim)

    @staticmethod
    def _vector_norm(x):
        if x is None:
            return None
        return torch.linalg.norm(x, dim=-1)

    def _apply_fp_dropout(self, x):
        if (not self.training) or self.fp_modality_dropout_p <= 0.0:
            return x
        keep_prob = 1.0 - self.fp_modality_dropout_p
        keep_mask = (torch.rand(x.size(0), 1, device=x.device) < keep_prob).type_as(x)
        return x * keep_mask / keep_prob

    def forward(self, h_struct, fingerprint_embed=None, descriptor_embed=None):
        batch_size = h_struct.size(0)
        zeros = torch.zeros(batch_size, 1, device=h_struct.device, dtype=h_struct.dtype)
        if (not self.use_prior_conditioning) or fingerprint_embed is None or descriptor_embed is None:
            diagnostics = {
                "a_f": zeros,
                "norm_h_cond": self._vector_norm(h_struct),
                "norm_h_f": torch.zeros(batch_size, device=h_struct.device, dtype=h_struct.dtype),
            }
            return h_struct, diagnostics

        fp_input = self._apply_fp_dropout(fingerprint_embed)
        h_f = self.fp_proj(fp_input)
        h_d = self.desc_proj(descriptor_embed)
        h_prior = self.prior_mlp(torch.cat([h_f, h_d], dim=-1))
        gamma, beta = torch.chunk(self.gamma_beta(h_prior), 2, dim=-1)
        h_cond = self.cond_norm((1.0 + gamma) * h_struct + beta)

        if self.use_fp_residual:
            a_f = torch.sigmoid(self.fp_gate(torch.cat([h_struct, h_f], dim=-1)))
            h_cond = self.output_norm(h_cond + a_f * self.fp_residual_proj(h_f))
        else:
            a_f = zeros
            h_cond = self.output_norm(h_cond)

        diagnostics = {
            "a_f": a_f,
            "norm_h_cond": self._vector_norm(h_cond),
            "norm_h_f": self._vector_norm(h_f),
        }
        return h_cond, diagnostics


class HierarchicalFusionClassifier(nn.Module):
    def __init__(
        self,
        graph_input_dim,
        smiles_input_dim,
        unimol_input_dim,
        descriptor_embed_dim,
        fingerprint_embed_dim,
        descriptor_raw_dim,
        shared_dim=256,
        head_hidden_dim=256,
        dropout=0.15,
        use_3d=True,
        use_prior_conditioning=True,
        use_fp_residual=True,
        fp_modality_dropout_p=0.20,
        desc_raw_to_head=True,
        cross_modal_mode="vector_interaction",
        three_d_fusion_mode="gated",
        fingerprint_hier_mode="conditioning",
    ):
        super().__init__()
        self.desc_raw_to_head = bool(desc_raw_to_head)
        self.fingerprint_hier_mode = str(fingerprint_hier_mode)
        self.structural_fusion = StructuralBackboneFusion(
            graph_input_dim=graph_input_dim,
            smiles_input_dim=smiles_input_dim,
            unimol_input_dim=unimol_input_dim,
            shared_dim=shared_dim,
            dropout=dropout,
            cross_modal_mode=cross_modal_mode,
            use_3d=use_3d,
            three_d_fusion_mode=three_d_fusion_mode,
        )
        self.prior_conditioner = PriorConditioner(
            fingerprint_input_dim=fingerprint_embed_dim,
            descriptor_input_dim=descriptor_embed_dim,
            shared_dim=shared_dim,
            descriptor_proj_dim=128,
            dropout=dropout,
            use_prior_conditioning=use_prior_conditioning,
            use_fp_residual=use_fp_residual,
            fp_modality_dropout_p=fp_modality_dropout_p,
        )
        self.fp_head_proj = None
        head_input_dim = shared_dim + (descriptor_raw_dim if self.desc_raw_to_head else 0)
        if self.fingerprint_hier_mode == "late_concat":
            self.fp_head_proj = nn.Sequential(
                nn.Linear(fingerprint_embed_dim, shared_dim),
                nn.GELU(),
                nn.LayerNorm(shared_dim),
                nn.Dropout(dropout),
            )
            head_input_dim += shared_dim
        elif self.fingerprint_hier_mode != "conditioning":
            raise ValueError(
                f"Unsupported fingerprint_hier_mode: {self.fingerprint_hier_mode}. "
                "Expected 'conditioning' or 'late_concat'."
            )
        self.head = MLPHead(
            input_dim=head_input_dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
            out_dim=1,
        )

    def forward(
        self,
        graph_embed,
        smiles_embed,
        unimol_embed,
        descriptor_embed,
        descriptor_raw,
        fingerprint_embed=None,
    ):
        h_struct, struct_diag = self.structural_fusion(
            graph_embed=graph_embed,
            smiles_embed=smiles_embed,
            unimol_embed=unimol_embed,
        )
        if self.fingerprint_hier_mode == "conditioning":
            h_cond, prior_diag = self.prior_conditioner(
                h_struct=h_struct,
                fingerprint_embed=fingerprint_embed,
                descriptor_embed=descriptor_embed,
            )
        else:
            h_cond = h_struct
            zeros = torch.zeros(h_struct.size(0), 1, device=h_struct.device, dtype=h_struct.dtype)
            prior_diag = {
                "a_f": zeros,
                "norm_h_cond": torch.linalg.norm(h_cond, dim=-1),
                "norm_h_f": (
                    torch.linalg.norm(fingerprint_embed, dim=-1)
                    if fingerprint_embed is not None
                    else torch.zeros(h_struct.size(0), device=h_struct.device, dtype=h_struct.dtype)
                ),
            }
        if self.desc_raw_to_head:
            head_input = torch.cat([h_cond, descriptor_raw], dim=-1)
        else:
            head_input = h_cond
        if self.fp_head_proj is not None and fingerprint_embed is not None:
            head_input = torch.cat([head_input, self.fp_head_proj(fingerprint_embed)], dim=-1)
        logits = self.head(head_input)
        diagnostics = {
            "a_3": struct_diag["a_3"],
            "a_f": prior_diag["a_f"],
            "norm_h_struct": struct_diag["norm_h_struct"],
            "norm_h_cond": prior_diag["norm_h_cond"],
            "norm_h_f": prior_diag["norm_h_f"],
            "norm_h_3": struct_diag["norm_h_3"],
        }
        if "attn_mean" in struct_diag:
            diagnostics["attn_mean"] = struct_diag["attn_mean"]
        return logits, h_cond, diagnostics


class RelationalFusion(nn.Module):
    def __init__(
        self,
        input_dims,
        fused_dim=256,
        hidden_dim=None,
        dropout=0.15,
        use_unimol_pairs=False,
    ):
        super().__init__()
        self.fused_dim = fused_dim
        self.hidden_dim = fused_dim * 2 if hidden_dim is None else hidden_dim
        self.use_unimol_pairs = use_unimol_pairs
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, fused_dim),
                    nn.GELU(),
                    nn.LayerNorm(fused_dim),
                    nn.Dropout(dropout),
                )
                for input_dim in input_dims
            ]
        )

        # Prioritize relations around the strongest current branches:
        # smiles-graph, smiles-descriptor, graph-descriptor, optionally smiles-unimol.
        self.relation_pairs = [(0, 1), (0, 3), (1, 3)]
        if self.use_unimol_pairs:
            self.relation_pairs.append((0, 2))

        fusion_input_dim = fused_dim * (len(input_dims) + len(self.relation_pairs)) + len(self.relation_pairs)
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(fusion_input_dim),
            nn.Linear(fusion_input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
        )

    def forward(self, *modalities):
        projected = [proj(modality) for proj, modality in zip(self.projections, modalities)]
        diff_features = [torch.abs(projected[i] - projected[j]) for i, j in self.relation_pairs]
        sim_features = [
            F.cosine_similarity(projected[i], projected[j], dim=-1).unsqueeze(-1)
            for i, j in self.relation_pairs
        ]
        fusion_input = torch.cat(projected + diff_features + sim_features, dim=-1)
        fused = self.fusion_mlp(fusion_input)
        return fused, None


class MLPHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.15, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class DescriptorEncoder(nn.Module):
    def __init__(self, input_dim=DEFAULT_DESCRIPTOR_DIM, hidden_dim=128, out_dim=128, dropout=0.15):
        super().__init__()
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, descriptor):
        return self.net(descriptor)


class FingerprintEncoder(nn.Module):
    def __init__(self, input_dim=DEFAULT_FINGERPRINT_DIM, hidden_dim=512, out_dim=128, dropout=0.15):
        super().__init__()
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, fingerprint):
        return self.net(fingerprint)


class BrainPenetrationNet(nn.Module):
    def __init__(
        self,
        smiles_encoder_type="molformer",
        smiles_encoder_path=DEFAULT_MOLFORMER_PATH,
        smiles_pool="cls",
        smiles_trainable=True,
        smiles_modality_dropout=0.0,
        llm_input_dim=768,
        node_input_dim=78,
        edge_input_dim=12,
        graph_backbone="coatgin",
        graph_hidden_dim=192,
        graph_layers=4,
        graph_readout="attn+mean+max",
        use_secondary_graph_branch=False,
        secondary_node_input_dim=None,
        secondary_edge_input_dim=None,
        secondary_graph_backbone=None,
        secondary_graph_hidden_dim=None,
        secondary_graph_layers=None,
        secondary_graph_readout=None,
        virtual_node_dropout=None,
        use_unimol_branch=True,
        unimol_input_dim=768,
        descriptor_input_dim=DEFAULT_DESCRIPTOR_DIM,
        descriptor_hidden_dim=128,
        descriptor_out_dim=128,
        use_smiles_branch=True,
        use_graph_branch=True,
        use_descriptor_branch=True,
        use_descriptor_encoder=True,
        use_fingerprint_branch=False,
        fingerprint_branch_mode="combined",
        fingerprint_input_dim=DEFAULT_FINGERPRINT_DIM,
        fingerprint_hidden_dim=512,
        fingerprint_out_dim=128,
        fingerprint_representation="encoder",
        fingerprint_feature_set="combined",
        shared_dim=256,
        fusion_type="hierarchical",
        fusion_hidden_dim=None,
        use_relational_unimol_pairs=False,
        use_3d=True,
        use_prior_conditioning=True,
        use_fp_residual=True,
        fingerprint_hier_mode="conditioning",
        fp_modality_dropout_p=0.20,
        desc_raw_to_head=True,
        cross_modal_mode="vector_interaction",
        three_d_fusion_mode="gated",
        return_fusion_diagnostics=True,
        head_hidden_dim=256,
        dropout=0.15,
    ):
        super().__init__()
        self.llm_input_dim = llm_input_dim
        self.unimol_input_dim = unimol_input_dim
        self.use_unimol_branch = bool(use_unimol_branch)
        self.edge_input_dim = edge_input_dim
        self.descriptor_input_dim = descriptor_input_dim
        self.use_smiles_branch = bool(use_smiles_branch)
        self.use_graph_branch = bool(use_graph_branch)
        self.use_descriptor_branch = bool(use_descriptor_branch)
        self.use_descriptor_encoder = bool(use_descriptor_encoder)
        self.use_fingerprint_branch = bool(use_fingerprint_branch)
        self.use_secondary_graph_branch = bool(use_secondary_graph_branch)
        self.fingerprint_branch_mode = str(fingerprint_branch_mode)
        self.fingerprint_input_dim = fingerprint_input_dim
        self.fingerprint_representation = str(fingerprint_representation)
        self.fingerprint_feature_set = str(fingerprint_feature_set)
        self.selected_fingerprint_dim = get_fingerprint_feature_dim(self.fingerprint_feature_set)
        self.descriptor_out_dim = descriptor_out_dim
        self.fusion_type = "gated" if fusion_type == "gated_sum" else fusion_type
        self.smiles_encoder_type = smiles_encoder_type
        self.smiles_modality_dropout = float(smiles_modality_dropout)
        self.use_3d = bool(use_3d) and self.use_unimol_branch
        self.use_prior_conditioning = bool(use_prior_conditioning)
        self.use_fp_residual = bool(use_fp_residual)
        self.fp_modality_dropout_p = float(fp_modality_dropout_p)
        self.desc_raw_to_head = bool(desc_raw_to_head)
        self.cross_modal_mode = str(cross_modal_mode)
        self.return_fusion_diagnostics = bool(return_fusion_diagnostics)
        self.secondary_edge_input_dim = edge_input_dim if secondary_edge_input_dim is None else secondary_edge_input_dim
        if not 0.0 <= self.smiles_modality_dropout < 1.0:
            raise ValueError(
                f"smiles_modality_dropout must be in [0, 1), got {self.smiles_modality_dropout}"
            )
        if not 0.0 <= self.fp_modality_dropout_p < 1.0:
            raise ValueError(
                f"fp_modality_dropout_p must be in [0, 1), got {self.fp_modality_dropout_p}"
            )
        if self.fingerprint_branch_mode not in {"combined", "split"}:
            raise ValueError(
                f"Unsupported fingerprint_branch_mode: {self.fingerprint_branch_mode}. "
                "Expected 'combined' or 'split'."
            )
        if self.fingerprint_representation not in {"encoder", "raw"}:
            raise ValueError(
                f"Unsupported fingerprint_representation: {self.fingerprint_representation}. "
                "Expected 'encoder' or 'raw'."
            )
        if self.fingerprint_branch_mode == "split" and (
            self.fingerprint_feature_set != "combined" or self.fingerprint_representation != "encoder"
        ):
            raise ValueError(
                "fingerprint_branch_mode='split' currently requires "
                "fingerprint_feature_set='combined' and fingerprint_representation='encoder'."
            )

        if smiles_encoder_type == "molformer":
            self.smiles_encoder = MoLFormerEncoder(
                model_name_or_path=smiles_encoder_path,
                pool=smiles_pool,
                trainable=smiles_trainable,
            )
        elif smiles_encoder_type == "chemberta3":
            self.smiles_encoder = ChemBERTaEncoder(
                model_name_or_path=smiles_encoder_path,
                pool=smiles_pool,
                trainable=smiles_trainable,
            )
        elif smiles_encoder_type == "roberta_zinc_480m":
            self.smiles_encoder = RobertaZincEncoder(
                model_name_or_path=smiles_encoder_path,
                pool=smiles_pool,
                trainable=smiles_trainable,
            )
        else:
            raise ValueError(f"Unsupported smiles_encoder_type: {smiles_encoder_type}")
        self.graph_encoder = build_graph_encoder(
            backbone=graph_backbone,
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            hidden_dim=graph_hidden_dim,
            num_layers=graph_layers,
            readout=graph_readout,
            virtual_node_dropout=virtual_node_dropout,
            dropout=dropout,
        )
        self.secondary_graph_encoder = None
        if self.use_secondary_graph_branch:
            self.secondary_graph_encoder = build_graph_encoder(
                backbone=graph_backbone if secondary_graph_backbone is None else secondary_graph_backbone,
                node_dim=node_input_dim if secondary_node_input_dim is None else secondary_node_input_dim,
                edge_dim=self.secondary_edge_input_dim,
                hidden_dim=graph_hidden_dim if secondary_graph_hidden_dim is None else secondary_graph_hidden_dim,
                num_layers=graph_layers if secondary_graph_layers is None else secondary_graph_layers,
                readout=graph_readout if secondary_graph_readout is None else secondary_graph_readout,
                virtual_node_dropout=virtual_node_dropout,
                dropout=dropout,
            )
        self.descriptor_encoder = DescriptorEncoder(
            input_dim=descriptor_input_dim,
            hidden_dim=descriptor_hidden_dim,
            out_dim=descriptor_out_dim,
            dropout=dropout,
        )
        self.fingerprint_encoder = None
        self.ecfp_encoder = None
        self.maccs_encoder = None
        self.rdk_encoder = None
        if self.use_fingerprint_branch:
            if self.fingerprint_branch_mode == "combined" and self.fingerprint_representation == "encoder":
                self.fingerprint_encoder = FingerprintEncoder(
                    input_dim=self.selected_fingerprint_dim,
                    hidden_dim=fingerprint_hidden_dim,
                    out_dim=fingerprint_out_dim,
                    dropout=dropout,
                )
            elif self.fingerprint_branch_mode == "split":
                self.ecfp_encoder = FingerprintEncoder(
                    input_dim=DEFAULT_ECFP_BITS,
                    hidden_dim=fingerprint_hidden_dim,
                    out_dim=fingerprint_out_dim,
                    dropout=dropout,
                )
                self.maccs_encoder = FingerprintEncoder(
                    input_dim=DEFAULT_MACCS_BITS,
                    hidden_dim=max(fingerprint_hidden_dim // 2, fingerprint_out_dim),
                    out_dim=fingerprint_out_dim,
                    dropout=dropout,
                )
                self.rdk_encoder = FingerprintEncoder(
                    input_dim=DEFAULT_RDK_BITS,
                    hidden_dim=fingerprint_hidden_dim,
                    out_dim=fingerprint_out_dim,
                    dropout=dropout,
                )
        self.llm_fallback_proj = nn.Sequential(
            nn.Linear(llm_input_dim, self.smiles_encoder.output_dim),
            nn.GELU(),
            nn.LayerNorm(self.smiles_encoder.output_dim),
        )
        fusion_input_dims = [
            self.smiles_encoder.output_dim,
            self.graph_encoder.output_dim,
        ]
        if self.use_unimol_branch:
            fusion_input_dims.append(unimol_input_dim)
        fusion_input_dims.append(descriptor_out_dim)
        if self.use_secondary_graph_branch:
            fusion_input_dims.append(self.secondary_graph_encoder.output_dim)
        if self.use_fingerprint_branch:
            if self.fingerprint_branch_mode == "combined":
                if self.fingerprint_representation == "encoder":
                    fusion_input_dims.append(fingerprint_out_dim)
                else:
                    fusion_input_dims.append(self.selected_fingerprint_dim)
            else:
                fusion_input_dims.extend([fingerprint_out_dim, fingerprint_out_dim, fingerprint_out_dim])
        if self.fusion_type == "gated":
            self.fusion = SimpleGatedFusion(
                input_dims=tuple(fusion_input_dims),
                fused_dim=shared_dim,
                dropout=dropout,
            )
            self.hierarchical_fusion = None
        elif self.fusion_type == "relational":
            self.fusion = RelationalFusion(
                input_dims=tuple(fusion_input_dims),
                fused_dim=shared_dim,
                hidden_dim=fusion_hidden_dim,
                dropout=dropout,
                use_unimol_pairs=use_relational_unimol_pairs,
            )
            self.hierarchical_fusion = None
        elif self.fusion_type == "flat_concat":
            self.fusion = FlatConcatFusion(
                input_dims=tuple(fusion_input_dims),
                fused_dim=shared_dim,
                dropout=dropout,
            )
            self.hierarchical_fusion = None
        elif self.fusion_type == "hierarchical":
            if self.use_secondary_graph_branch:
                raise ValueError(
                    "fusion_type='hierarchical' currently supports only the main atom-graph branch. "
                    "Disable --use_secondary_graph_branch or switch to fusion_type='gated_sum'."
                )
            if self.fingerprint_branch_mode != "combined":
                raise ValueError(
                    "fusion_type='hierarchical' currently supports fingerprint_branch_mode='combined' only. "
                    "Use the combined fingerprint branch or switch back to fusion_type='gated_sum'."
                )
            self.fusion = None
            self.hierarchical_fusion = HierarchicalFusionClassifier(
                graph_input_dim=self.graph_encoder.output_dim,
                smiles_input_dim=self.smiles_encoder.output_dim,
                unimol_input_dim=unimol_input_dim,
                descriptor_embed_dim=descriptor_out_dim,
                fingerprint_embed_dim=(
                    fingerprint_out_dim if self.fingerprint_representation == "encoder" else self.selected_fingerprint_dim
                ),
                descriptor_raw_dim=descriptor_input_dim,
                shared_dim=shared_dim,
                head_hidden_dim=head_hidden_dim,
                dropout=dropout,
                use_3d=self.use_3d,
                use_prior_conditioning=self.use_prior_conditioning,
                use_fp_residual=self.use_fp_residual,
                fingerprint_hier_mode=fingerprint_hier_mode,
                fp_modality_dropout_p=self.fp_modality_dropout_p,
                desc_raw_to_head=self.desc_raw_to_head,
                cross_modal_mode=self.cross_modal_mode,
                three_d_fusion_mode=three_d_fusion_mode,
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {self.fusion_type}")

        self.classifier = None
        if self.fusion_type != "hierarchical":
            self.classifier = MLPHead(
                input_dim=shared_dim,
                hidden_dim=head_hidden_dim,
                dropout=dropout,
                out_dim=1,
            )
        self.last_gate_weights = None
        self.last_fusion_diagnostics = None

    @staticmethod
    def _zero_like_batch(batch_size, feature_dim, reference_tensor):
        return reference_tensor.new_zeros((batch_size, feature_dim))

    def _get_smiles_embedding(self, data):
        if hasattr(data, "input_ids") and hasattr(data, "attention_mask"):
            return self.smiles_encoder(data.input_ids, data.attention_mask)

        if hasattr(data, "llm"):
            llm_feat = data.llm
            if llm_feat.dim() == 1:
                llm_feat = llm_feat.view(-1, self.llm_input_dim)
            return self.llm_fallback_proj(llm_feat)

        raise AttributeError("Expected data.input_ids/data.attention_mask or legacy data.llm for the 1D modality.")

    def _encode_graph(self, x, edge_index, edge_attr, batch, encoder, edge_input_dim):
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, edge_input_dim)
        if edge_attr is None:
            edge_attr = torch.zeros(
                edge_index.size(1),
                edge_input_dim,
                device=x.device,
                dtype=x.dtype,
            )
        return encoder(x, edge_index, edge_attr, batch)

    def _get_graph_embedding(self, data):
        if not hasattr(data, "batch"):
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        else:
            batch = data.batch

        edge_attr = data.edge_attr if hasattr(data, "edge_attr") else None
        return self._encode_graph(data.x, data.edge_index, edge_attr, batch, self.graph_encoder, self.edge_input_dim)

    def _get_secondary_graph_embedding(self, data):
        if not self.use_secondary_graph_branch:
            return None
        if not hasattr(data, "secondary_x") or not hasattr(data, "secondary_edge_index"):
            raise AttributeError("Expected secondary graph fields for the auxiliary graph branch.")

        if hasattr(data, "secondary_x_batch"):
            batch = data.secondary_x_batch
        else:
            batch = torch.zeros(data.secondary_x.size(0), dtype=torch.long, device=data.secondary_x.device)
        edge_attr = data.secondary_edge_attr if hasattr(data, "secondary_edge_attr") else None
        return self._encode_graph(
            data.secondary_x,
            data.secondary_edge_index,
            edge_attr,
            batch,
            self.secondary_graph_encoder,
            self.secondary_edge_input_dim,
        )

    def _get_3d_embedding(self, data):
        if not self.use_unimol_branch:
            return None
        unimol_feat = data.unimol2
        if unimol_feat.dim() == 1:
            if unimol_feat.numel() % self.unimol_input_dim != 0:
                raise ValueError(
                    f"3D embedding size mismatch: got {unimol_feat.numel()} values, "
                    f"which is incompatible with unimol_input_dim={self.unimol_input_dim}. "
                    "If you are using real Uni-Mol embeddings, set `--unimol_input_dim` to the actual embedding size."
                )
            unimol_feat = unimol_feat.view(-1, self.unimol_input_dim)
        elif unimol_feat.size(-1) != self.unimol_input_dim:
            raise ValueError(
                f"3D embedding width mismatch: expected {self.unimol_input_dim}, got {unimol_feat.size(-1)}. "
                "Check the Uni-Mol embedding size and the `--unimol_input_dim` argument."
            )
        return unimol_feat

    def _get_descriptor_tensor(self, data):
        if not hasattr(data, "descriptor"):
            raise AttributeError("Expected data.descriptor for the descriptor modality.")

        descriptor_feat = data.descriptor
        if descriptor_feat.dim() == 1:
            if descriptor_feat.numel() % self.descriptor_input_dim != 0:
                raise ValueError(
                    f"Descriptor size mismatch: got {descriptor_feat.numel()} values, "
                    f"which is incompatible with descriptor_input_dim={self.descriptor_input_dim}."
                )
            descriptor_feat = descriptor_feat.view(-1, self.descriptor_input_dim)
        elif descriptor_feat.size(-1) != self.descriptor_input_dim:
            raise ValueError(
                f"Descriptor width mismatch: expected {self.descriptor_input_dim}, got {descriptor_feat.size(-1)}."
            )
        return descriptor_feat

    def _get_descriptor_embedding(self, data):
        return self.descriptor_encoder(self._get_descriptor_tensor(data))

    def _apply_modality_dropout(self, modality_embed, drop_prob):
        if (not self.training) or drop_prob <= 0.0:
            return modality_embed

        keep_prob = 1.0 - drop_prob
        keep_mask = (
            torch.rand(modality_embed.size(0), 1, device=modality_embed.device) < keep_prob
        ).type_as(modality_embed)
        return modality_embed * keep_mask / keep_prob

    def _split_fingerprint_tensor(self, fingerprint_feat):
        if fingerprint_feat.size(-1) != self.fingerprint_input_dim:
            raise ValueError(
                f"Fingerprint width mismatch: expected {self.fingerprint_input_dim}, got {fingerprint_feat.size(-1)}."
            )
        ecfp_end = DEFAULT_ECFP_BITS
        maccs_end = ecfp_end + DEFAULT_MACCS_BITS
        ecfp_feat = fingerprint_feat[..., :ecfp_end]
        maccs_feat = fingerprint_feat[..., ecfp_end:maccs_end]
        rdk_feat = fingerprint_feat[..., maccs_end:]
        return ecfp_feat, maccs_feat, rdk_feat

    def _get_fingerprint_embedding(self, data):
        if not self.use_fingerprint_branch:
            return []
        if not hasattr(data, "fingerprint"):
            raise AttributeError("Expected data.fingerprint for the fingerprint modality.")

        fingerprint_feat = data.fingerprint
        if fingerprint_feat.dim() == 1:
            if fingerprint_feat.numel() % self.fingerprint_input_dim != 0:
                raise ValueError(
                    f"Fingerprint size mismatch: got {fingerprint_feat.numel()} values, "
                    f"which is incompatible with fingerprint_input_dim={self.fingerprint_input_dim}."
                )
            fingerprint_feat = fingerprint_feat.view(-1, self.fingerprint_input_dim)
        elif fingerprint_feat.size(-1) != self.fingerprint_input_dim:
            raise ValueError(
                f"Fingerprint width mismatch: expected {self.fingerprint_input_dim}, got {fingerprint_feat.size(-1)}."
            )

        if self.fingerprint_branch_mode == "combined":
            selected_feat = select_fingerprint_feature_set(fingerprint_feat, self.fingerprint_feature_set)
            if self.fingerprint_representation == "raw":
                return [selected_feat]
            return [self.fingerprint_encoder(selected_feat)]

        ecfp_feat, maccs_feat, rdk_feat = self._split_fingerprint_tensor(fingerprint_feat)
        return [
            self.ecfp_encoder(ecfp_feat),
            self.maccs_encoder(maccs_feat),
            self.rdk_encoder(rdk_feat),
        ]

    def forward(self, data):
        descriptor_raw_full = self._get_descriptor_tensor(data)
        batch_size = descriptor_raw_full.size(0)

        if self.use_smiles_branch:
            smiles_embed = self._get_smiles_embedding(data)
        else:
            smiles_embed = self._zero_like_batch(
                batch_size,
                self.smiles_encoder.output_dim,
                descriptor_raw_full,
            )

        if self.use_graph_branch:
            graph_embed = self._get_graph_embedding(data)
        else:
            graph_embed = self._zero_like_batch(
                batch_size,
                self.graph_encoder.output_dim,
                descriptor_raw_full,
            )

        secondary_graph_embed = self._get_secondary_graph_embedding(data)
        unimol_embed = self._get_3d_embedding(data)

        if self.use_descriptor_branch:
            descriptor_raw = descriptor_raw_full
            if self.use_descriptor_encoder:
                descriptor_embed = self._get_descriptor_embedding(data)
            else:
                descriptor_embed = self._zero_like_batch(
                    batch_size,
                    self.descriptor_out_dim,
                    descriptor_raw_full,
                )
        else:
            descriptor_raw = self._zero_like_batch(
                batch_size,
                self.descriptor_input_dim,
                descriptor_raw_full,
            )
            descriptor_embed = self._zero_like_batch(
                batch_size,
                self.descriptor_out_dim,
                descriptor_raw_full,
            )

        smiles_embed = self._apply_modality_dropout(smiles_embed, self.smiles_modality_dropout)
        fingerprint_embeds = self._get_fingerprint_embedding(data)
        self.last_gate_weights = None
        self.last_fusion_diagnostics = None

        if self.fusion_type == "hierarchical":
            fingerprint_embed = fingerprint_embeds[0] if fingerprint_embeds else None
            logits, fused, diagnostics = self.hierarchical_fusion(
                graph_embed=graph_embed,
                smiles_embed=smiles_embed,
                unimol_embed=unimol_embed if self.use_3d else None,
                descriptor_embed=descriptor_embed,
                descriptor_raw=descriptor_raw,
                fingerprint_embed=fingerprint_embed,
            )
            if self.return_fusion_diagnostics:
                self.last_fusion_diagnostics = diagnostics
            return logits, fused

        fusion_inputs = [smiles_embed, graph_embed]
        if unimol_embed is not None:
            fusion_inputs.append(unimol_embed)
        fusion_inputs.append(descriptor_embed)
        if secondary_graph_embed is not None:
            fusion_inputs.append(secondary_graph_embed)
        fusion_inputs.extend(fingerprint_embeds)
        fused, gate_weights = self.fusion(*fusion_inputs)
        logits = self.classifier(fused)
        self.last_gate_weights = gate_weights
        if self.return_fusion_diagnostics and gate_weights is not None:
            self.last_fusion_diagnostics = {"gate_weights": gate_weights}
        return logits, fused
