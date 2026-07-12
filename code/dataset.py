from __future__ import annotations

import os
import warnings
from typing import Iterable, Optional

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset


DEFAULT_EDGE_ATTR_DIM = 12


class BrainPenData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "secondary_edge_index":
            if hasattr(self, "secondary_x"):
                return int(self.secondary_x.size(0))
            return 0
        return super().__inc__(key, value, *args, **kwargs)


class BrainPenDataset(InMemoryDataset):
    """
    Dataset that bundles tokenized 1D SMILES inputs, a 2D molecular graph,
    and precomputed 3D embeddings for brain-penetration prediction.
    """

    def __init__(
        self,
        root: str,
        dataset: str,
        compound_ids: Iterable[int],
        labels: Iterable[float],
        smile_graph: dict[int, tuple],
        secondary_smile_graph: Optional[dict[int, tuple]] = None,
        smiles_tokens: Optional[dict[int, dict[str, Iterable[int]]]] = None,
        unimol2_embeddings: Optional[dict[int, Iterable[float]]] = None,
        descriptor_features: Optional[dict[int, Iterable[float]]] = None,
        fingerprint_features: Optional[dict[int, Iterable[float]]] = None,
        smiles_embeddings: Optional[dict[int, Iterable[float]]] = None,
        transform=None,
        pre_transform=None,
    ):
        self.dataset = dataset
        self.compound_ids = list(compound_ids)
        self.labels = list(labels)
        self.smile_graph = smile_graph
        self.secondary_smile_graph = secondary_smile_graph or {}
        self.smiles_tokens = smiles_tokens or {}
        self.smiles_embeddings = smiles_embeddings or {}
        self.unimol2_embeddings = unimol2_embeddings or {}
        self.descriptor_features = descriptor_features or {}
        self.fingerprint_features = fingerprint_features or {}
        super().__init__(root, transform, pre_transform)
        if not self._processed_exists():
            raise FileNotFoundError(f"Processed dataset was not created: {self.processed_paths[0]}")
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_dir(self):
        return self.root

    @property
    def processed_file_names(self):
        return [f"{self.dataset}.pt"]

    def _processed_exists(self):
        return bool(self.processed_paths) and os.path.exists(self.processed_paths[0])

    def _to_edge_index_tensor(self, edge_index):
        edge_index = np.array(edge_index, dtype=np.int64)
        if edge_index.size == 0:
            edge_index = edge_index.reshape(0, 2)
        return torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    def _to_edge_attr_tensor(self, edge_attr):
        if edge_attr is None:
            return torch.zeros((0, DEFAULT_EDGE_ATTR_DIM), dtype=torch.float)

        edge_attr = np.array(edge_attr, dtype=np.float32)
        if edge_attr.size == 0:
            edge_attr = edge_attr.reshape(0, DEFAULT_EDGE_ATTR_DIM)
        return torch.tensor(edge_attr, dtype=torch.float)

    def _token_tensors(self, tokenized_smiles):
        input_ids = torch.tensor(np.array(tokenized_smiles["input_ids"], dtype=np.int64), dtype=torch.long).view(1, -1)
        attention_mask = torch.tensor(
            np.array(tokenized_smiles["attention_mask"], dtype=np.int64),
            dtype=torch.long,
        ).view(1, -1)
        return input_ids, attention_mask

    def _token_view_tensors(self, tokenized_smiles):
        if "view_input_ids" not in tokenized_smiles or "view_attention_mask" not in tokenized_smiles:
            return None, None

        input_ids_views = torch.tensor(
            np.array(tokenized_smiles["view_input_ids"], dtype=np.int64),
            dtype=torch.long,
        )
        attention_mask_views = torch.tensor(
            np.array(tokenized_smiles["view_attention_mask"], dtype=np.int64),
            dtype=torch.long,
        )
        return input_ids_views, attention_mask_views

    def process(self):
        data_list = []
        for idx, compound_id in enumerate(self.compound_ids):
            label = float(self.labels[idx])
            graph = self.smile_graph.get(compound_id)
            secondary_graph = self.secondary_smile_graph.get(compound_id)
            tokenized_smiles = self.smiles_tokens.get(compound_id)
            llm_vector = self.smiles_embeddings.get(compound_id)
            unimol_vector = self.unimol2_embeddings.get(compound_id)
            descriptor_vector = self.descriptor_features.get(compound_id)
            fingerprint_vector = self.fingerprint_features.get(compound_id)

            if graph is None:
                warnings.warn(f"Missing graph for compound id {compound_id}. Skipping.")
                continue
            if self.secondary_smile_graph and secondary_graph is None:
                warnings.warn(f"Missing secondary graph for compound id {compound_id}. Skipping.")
                continue
            if tokenized_smiles is None and llm_vector is None:
                warnings.warn(f"Missing 1D modality for compound id {compound_id}. Skipping.")
                continue
            if unimol_vector is None:
                warnings.warn(f"Missing 3D modality for compound id {compound_id}. Skipping.")
                continue
            if descriptor_vector is None:
                warnings.warn(f"Missing descriptor modality for compound id {compound_id}. Skipping.")
                continue
            if self.fingerprint_features and fingerprint_vector is None:
                warnings.warn(f"Missing fingerprint modality for compound id {compound_id}. Skipping.")
                continue

            if len(graph) == 5:
                c_size, features, edge_index, edge_attr, pos2d = graph
            elif len(graph) == 4:
                c_size, features, edge_index, pos2d = graph
                edge_attr = None
            else:
                warnings.warn(f"Unexpected graph format for compound id {compound_id}. Skipping.")
                continue

            features = torch.tensor(np.array(features, dtype=np.float32), dtype=torch.float)
            edge_index = self._to_edge_index_tensor(edge_index)
            edge_attr = self._to_edge_attr_tensor(edge_attr)
            pos = torch.tensor(np.array(pos2d, dtype=np.float32), dtype=torch.float)

            data = BrainPenData(
                x=features,
                edge_index=edge_index,
                edge_attr=edge_attr,
                pos=pos,
                y=torch.FloatTensor([label]),
            )

            if secondary_graph is not None:
                if len(secondary_graph) == 5:
                    secondary_c_size, secondary_features, secondary_edge_index, secondary_edge_attr, secondary_pos2d = secondary_graph
                elif len(secondary_graph) == 4:
                    secondary_c_size, secondary_features, secondary_edge_index, secondary_pos2d = secondary_graph
                    secondary_edge_attr = None
                else:
                    warnings.warn(
                        f"Unexpected secondary graph format for compound id {compound_id}. Skipping."
                    )
                    continue

                data.secondary_x = torch.tensor(np.array(secondary_features, dtype=np.float32), dtype=torch.float)
                data.secondary_edge_index = self._to_edge_index_tensor(secondary_edge_index)
                data.secondary_edge_attr = self._to_edge_attr_tensor(secondary_edge_attr)
                data.secondary_pos = torch.tensor(np.array(secondary_pos2d, dtype=np.float32), dtype=torch.float)
                data.secondary_c_size = torch.LongTensor([secondary_c_size])

            if tokenized_smiles is not None:
                input_ids, attention_mask = self._token_tensors(tokenized_smiles)
                data.input_ids = input_ids
                data.attention_mask = attention_mask
                input_ids_views, attention_mask_views = self._token_view_tensors(tokenized_smiles)
                if input_ids_views is not None and attention_mask_views is not None:
                    data.input_ids_views = input_ids_views
                    data.attention_mask_views = attention_mask_views
                    data.smiles_view_count = torch.LongTensor([input_ids_views.size(0)])

            if llm_vector is not None:
                data.llm = torch.tensor(np.array(llm_vector, dtype=np.float32), dtype=torch.float)

            unimol_array = np.array(unimol_vector, dtype=np.float32)
            if unimol_array.ndim == 2:
                data.unimol2_views = torch.tensor(unimol_array, dtype=torch.float)
                data.unimol_view_count = torch.LongTensor([unimol_array.shape[0]])
                data.unimol2 = torch.tensor(unimol_array[0], dtype=torch.float)
            else:
                data.unimol2 = torch.tensor(unimol_array, dtype=torch.float)
            data.descriptor = torch.tensor(np.array(descriptor_vector, dtype=np.float32), dtype=torch.float)
            if fingerprint_vector is not None:
                data.fingerprint = torch.tensor(np.array(fingerprint_vector, dtype=np.float32), dtype=torch.float)
            data.c_size = torch.LongTensor([c_size])
            data.pipeline_version = torch.LongTensor([5 if secondary_graph is not None else 4])
            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        if not data_list:
            raise RuntimeError(
                f"No valid samples were built for dataset '{self.dataset}'. "
                "Check graph construction, tokenization, and embedding files."
            )

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
