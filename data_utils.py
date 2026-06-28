"""
Data utilities for molecular anomaly detection.
Supports MUTAG (via TUDataset), HIV (via OGB), and ZINC (via PyG).
Uses split-then-inject pattern to prevent data leakage.
"""

import torch
import numpy as np
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_undirected, remove_self_loops
from sklearn.model_selection import train_test_split
import os
from tqdm import tqdm
from config import Config


class MolecularAnomalyDataset:
    """
    Handles loading molecular datasets and generating pseudo-anomalies.
    Uses split-then-inject: first split, then inject anomalies into train only.
    For regression datasets (ZINC), injects into all splits for evaluation.
    """

    def __init__(self, dataset_name='MUTAG', root='./data', anomaly_ratio=0.1):
        self.dataset_name = dataset_name
        self.root = root
        self.anomaly_ratio = anomaly_ratio
        self.bond_type_map = {
            0: 0,  # SINGLE
            1: 1,  # DOUBLE
            2: 2,  # TRIPLE
            3: 3,  # AROMATIC
        }

    def load_dataset(self):
        """Load standard molecular dataset"""
        if self.dataset_name == 'MUTAG':
            dataset = TUDataset(root=self.root, name='MUTAG', use_edge_attr=True)
        elif self.dataset_name == 'HIV':
            dataset = self._load_hiv_ogb()
        elif self.dataset_name == 'ZINC':
            dataset = self._load_zinc()
        else:
            raise ValueError(f"Dataset {self.dataset_name} not yet supported")

        print(f"[Data] Loaded {self.dataset_name}: {len(dataset)} graphs")
        num_feat = getattr(self, '_num_features', None) or dataset.num_features
        num_edge_feat = getattr(self, '_num_edge_features', 'N/A')
        print(f"[Data] Feature dim: {num_feat}")
        print(f"[Data] Edge feature dim: {num_edge_feat}")

        return dataset

    def _load_zinc(self):
        """Load ZINC dataset from PyTorch Geometric (molecular regression dataset)"""
        from torch_geometric.datasets import ZINC

        print(f"[Data] Using PyG ZINC dataset (subset)")

        # Load all three splits and combine
        # ZINC subset provides ~10K train, ~1K val, ~1K test
        train_ds = ZINC(root=self.root, subset=True, split='train')
        val_ds = ZINC(root=self.root, subset=True, split='val')
        test_ds = ZINC(root=self.root, subset=True, split='test')

        # Combine into a single list
        processed_data = []
        num_atom_types = Config.ZINC_NUM_ATOM_TYPES

        for ds in [train_ds, val_ds, test_ds]:
            for i in range(len(ds)):
                data = ds[i].clone()

                # ── Node features ──────────────────────────────────────
                # ZINC returns x as LongTensor [N, 1] (atom type index).
                # One-hot encode to [N, 28] float for GNN consumption.
                if data.x is not None:
                    if data.x.dtype in (torch.int32, torch.int64):
                        # Integer atom types → one-hot encode
                        atom_indices = data.x.view(-1).long()
                        atom_indices = atom_indices.clamp(0, num_atom_types - 1)
                        data.x = torch.nn.functional.one_hot(
                            atom_indices, num_classes=num_atom_types
                        ).float()
                    elif data.x.dtype == torch.float32 and data.x.size(1) == 1:
                        # Float but single-column — treat as integer indices
                        atom_indices = data.x.view(-1).long().clamp(0, num_atom_types - 1)
                        data.x = torch.nn.functional.one_hot(
                            atom_indices, num_classes=num_atom_types
                        ).float()
                    else:
                        # Already multi-dim float (e.g. one-hot)
                        data.x = data.x.float()
                else:
                    # No node features — create dummy
                    num_nodes = data.edge_index.max().item() + 1 if data.edge_index.numel() > 0 else 1
                    data.x = torch.ones(num_nodes, num_atom_types, dtype=torch.float)

                # ── Edge features ──────────────────────────────────────
                # ZINC returns edge_attr as LongTensor with bond type indices [0-3]
                if data.edge_attr is not None:
                    if data.edge_attr.dim() == 1:
                        # [E] → [E, 1]
                        data.edge_attr = data.edge_attr.unsqueeze(1).long().clamp(0, 3)
                    elif data.edge_attr.dim() == 2:
                        if data.edge_attr.size(1) == 1:
                            data.edge_attr = data.edge_attr.long().clamp(0, 3)
                        elif data.edge_attr.size(1) > 1:
                            # Multi-column: take argmax or first column
                            data.edge_attr = data.edge_attr.argmax(dim=1, keepdim=True).long()
                    # Ensure long dtype
                    data.edge_attr = data.edge_attr.long().clamp(0, 3)
                else:
                    num_edges = data.edge_index.size(1)
                    data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)

                # ── Target ────────────────────────────────────────────
                # ZINC y is a scalar float (logP/solubility)
                if data.y.dim() == 0:
                    data.y = data.y.unsqueeze(0)
                # Keep as float — will be binarized later for anomaly/classification tasks
                data.y = data.y.float()

                processed_data.append(data)

        # Create a simple list-based dataset wrapper
        dataset = _ListDataset(processed_data)

        # Store feature dimensions
        if len(processed_data) > 0:
            self._num_features = processed_data[0].x.size(1)
            self._num_edge_features = 1

        print(f"[Data] ZINC combined: {len(processed_data)} graphs "
              f"(train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)})")

        return dataset

    def _load_hiv_ogb(self):
        """Load HIV dataset from OGB (ogbg-molhiv) — reliable download"""
        try:
            from ogb.graphproppred import PygGraphPropPredDataset

            # PyTorch 2.6 changed torch.load default to weights_only=True.
            # OGB's internal torch.load call doesn't pass weights_only=False,
            # so we must allowlist the PyG classes it serializes.
            try:
                from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
                from torch_geometric.data.storage import GlobalStorage
                import torch.serialization as _tser
                _tser.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
            except (ImportError, AttributeError):
                # Older PyG versions may not have these classes — skip
                pass

            dataset = PygGraphPropPredDataset(
                name='ogbg-molhiv',
                root=self.root
            )
            # OGB graphs don't have edge_attr by default — add bond type from edge features
            # ogbg-molhiv has edge_feat dim=3 (bond type, bond stereo, is conjugated)
            print(f"[Data] Using OGB ogbg-molhiv dataset")

            # Normalize edge features: extract bond type (first column) and create
            # a simple 4-class bond type encoding
            processed_data = []
            for i in range(len(dataset)):
                data = dataset[i]
                # OGB HIV node features are already numeric (9 atom features)
                # Edge features: [bond_type, bond_stereo, is_conjugated]
                # We need to normalize edge_attr to bond type indices [0-3]
                if hasattr(data, 'edge_feat') and data.edge_feat is not None:
                    # Bond type is in column 0 of edge_feat
                    raw_bond_type = data.edge_feat[:, 0].long()
                    # OGB encoding: map to 0-3 (single, double, triple, aromatic)
                    # OGB bond type values: 0=single, 1=double, 2=triple, 3=aromatic
                    # Clamp just in case
                    bond_type_idx = raw_bond_type.clamp(0, 3)
                    data.edge_attr = bond_type_idx.unsqueeze(1)  # [E, 1]
                    del data.edge_feat  # Remove raw features to avoid confusion
                elif not hasattr(data, 'edge_attr') or data.edge_attr is None:
                    num_edges = data.edge_index.size(1)
                    data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)

                # Ensure y is shaped correctly [1]
                # OGB returns y as [1, 1] (2D) — must flatten to [1]
                data.y = data.y.view(-1).long()

                # OGB stores node features as Long; GNN layers need Float
                data.x = data.x.float()

                processed_data.append(data)

            # Create a new InMemoryDataset-like wrapper
            dataset._data_list = processed_data
            dataset.data = None  # Force re-indexing
            dataset._data_list = processed_data

            # num_features / num_edge_features are read-only properties on
            # PygGraphPropPredDataset — we cannot set them.  Store the values
            # on the wrapper (self) so load_dataset() can read them instead.
            if len(processed_data) > 0:
                self._num_features = processed_data[0].x.size(1)
                self._num_edge_features = 1  # bond type index

            return dataset

        except ImportError:
            print("[ERROR] ogb package not installed. Install with: pip install ogb")
            print("        Then re-run this script.")
            raise

    def check_split_balance(self, dataset, indices, split_name):
        """Check anomaly balance in a split"""
        anomalies = sum(1 for i in indices if dataset[i].y.item() == 1)
        total = len(indices)
        ratio = anomalies / total if total > 0 else 0
        print(f"  {split_name}: {total} samples, {anomalies} anomalies ({ratio:.1%})")
        return ratio

    def split_dataset(self, dataset, train_ratio=0.7, val_ratio=0.15, verbose=True):
        """Split into train/val/test with balance checking"""
        n = len(dataset)
        indices = list(range(n))

        train_idx, temp_idx = train_test_split(
            indices, test_size=1-train_ratio, random_state=Config.SEED
        )
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=(1-train_ratio-val_ratio)/(1-train_ratio),
            random_state=Config.SEED
        )

        if verbose:
            print(f"\n[Split Balance Check]")
            self.check_split_balance(dataset, train_idx, "Train")
            self.check_split_balance(dataset, val_idx, "Validation")
            self.check_split_balance(dataset, test_idx, "Test")

        return train_idx, val_idx, test_idx

    def stratified_split(self, labels, train_ratio=0.7, val_ratio=0.15):
        """Stratified split maintaining class proportions"""
        indices = list(range(len(labels)))
        train_idx, temp_idx = train_test_split(
            indices, test_size=1-train_ratio, random_state=Config.SEED,
            stratify=labels
        )
        val_labels = [labels[i] for i in temp_idx]
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=(1-train_ratio-val_ratio)/(1-train_ratio),
            random_state=Config.SEED, stratify=val_labels
        )
        return train_idx, val_idx, test_idx

    # ── Split-then-inject pattern (prevents data leakage) ──────────

    def split_then_inject(self, dataset):
        """
        SPLIT FIRST, then inject anomalies into train only.
        Val and test sets use the original dataset labels for evaluation.
        This prevents data leakage from anomaly injection.

        For ZINC (regression dataset with no natural binary labels):
        We inject anomalies into ALL splits so that val/test have
        binary labels for AUC/AUPRC evaluation.

        Returns:
            anomaly_dataset: list of Data objects (train has injected anomalies)
            train_idx, val_idx, test_idx: indices into anomaly_dataset
        """
        n = len(dataset)
        is_regression = (self.dataset_name == 'ZINC')

        # Get original labels for stratified splitting
        original_labels = []
        for i in range(n):
            data = dataset[i]
            if is_regression:
                # For ZINC: binarize y by median for stratified split
                original_labels.append(data.y.item())
            else:
                if data.y.dim() == 0:
                    original_labels.append(data.y.item())
                else:
                    original_labels.append(data.y.squeeze().item())

        # Split strategy depends on dataset type
        if is_regression:
            # For ZINC: binarize by median for stratification
            y_values = np.array(original_labels)
            median_y = np.median(y_values)
            binary_labels = (y_values > median_y).astype(int).tolist()
            train_idx, val_idx, test_idx = self.stratified_split(
                binary_labels, train_ratio=0.7, val_ratio=0.15
            )
        else:
            # For HIV/MUTAG: use original binary labels
            train_idx, val_idx, test_idx = self.stratified_split(
                original_labels, train_ratio=0.7, val_ratio=0.15
            )

        print(f"\n[Split-Then-Inject] Dataset: {self.dataset_name}")
        print(f"  Total: {n} graphs")
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
        if is_regression:
            print(f"  Regression target — median split at y={median_y:.4f}")

        # Decide which samples become anomalies
        inject_all = is_regression and Config.ZINC_INJECT_ALL_SPLITS

        train_anomaly_indices = set(
            np.random.choice(train_idx,
                             size=int(self.anomaly_ratio * len(train_idx)),
                             replace=False)
        )

        if inject_all:
            val_anomaly_indices = set(
                np.random.choice(val_idx,
                                 size=int(self.anomaly_ratio * len(val_idx)),
                                 replace=False)
            )
            test_anomaly_indices = set(
                np.random.choice(test_idx,
                                 size=int(self.anomaly_ratio * len(test_idx)),
                                 replace=False)
            )
        else:
            val_anomaly_indices = set()
            test_anomaly_indices = set()

        strategies = list(Config.PERTURBATION_STRATEGIES.keys())
        weights = list(Config.PERTURBATION_STRATEGIES.values())

        all_anomaly_indices = train_anomaly_indices | val_anomaly_indices | test_anomaly_indices

        processed = []
        for i in range(n):
            data = dataset[i].clone()

            # Normalize edge_attr to [E, 1] bond-type index
            if not hasattr(data, 'edge_attr') or data.edge_attr is None:
                num_edges = data.edge_index.size(1)
                data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)
            elif data.edge_attr.dim() == 2 and data.edge_attr.size(1) > 1:
                # OGB raw format [E, 3]: take bond type from column 0
                data.edge_attr = data.edge_attr[:, 0:1].long().clamp(0, 3)
            elif data.edge_attr.dim() == 1:
                data.edge_attr = data.edge_attr.unsqueeze(1).long().clamp(0, 3)

            # Ensure y is [1] shape and proper dtype
            if is_regression:
                # ZINC: keep as float, store original continuous value
                data.y = data.y.view(-1).float()
            else:
                data.y = data.y.view(-1).long()

            # Ensure x is float for GNN layers
            data.x = data.x.float()

            if i in all_anomaly_indices:
                # Inject anomaly
                strategy = np.random.choice(strategies, p=weights)
                data = self.generate_anomaly(data, strategy=strategy)
            else:
                # Normal sample
                data.anomaly_label = torch.tensor([0], dtype=torch.long)
                data.original_label = data.y.clone()
                if is_regression:
                    # For ZINC: assign binary label based on median split
                    # (used for classification-style evaluation)
                    median_y_val = median_y if is_regression else 0
                    data.y = torch.tensor(
                        [1 if data.y.item() > median_y_val else 0],
                        dtype=torch.long
                    )

            processed.append(data)

        # Report
        train_anom_count = sum(
            1 for i in train_idx if processed[i].anomaly_label.item() == 1
        )
        val_anom_count = sum(
            1 for i in val_idx if processed[i].anomaly_label.item() == 1
        )
        test_anom_count = sum(
            1 for i in test_idx if processed[i].anomaly_label.item() == 1
        )

        print(f"\n[Anomaly Distribution]")
        print(f"  Train: {len(train_idx)} total, "
              f"{train_anom_count} anomalies ({train_anom_count/len(train_idx):.1%})")
        if inject_all:
            print(f"  Val:   {len(val_idx)} total, "
                  f"{val_anom_count} anomalies ({val_anom_count/len(val_idx):.1%})")
            print(f"  Test:  {len(test_idx)} total, "
                  f"{test_anom_count} anomalies ({test_anom_count/len(test_idx):.1%})")
        else:
            print(f"  Val:   {len(val_idx)} total (original labels, no injection)")
            print(f"  Test:  {len(test_idx)} total (original labels, no injection)")

        return processed, train_idx, val_idx, test_idx

    def generate_anomaly(self, data, strategy='bond_type_swap'):
        """
        Generate pseudo-anomalous molecular graph by perturbing structure.
        Marks with anomaly_label=1 and preserves original_label.
        """
        anom_data = data.clone()

        # Normalize edge_attr to [E, 1] (bond type index) before any strategy.
        if anom_data.edge_attr is None:
            num_edges = anom_data.edge_index.size(1)
            anom_data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)
        elif anom_data.edge_attr.dim() == 2 and anom_data.edge_attr.size(1) > 1:
            anom_data.edge_attr = anom_data.edge_attr[:, 0:1].long().clamp(0, 3)
        elif anom_data.edge_attr.dim() == 1:
            anom_data.edge_attr = anom_data.edge_attr.unsqueeze(1).long().clamp(0, 3)

        # Get 1D edge attribute for manipulation
        if anom_data.edge_attr.dim() == 2 and anom_data.edge_attr.size(1) == 1:
            edge_attr_1d = anom_data.edge_attr.squeeze(1)
        elif anom_data.edge_attr.dim() == 2 and anom_data.edge_attr.size(1) > 1:
            edge_attr_1d = anom_data.edge_attr.argmax(dim=1)
        else:
            edge_attr_1d = anom_data.edge_attr.clone()

        if strategy == 'bond_type_swap':
            num_edges = edge_attr_1d.size(0)
            if num_edges == 0:
                return self._mark_anomaly(anom_data)
            num_to_change = max(1, int(0.3 * num_edges))
            change_indices = torch.randperm(num_edges)[:num_to_change]
            for idx in change_indices:
                current = edge_attr_1d[idx].item()
                new_type = (current + torch.randint(1, 4, (1,)).item()) % 4
                edge_attr_1d[idx] = new_type
            anom_data.edge_attr = edge_attr_1d.unsqueeze(1)

        elif strategy == 'valency_violation':
            num_nodes = anom_data.x.size(0)
            if num_nodes < 3:
                return self._mark_anomaly(anom_data)
            target_node = torch.randint(0, num_nodes, (1,)).item()
            existing_neighbors = set()
            src, dst = anom_data.edge_index
            for e in range(src.size(0)):
                if src[e].item() == target_node:
                    existing_neighbors.add(dst[e].item())
            candidates = [i for i in range(num_nodes)
                          if i != target_node and i not in existing_neighbors]
            num_new = min(3, len(candidates))
            if num_new == 0:
                return self._mark_anomaly(anom_data)
            new_neighbors = np.random.choice(candidates, size=num_new, replace=False)
            new_edges = []
            new_attrs = []
            for neighbor in new_neighbors:
                new_edges.append([target_node, neighbor])
                new_edges.append([neighbor, target_node])
                new_attrs.append([0])
                new_attrs.append([0])
            if new_edges:
                new_edge_index = torch.tensor(new_edges, dtype=torch.long).t()
                new_edge_attr = torch.tensor(new_attrs, dtype=torch.long)
                anom_data.edge_index = torch.cat(
                    [anom_data.edge_index, new_edge_index], dim=1
                )
                anom_data.edge_attr = torch.cat(
                    [anom_data.edge_attr, new_edge_attr], dim=0
                )

        elif strategy == 'edge_removal':
            num_edges = edge_attr_1d.size(0)
            if num_edges < 4:
                return self._mark_anomaly(anom_data)
            keep = max(2, int(0.8 * num_edges))
            keep_indices = torch.randperm(num_edges)[:keep]
            keep_indices = keep_indices.sort()[0]
            anom_data.edge_index = anom_data.edge_index[:, keep_indices]
            anom_data.edge_attr = anom_data.edge_attr[keep_indices]

        elif strategy == 'edge_addition':
            num_nodes = anom_data.x.size(0)
            if num_nodes < 3:
                return self._mark_anomaly(anom_data)
            existing = set()
            src, dst = anom_data.edge_index
            for e in range(src.size(0)):
                existing.add((src[e].item(), dst[e].item()))
            num_new = max(1, int(0.15 * num_nodes))
            new_edges = []
            new_attrs = []
            attempts = 0
            while len(new_edges) < num_new * 2 and attempts < num_new * 10:
                i = torch.randint(0, num_nodes, (1,)).item()
                j = torch.randint(0, num_nodes, (1,)).item()
                if i != j and (i, j) not in existing and (j, i) not in existing:
                    new_edges.append([i, j])
                    new_edges.append([j, i])
                    bond_type = torch.randint(0, 4, (1,)).item()
                    new_attrs.append([bond_type])
                    new_attrs.append([bond_type])
                    existing.add((i, j))
                    existing.add((j, i))
                attempts += 1
            if new_edges:
                new_edge_index = torch.tensor(new_edges, dtype=torch.long).t()
                new_edge_attr = torch.tensor(new_attrs, dtype=torch.long)
                anom_data.edge_index = torch.cat(
                    [anom_data.edge_index, new_edge_index], dim=1
                )
                anom_data.edge_attr = torch.cat(
                    [anom_data.edge_attr, new_edge_attr], dim=0
                )

        # Mark as anomaly
        return self._mark_anomaly(anom_data)

    def _mark_anomaly(self, data):
        """Mark a data object as anomalous"""
        # Final guarantee: edge_attr must be [E, 1] before leaving this method.
        if data.edge_attr is not None:
            if data.edge_attr.dim() == 1:
                data.edge_attr = data.edge_attr.unsqueeze(1).long()
            elif data.edge_attr.dim() == 2 and data.edge_attr.size(1) != 1:
                data.edge_attr = data.edge_attr[:, 0:1].long().clamp(0, 3)
        data.original_label = data.y.clone()
        data.anomaly_label = torch.tensor([1], dtype=torch.long)
        data.y = torch.tensor([1], dtype=torch.long)  # For anomaly detection task
        return data

    def create_anomalous_dataset(self, dataset):
        """Legacy method: inject anomalies before split (has data leakage)."""
        processed = []
        num_anomalies = int(self.anomaly_ratio * len(dataset))
        anomaly_indices = set(
            torch.randperm(len(dataset))[:num_anomalies].tolist()
        )

        strategies = list(Config.PERTURBATION_STRATEGIES.keys())
        weights = list(Config.PERTURBATION_STRATEGIES.values())

        for i, data in enumerate(dataset):
            data = data.clone()
            # Normalize edge_attr
            if not hasattr(data, 'edge_attr') or data.edge_attr is None:
                num_edges = data.edge_index.size(1)
                data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)
            elif data.edge_attr.dim() == 1:
                data.edge_attr = data.edge_attr.unsqueeze(1)

            data.y = data.y.view(-1).long()
            data.x = data.x.float()

            if i in anomaly_indices:
                strategy = np.random.choice(strategies, p=weights)
                data = self.generate_anomaly(data, strategy=strategy)
            else:
                data.anomaly_label = torch.tensor([0], dtype=torch.long)

            processed.append(data)

        return processed

    def create_classification_dataset(self, dataset):
        """Keep original labels for classification task.
        For ZINC: binarize continuous y by median split.
        """
        is_regression = (self.dataset_name == 'ZINC')

        # Compute median for ZINC binarization
        if is_regression:
            y_values = []
            for data in dataset:
                y_val = data.y.view(-1).item()
                y_values.append(y_val)
            median_y = float(np.median(y_values))
            print(f"[Data] ZINC classification: binarizing y by median = {median_y:.4f}")

        processed = []
        for data in dataset:
            data = data.clone()

            if is_regression:
                # Binarize continuous y
                y_val = data.y.view(-1).item()
                binary_label = 1 if y_val > median_y else 0
                data.y = torch.tensor([binary_label], dtype=torch.long)
            else:
                data.y = data.y.view(-1).long()

            data.x = data.x.float()

            # Normalize edge_attr
            if not hasattr(data, 'edge_attr') or data.edge_attr is None:
                num_edges = data.edge_index.size(1)
                data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)
            elif data.edge_attr.dim() == 1:
                data.edge_attr = data.edge_attr.unsqueeze(1)

            processed.append(data)
        return processed

    def subsample_for_classification(self, dataset, max_samples=5000):
        """Balanced subsampling for classification on large datasets"""
        labels = [data.y.squeeze().item() for data in dataset]
        class_0 = [i for i, l in enumerate(labels) if l == 0]
        class_1 = [i for i, l in enumerate(labels) if l == 1]

        # Balance: take min(len(class_0), len(class_1), max_samples//2) from each
        per_class = min(len(class_0), len(class_1), max_samples // 2)
        np.random.shuffle(class_0)
        np.random.shuffle(class_1)
        selected = class_0[:per_class] + class_1[:per_class]
        np.random.shuffle(selected)

        print(f"[Data] Subsampled for classification: {2*per_class} graphs "
              f"({per_class} per class from {len(dataset)} total)")

        return [dataset[i] for i in selected]


class _ListDataset:
    """Simple list-based dataset wrapper for PyG compatibility.
    Used when we construct a dataset from a list of Data objects
    (e.g., combining ZINC splits) and need it to behave like an
    InMemoryDataset for indexing and len operations.
    """

    def __init__(self, data_list):
        self._data_list = data_list

    def __len__(self):
        return len(self._data_list)

    def __getitem__(self, idx):
        return self._data_list[idx]

    @property
    def num_features(self):
        if len(self._data_list) > 0 and self._data_list[0].x is not None:
            return self._data_list[0].x.size(1)
        return 0

    @property
    def num_edge_features(self):
        if len(self._data_list) > 0 and self._data_list[0].edge_attr is not None:
            return self._data_list[0].edge_attr.size(1)
        return 0
