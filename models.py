"""
Edge-Aware Graph Neural Network Architectures
Author: Oualid Dadah

Implements:
1. Standard GCN (bond-blind baseline) — fixed double forward pass
2. GINE with edge concatenation
3. GINE with additive projection
4. GINE with edge gating
5. DualObjectiveLoss with NT-Xent contrastive loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, MessagePassing
from torch_geometric.nn import global_add_pool
from torch.nn import Linear, Sequential, ReLU, BatchNorm1d, Dropout


class BondTypeEmbedding(nn.Module):
    """Embeds discrete bond type indices into continuous vectors."""
    def __init__(self, num_bond_types, edge_dim):
        super().__init__()
        self.num_bond_types = num_bond_types
        self.embedding = nn.Embedding(num_bond_types, edge_dim)

    def forward(self, edge_attr):
        if not isinstance(edge_attr, torch.Tensor):
            edge_attr = torch.as_tensor(edge_attr)

        # Handle various edge_attr shapes
        if edge_attr.dim() == 2:
            if edge_attr.size(1) == 1:
                edge_attr = edge_attr.squeeze(-1)
            else:
                edge_attr = edge_attr.argmax(dim=1)
        elif edge_attr.dim() > 2:
            raise ValueError(f"edge_attr must be 1D or 2D, got {edge_attr.dim()}D")

        edge_attr = edge_attr.long()

        # Validate range
        if edge_attr.min() < 0 or edge_attr.max() >= self.num_bond_types:
            raise ValueError(
                f"edge_attr values must be in [0, {self.num_bond_types-1}], "
                f"got [{edge_attr.min()}, {edge_attr.max()}]"
            )

        return self.embedding(edge_attr)


class EdgeAwareMessagePassing(MessagePassing):
    """
    Custom message passing with three edge-integration mechanisms:
    - concat: concatenate node + edge features, then transform
    - additive: project edge features to node space, then add
    - gating: use edge features to gate (multiply) node messages
    """
    def __init__(self, in_channels, out_channels, edge_dim, mechanism='concat'):
        super().__init__(aggr='add')  # Sum aggregation (GIN-expressive)
        self.mechanism = mechanism
        self.in_channels = in_channels
        self.out_channels = out_channels

        if mechanism == 'concat':
            self.mlp = Sequential(
                Linear(in_channels + edge_dim, out_channels),
                BatchNorm1d(out_channels),
                ReLU(),
                Linear(out_channels, out_channels)
            )

        elif mechanism == 'additive':
            self.node_proj = Linear(in_channels, out_channels)
            self.edge_proj = Linear(edge_dim, out_channels)
            self.update_mlp = Sequential(
                Linear(out_channels, out_channels),
                BatchNorm1d(out_channels),
                ReLU()
            )

        elif mechanism == 'gating':
            self.node_proj = Linear(in_channels, out_channels)
            self.gate_proj = Sequential(
                Linear(edge_dim, out_channels),
                nn.Sigmoid()
            )
            self.update_mlp = Sequential(
                Linear(out_channels, out_channels),
                BatchNorm1d(out_channels),
                ReLU()
            )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        if self.mechanism == 'concat':
            msg = torch.cat([x_j, edge_attr], dim=-1)
            return self.mlp(msg)

        elif self.mechanism == 'additive':
            node_msg = self.node_proj(x_j)
            edge_msg = self.edge_proj(edge_attr)
            return node_msg + edge_msg

        elif self.mechanism == 'gating':
            node_msg = self.node_proj(x_j)
            gate = self.gate_proj(edge_attr)
            return node_msg * gate

    def update(self, aggr_out):
        if self.mechanism == 'concat':
            return aggr_out
        else:
            return self.update_mlp(aggr_out)


class StandardGCN(nn.Module):
    """
    Baseline: Standard GCN (bond-blind).
    Fixed: stores intermediate node_h during encode instead of double forward pass.
    """
    def __init__(self, in_channels, hidden_channels, num_classes,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # First layer
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns.append(BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(BatchNorm1d(hidden_channels))

        # Final layer
        self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.bns.append(BatchNorm1d(hidden_channels))

        # Classification head
        self.classifier = Sequential(
            Linear(hidden_channels, hidden_channels // 2),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_channels // 2, num_classes)
        )

        # Reconstruction head
        self.decoder = Linear(hidden_channels, in_channels)

        # Storage for node-level embeddings (populated during encode)
        self._node_h = None

    def encode(self, x, edge_index, batch):
        """Graph-level encoding — also stores node_h for reconstruction"""
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Store node-level embeddings before pooling
        self._node_h = x.clone()

        # Global pooling for graph-level representation
        h = global_add_pool(x, batch)
        return h

    def forward(self, x, edge_index, batch, edge_attr=None):
        # edge_attr is IGNORED — this is the bond-blind limitation
        h = self.encode(x, edge_index, batch)

        # Classification
        out = self.classifier(h)

        # Reconstruction using stored node embeddings (NO double forward pass)
        node_recon = self.decoder(self._node_h)
        edge_recon = None  # Standard GCN doesn't reconstruct edges

        return out, (node_recon, edge_recon), h


class EdgeAwareGNN(nn.Module):
    """
    Edge-Aware GNN with three integration mechanisms.
    Stores node_h during encode for reconstruction.
    """
    def __init__(self, in_channels, hidden_channels, num_classes,
                 edge_dim=16, num_bond_types=4, mechanism='concat',
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.mechanism = mechanism
        self.num_layers = num_layers
        self.dropout = dropout

        # Bond type embedding
        self.bond_embed = BondTypeEmbedding(num_bond_types, edge_dim)

        # Message passing layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # First layer
        self.convs.append(EdgeAwareMessagePassing(
            in_channels, hidden_channels, edge_dim, mechanism
        ))
        self.bns.append(BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(EdgeAwareMessagePassing(
                hidden_channels, hidden_channels, edge_dim, mechanism
            ))
            self.bns.append(BatchNorm1d(hidden_channels))

        # Final layer
        self.convs.append(EdgeAwareMessagePassing(
            hidden_channels, hidden_channels, edge_dim, mechanism
        ))
        self.bns.append(BatchNorm1d(hidden_channels))

        # Classification head
        self.classifier = Sequential(
            Linear(hidden_channels, hidden_channels // 2),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_channels // 2, num_classes)
        )

        # Reconstruction heads
        self.node_decoder = Linear(hidden_channels, in_channels)
        self.edge_decoder = Sequential(
            Linear(hidden_channels * 2, hidden_channels),
            ReLU(),
            Linear(hidden_channels, num_bond_types)
        )

        # Storage for node-level embeddings
        self._node_h = None

    def encode(self, x, edge_index, edge_attr, batch):
        """Graph-level encoding with edge awareness"""
        edge_emb = self.bond_embed(edge_attr)

        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index, edge_emb)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Store node-level embeddings
        self._node_h = x.clone()

        # Global pooling
        h = global_add_pool(x, batch)
        return h

    def decode_edges(self, node_h, edge_index):
        """Reconstruct edge types from node embeddings"""
        src, dst = edge_index
        edge_h = torch.cat([node_h[src], node_h[dst]], dim=-1)
        return self.edge_decoder(edge_h)

    def forward(self, x, edge_index, batch, edge_attr):
        h = self.encode(x, edge_index, edge_attr, batch)

        # Classification
        out = self.classifier(h)

        # Reconstruction using stored node embeddings
        node_recon = self.node_decoder(self._node_h)
        edge_recon = self.decode_edges(self._node_h, edge_index)

        return out, (node_recon, edge_recon), h


class DualObjectiveLoss(nn.Module):
    """
    Combined loss for anomaly detection:
    1. Cross-entropy (classification)
    2. Node reconstruction loss (MSE)
    3. NT-Xent contrastive loss (InfoNCE)
    4. Edge reconstruction loss (CE)
    """
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2, temperature=0.5):
        super().__init__()
        self.alpha = alpha      # Weight for node reconstruction
        self.beta = beta        # Weight for contrastive
        self.gamma = gamma      # Weight for edge reconstruction
        self.temperature = temperature  # NT-Xent temperature

    def forward(self, outputs, targets, embeddings, labels):
        class_logits, (node_recon, edge_recon), graph_emb = outputs
        node_targets, edge_targets, labels = targets

        # 1. Classification loss
        ce_loss = F.cross_entropy(class_logits, labels)

        # 2. Node reconstruction loss
        node_recon_loss = F.mse_loss(node_recon, node_targets)

        # 3. Edge reconstruction loss (CE)
        if edge_recon is not None and edge_targets is not None:
            if edge_targets.dim() == 2 and edge_targets.size(1) > 1:
                edge_targets = edge_targets.argmax(dim=1)
            edge_targets = edge_targets.squeeze().long()
            edge_recon_loss = F.cross_entropy(edge_recon, edge_targets)
        else:
            edge_recon_loss = torch.tensor(0.0, device=node_recon.device)

        # 4. NT-Xent (InfoNCE) contrastive loss
        contrastive_loss = self._ntxent_loss(embeddings, labels)

        # Combined weighted loss
        total_loss = (ce_loss +
                      self.alpha * node_recon_loss +
                      self.beta * contrastive_loss +
                      self.gamma * edge_recon_loss)

        loss_dict = {
            'ce': ce_loss.item(),
            'node_recon': node_recon_loss.item(),
            'edge_recon': edge_recon_loss.item(),
            'contrastive': contrastive_loss.item(),
            'total': total_loss.item()
        }

        return total_loss, loss_dict

    def _ntxent_loss(self, embeddings, labels, eps=1e-8):
        """
        NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.
        Proper InfoNCE implementation: push apart different classes,
        pull together same class.
        """
        normal_mask = (labels == 0)
        anom_mask = (labels == 1)

        if normal_mask.sum() < 2 or anom_mask.sum() < 1:
            return torch.tensor(0.0, device=embeddings.device)

        # Normalize embeddings
        emb_norm = F.normalize(embeddings, p=2, dim=1)

        # Compute similarity matrix
        sim_matrix = torch.matmul(emb_norm, emb_norm.t()) / self.temperature

        # Create label-based mask: same class = positive pair
        n = labels.size(0)
        label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)  # [N, N]
        # Remove self-similarity
        diag_mask = ~torch.eye(n, dtype=torch.bool, device=embeddings.device)
        positive_mask = label_mask & diag_mask

        # For numerical stability
        logits_max, _ = sim_matrix.max(dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()

        # Denominator: sum over all non-self pairs
        exp_logits = torch.exp(logits) * diag_mask.float()
        log_sum_exp = torch.log(exp_logits.sum(dim=1, keepdim=True) + eps)

        # Mean log-likelihood over positive pairs
        mean_log_prob_pos = (logits - log_sum_exp) * positive_mask.float()
        num_positives = positive_mask.sum(dim=1)
        # Avoid division by zero
        num_positives = num_positives.clamp(min=1)

        loss = -(mean_log_prob_pos.sum(dim=1) / num_positives).mean()

        return loss
