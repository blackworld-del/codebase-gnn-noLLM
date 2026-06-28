"""
Training and evaluation utilities
Author: Oualid Dadah

Key fixes:
- Configurable early stopping metric (auc or auprc)
- Gradient clipping
- Proper checkpoint loading with history restoration
- Per-graph anomaly score aggregation via scatter_add_
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import numpy as np
from tqdm import tqdm
import os


class Trainer:
    def __init__(self, model, optimizer, criterion, device,
                 save_dir='./checkpoints', early_stop_metric='auc'):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.save_dir = save_dir
        self.early_stop_metric = early_stop_metric  # 'auc' or 'auprc'
        os.makedirs(save_dir, exist_ok=True)

        self.train_losses = []
        self.val_metrics = []
        self.best_val_metric = 0.0
        self.gradient_clip = 1.0  # Max gradient norm

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        num_batches = 0

        for data in loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()

            # Forward pass
            if hasattr(self.model, 'bond_embed'):
                outputs = self.model(data.x, data.edge_index,
                                    data.batch, data.edge_attr)
            else:
                outputs = self.model(data.x, data.edge_index, data.batch)

            # Unpack outputs
            if isinstance(outputs, tuple) and len(outputs) == 3:
                out, recon, emb = outputs
            else:
                out, recon, emb = outputs[0], outputs[1], outputs[2]

            # Prepare targets
            labels = data.y.squeeze().long()
            node_targets = data.x
            edge_targets = data.edge_attr if hasattr(data, 'edge_attr') else None

            # Compute loss
            loss, loss_dict = self.criterion(
                (out, recon, emb),
                (node_targets, edge_targets, labels),
                emb,
                labels
            )

            loss.backward()

            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_scores = []
        all_embeddings = []

        for data in loader:
            data = data.to(self.device)

            if hasattr(self.model, 'bond_embed'):
                out, recon, emb = self.model(data.x, data.edge_index,
                                              data.batch, data.edge_attr)
            else:
                out, recon, emb = self.model(data.x, data.edge_index, data.batch)

            probs = F.softmax(out, dim=-1)
            preds = out.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(data.y.squeeze().cpu().numpy())
            all_scores.extend(probs[:, 1].cpu().numpy())  # Anomaly probability
            all_embeddings.append(emb.cpu())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_scores = np.array(all_scores)
        all_embeddings = torch.cat(all_embeddings, dim=0).numpy()

        # Metrics
        unique_labels = np.unique(all_labels)
        if len(unique_labels) > 1:
            auc = roc_auc_score(all_labels, all_scores)
            auprc = average_precision_score(all_labels, all_scores)
        else:
            auc = 0.5
            auprc = 0.5

        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'auc': auc,
            'auprc': auprc,
            'precision': precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)[0],
            'recall': precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)[1],
            'f1': precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)[2],
            'confusion_matrix': confusion_matrix(all_labels, all_preds).tolist()
        }

        return metrics, all_embeddings, all_labels, all_scores

    def train(self, train_loader, val_loader, num_epochs, patience=20):
        best_epoch = 0
        no_improve = 0

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)

            # Validation
            val_metrics, _, _, _ = self.evaluate(val_loader)
            self.val_metrics.append(val_metrics)

            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{num_epochs}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val AUC: {val_metrics['auc']:.4f} | Val AUPRC: {val_metrics['auprc']:.4f}")
                print(f"  Val Acc: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f}")

            # Early stopping based on configured metric
            current_metric = val_metrics[self.early_stop_metric]
            if current_metric > self.best_val_metric:
                self.best_val_metric = current_metric
                best_epoch = epoch
                no_improve = 0
                self.save_checkpoint('best_model.pt')
            else:
                no_improve += 1

            if no_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        metric_name = self.early_stop_metric.upper()
        print(f"\nBest model at epoch {best_epoch+1} with {metric_name}: {self.best_val_metric:.4f}")
        return self.train_losses, self.val_metrics

    def save_checkpoint(self, filename):
        path = os.path.join(self.save_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_metric': self.best_val_metric,
            'train_losses': self.train_losses,
            'val_metrics': self.val_metrics,
        }, path)

    def load_checkpoint(self, filename):
        path = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # Restore history if available
        if 'best_val_metric' in checkpoint:
            self.best_val_metric = checkpoint['best_val_metric']
        if 'train_losses' in checkpoint:
            self.train_losses = checkpoint['train_losses']
        if 'val_metrics' in checkpoint:
            self.val_metrics = checkpoint['val_metrics']
        return self.best_val_metric


def compute_anomaly_scores(model, loader, device, method='reconstruction'):
    """
    Compute anomaly scores using reconstruction error.
    Aggregates per-graph using scatter_add_ (not per-node).
    """
    model.eval()
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            if hasattr(model, 'bond_embed'):
                outputs = model(data.x, data.edge_index, data.batch, data.edge_attr)
            else:
                outputs = model(data.x, data.edge_index, data.batch)

            # Robust unpacking
            if isinstance(outputs, tuple):
                out, recon, emb = outputs
                if isinstance(recon, tuple):
                    node_recon, edge_recon = recon
                else:
                    node_recon = recon
                    edge_recon = None
            else:
                raise ValueError("Model output must be a tuple")

            # Per-node reconstruction error
            node_error = F.mse_loss(node_recon, data.x, reduction='none').mean(dim=1)

            # Aggregate per-graph using scatter_add_
            num_graphs = data.batch.max().item() + 1
            graph_error = torch.zeros(num_graphs, device=device)
            graph_error.scatter_add_(0, data.batch, node_error)
            # Normalize by number of nodes per graph
            node_counts = torch.zeros(num_graphs, device=device)
            node_counts.scatter_add_(0, data.batch, torch.ones(data.batch.size(0), device=device))
            graph_error = graph_error / node_counts.clamp(min=1)

            all_scores.extend(graph_error.cpu().numpy())
            all_labels.extend(data.y.squeeze().cpu().numpy())

    return np.array(all_scores), np.array(all_labels)
