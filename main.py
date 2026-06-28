"""
Main execution script for Edge-Aware GNN experiments.
Supports: MUTAG, HIV, and ZINC datasets.
Uses split-then-inject pattern to prevent data leakage.

Author: Oualid Dadah
"""

import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
import numpy as np
import os
import json
from datetime import datetime

from config import Config, MODEL_VARIANTS
from data_utils import MolecularAnomalyDataset
from models import StandardGCN, EdgeAwareGNN, DualObjectiveLoss
from train import Trainer, compute_anomaly_scores
from visualize import (
    plot_training_history, plot_umap_embeddings, plot_roc_curve,
    plot_pr_curve, plot_confusion_matrix, plot_model_comparison,
    plot_anomaly_score_distribution
)


def run_experiment(variant_name, variant_config, dataset, train_idx, val_idx, test_idx):
    """Run single anomaly detection experiment for one model variant"""
    print(f"\n{'='*60}")
    print(f"ANOMALY DETECTION: {variant_name}")
    print(f"Description: {variant_config['description']}")
    print(f"{'='*60}")

    # Create data loaders
    train_data = [dataset[i] for i in train_idx]
    val_data = [dataset[i] for i in val_idx]
    test_data = [dataset[i] for i in test_idx]

    train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=Config.BATCH_SIZE)
    test_loader = DataLoader(test_data, batch_size=Config.BATCH_SIZE)

    # Get dimensions from first sample
    sample = dataset[0]
    in_channels = sample.x.size(1)
    num_classes = 2  # Normal vs Anomaly

    # Initialize model
    if variant_config['edge_aware']:
        model = EdgeAwareGNN(
            in_channels=in_channels,
            hidden_channels=Config.HIDDEN_DIM,
            num_classes=num_classes,
            edge_dim=16,
            num_bond_types=Config.NUM_BOND_TYPES,
            mechanism=variant_config['edge_mechanism'],
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        ).to(Config.DEVICE)
    else:
        model = StandardGCN(
            in_channels=in_channels,
            hidden_channels=Config.HIDDEN_DIM,
            num_classes=num_classes,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        ).to(Config.DEVICE)

    # Optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE,
                          weight_decay=Config.WEIGHT_DECAY)
    criterion = DualObjectiveLoss(alpha=0.5, beta=0.3, gamma=0.2)

    # Training with configurable early stopping metric
    trainer = Trainer(model, optimizer, criterion, Config.DEVICE,
                     save_dir=f"{Config.CHECKPOINT_DIR}/{variant_name}",
                     early_stop_metric=Config.EARLY_STOPPING_METRIC)

    train_losses, val_metrics = trainer.train(
        train_loader, val_loader,
        num_epochs=Config.NUM_EPOCHS,
        patience=Config.EARLY_STOPPING_PATIENCE
    )

    # Load best model and evaluate on test set
    trainer.load_checkpoint('best_model.pt')
    test_metrics, test_embeddings, test_labels, test_scores = trainer.evaluate(test_loader)

    print(f"\n[Test Results] {variant_name}")
    print(f"  AUC: {test_metrics['auc']:.4f}")
    print(f"  AUPRC: {test_metrics['auprc']:.4f}")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  F1: {test_metrics['f1']:.4f}")

    # Visualizations
    save_dir = f"{Config.SAVE_DIR}/{variant_name}"
    os.makedirs(save_dir, exist_ok=True)

    plot_training_history(train_losses, val_metrics,
                         save_path=f"{save_dir}/training_history.png")

    plot_umap_embeddings(test_embeddings, test_labels,
                        title=f"{variant_name} - Latent Space",
                        save_path=f"{save_dir}/umap.png")

    plot_roc_curve(test_labels, test_scores, variant_name,
                  save_path=f"{save_dir}/roc_curve.png")
    plot_pr_curve(test_labels, test_scores, variant_name,
                 save_path=f"{save_dir}/pr_curve.png")

    plot_confusion_matrix(np.array(test_metrics['confusion_matrix']),
                         save_path=f"{save_dir}/confusion_matrix.png")

    normal_scores = test_scores[test_labels == 0]
    anomaly_scores = test_scores[test_labels == 1]
    if len(normal_scores) > 0 and len(anomaly_scores) > 0:
        plot_anomaly_score_distribution(normal_scores, anomaly_scores,
                                       save_path=f"{save_dir}/score_distribution.png")

    return {
        'model_name': variant_name,
        'config': variant_config,
        'metrics': test_metrics,
        'embeddings': test_embeddings,
        'labels': test_labels,
        'scores': test_scores,
        'train_losses': train_losses,
        'val_metrics': val_metrics
    }


def run_classification_experiment(variant_name, variant_config,
                                   dataset, train_idx, val_idx, test_idx):
    """
    Run classification task on original labels.
    For MUTAG/HIV: binary classification on natural labels.
    For ZINC: binary classification on median-binarized solubility.
    """
    print(f"\n{'='*60}")
    print(f"CLASSIFICATION: {variant_name}")
    print(f"{'='*60}")

    train_data = [dataset[i] for i in train_idx]
    val_data = [dataset[i] for i in val_idx]
    test_data = [dataset[i] for i in test_idx]

    train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=Config.BATCH_SIZE)
    test_loader = DataLoader(test_data, batch_size=Config.BATCH_SIZE)

    sample = dataset[0]
    in_channels = sample.x.size(1)
    num_classes = 2

    if variant_config['edge_aware']:
        model = EdgeAwareGNN(
            in_channels=in_channels,
            hidden_channels=Config.HIDDEN_DIM,
            num_classes=num_classes,
            edge_dim=16,
            num_bond_types=Config.NUM_BOND_TYPES,
            mechanism=variant_config['edge_mechanism'],
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        ).to(Config.DEVICE)
    else:
        model = StandardGCN(
            in_channels=in_channels,
            hidden_channels=Config.HIDDEN_DIM,
            num_classes=num_classes,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        ).to(Config.DEVICE)

    optimizer = optim.Adam(model.parameters(),
                           lr=Config.LEARNING_RATE,
                           weight_decay=Config.WEIGHT_DECAY)
    criterion = DualObjectiveLoss(alpha=0.5, beta=0.3, gamma=0.2)

    trainer = Trainer(model, optimizer, criterion, Config.DEVICE,
                      save_dir=f"{Config.CHECKPOINT_DIR}/{variant_name}_clf",
                      early_stop_metric='auc')

    trainer.train(train_loader, val_loader,
                  num_epochs=Config.NUM_EPOCHS,
                  patience=Config.EARLY_STOPPING_PATIENCE)

    trainer.load_checkpoint('best_model.pt')
    test_metrics, _, _, _ = trainer.evaluate(test_loader)

    print(f"\n[Classification Results] {variant_name}")
    print(f"  Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"  AUC:   {test_metrics['auc']:.4f}")
    print(f"  F1:    {test_metrics['f1']:.4f}")

    return test_metrics


def main():
    """Main execution"""
    print("="*80)
    print("Edge-Aware Graph Neural Networks for Molecular Anomaly Detection")
    print(f"Dataset: {Config.DATASET_NAME} | Device: {Config.DEVICE}")
    print(f"Early stopping metric: {Config.EARLY_STOPPING_METRIC}")
    print("="*80)

    # Setup
    Config.create_dirs()
    Config.set_seed()

    # Load and prepare data
    print("\n[1] Loading Dataset...")
    data_handler = MolecularAnomalyDataset(
        dataset_name=Config.DATASET_NAME,
        root=Config.DATA_ROOT,
        anomaly_ratio=Config.ANOMALY_RATIO
    )

    raw_dataset = data_handler.load_dataset()

    # ── Anomaly Detection Task ──────────────────────────────────
    if Config.TASK in ('anomaly_detection', 'both'):
        print("\n[2] Split-then-inject for anomaly detection...")
        processed_dataset, train_idx, val_idx, test_idx = data_handler.split_then_inject(raw_dataset)

        print(f"\n  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

        results = {}
        for variant_name, variant_config in MODEL_VARIANTS.items():
            result = run_experiment(variant_name, variant_config,
                                   processed_dataset, train_idx, val_idx, test_idx)
            results[variant_name] = result

        # Compare all models
        print("\n" + "="*80)
        print("ANOMALY DETECTION COMPARISON")
        print("="*80)

        comparison_metrics = {name: res['metrics'] for name, res in results.items()}
        print(f"\n{'Model':<20} {'AUC':>8} {'AUPRC':>8} {'Acc':>8} {'F1':>8}")
        print("-" * 60)
        for name, metrics in comparison_metrics.items():
            print(f"{name:<20} {metrics['auc']:>8.4f} {metrics['auprc']:>8.4f} "
                  f"{metrics['accuracy']:>8.4f} {metrics['f1']:>8.4f}")

        # Plot comparisons
        plot_model_comparison(comparison_metrics, metric='auc',
                             save_path=f"{Config.SAVE_DIR}/comparison_auc.png")
        plot_model_comparison(comparison_metrics, metric='auprc',
                             save_path=f"{Config.SAVE_DIR}/comparison_auprc.png")
        plot_model_comparison(comparison_metrics, metric='f1',
                             save_path=f"{Config.SAVE_DIR}/comparison_f1.png")

    # ── Classification Task ─────────────────────────────────────
    if Config.TASK in ('classification', 'both'):
        print("\n" + "="*80)
        if Config.DATASET_NAME == 'ZINC':
            print(f"CLASSIFICATION TASK — ZINC (median-binarized solubility)")
        else:
            print(f"CLASSIFICATION TASK — Original {Config.DATASET_NAME} Labels")
        print("="*80)

        clf_dataset = data_handler.create_classification_dataset(raw_dataset)

        # For HIV: subsample for balanced classification
        if Config.DATASET_NAME == 'HIV':
            clf_dataset = data_handler.subsample_for_classification(clf_dataset, max_samples=5000)

        clf_train, clf_val, clf_test = data_handler.split_dataset(clf_dataset)

        clf_results = {}
        for variant_name, variant_config in MODEL_VARIANTS.items():
            clf_metrics = run_classification_experiment(
                variant_name, variant_config,
                clf_dataset, clf_train, clf_val, clf_test
            )
            clf_results[variant_name] = clf_metrics

        # Print classification comparison table
        print(f"\n{'Model':<20} {'Test Acc':>10} {'AUC':>8} {'F1':>8}")
        print("-" * 50)
        for name, metrics in clf_results.items():
            print(f"{name:<20} {metrics['accuracy']*100:>9.2f}% "
                  f"{metrics['auc']:>8.4f} {metrics['f1']:>8.4f}")

    # ── Save results ────────────────────────────────────────────
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'dataset': Config.DATASET_NAME,
            'anomaly_ratio': Config.ANOMALY_RATIO,
            'hidden_dim': Config.HIDDEN_DIM,
            'num_layers': Config.NUM_LAYERS,
            'early_stopping_metric': Config.EARLY_STOPPING_METRIC,
        },
        'anomaly_detection': {},
        'classification': {},
    }

    if Config.TASK in ('anomaly_detection', 'both'):
        results_summary['anomaly_detection'] = {
            name: {
                'auc': float(res['metrics']['auc']),
                'auprc': float(res['metrics']['auprc']),
                'accuracy': float(res['metrics']['accuracy']),
                'f1': float(res['metrics']['f1'])
            }
            for name, res in results.items()
        }

    if Config.TASK in ('classification', 'both'):
        results_summary['classification'] = {
            name: {
                'accuracy': float(metrics['accuracy']),
                'auc': float(metrics['auc']),
                'f1': float(metrics['f1'])
            }
            for name, metrics in clf_results.items()
        }

    with open(f"{Config.SAVE_DIR}/results_summary.json", 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n[Done] All results saved to {Config.SAVE_DIR}/")

    return results_summary


if __name__ == '__main__':
    results = main()
