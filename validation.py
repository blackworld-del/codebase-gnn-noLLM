"""
Statistical Validation Suite for Edge-Aware GNN Experiments.
Run AFTER main.py to validate results with rigorous statistics.

Includes:
1. Multi-seed experiments (10 seeds)
2. K-fold cross-validation (5-fold)
3. Wilcoxon signed-rank significance test
4. Edge-feature ablation (remove / randomize edges)

Usage:
    python validation.py --dataset ZINC --seeds 10 --folds 5
    python validation.py --dataset MUTAG --seeds 10 --folds 5
    python validation.py --dataset HIV  --seeds 5  --folds 3   # HIV is slower

Author: Oualid Dadah
"""

import torch
import torch.optim as optim
import numpy as np
import json
import os
import argparse
from datetime import datetime
from itertools import product
from scipy.stats import wilcoxon

from torch_geometric.loader import DataLoader
from sklearn.model_selection import StratifiedKFold

from config import Config, MODEL_VARIANTS
from data_utils import MolecularAnomalyDataset
from models import StandardGCN, EdgeAwareGNN, DualObjectiveLoss
from train import Trainer


# ═══════════════════════════════════════════════════════════════════
# 1. MULTI-SEED EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════

def run_single_seed(dataset_name, seed, anomaly_ratio=0.15,
                    num_epochs=100, patience=20):
    """Run all model variants with a single random seed. Returns metrics dict."""
    Config.set_seed(seed)

    data_handler = MolecularAnomalyDataset(
        dataset_name=dataset_name,
        root=Config.DATA_ROOT,
        anomaly_ratio=anomaly_ratio
    )
    raw_dataset = data_handler.load_dataset()
    processed, train_idx, val_idx, test_idx = data_handler.split_then_inject(raw_dataset)

    train_data = [processed[i] for i in train_idx]
    val_data = [processed[i] for i in val_idx]
    test_data = [processed[i] for i in test_idx]

    train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=Config.BATCH_SIZE)
    test_loader = DataLoader(test_data, batch_size=Config.BATCH_SIZE)

    sample = processed[0]
    in_channels = sample.x.size(1)
    num_classes = 2

    seed_results = {}
    for variant_name, variant_config in MODEL_VARIANTS.items():
        Config.set_seed(seed)  # Reset seed for each model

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

        optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE,
                               weight_decay=Config.WEIGHT_DECAY)
        criterion = DualObjectiveLoss(alpha=0.5, beta=0.3, gamma=0.2)

        trainer = Trainer(model, optimizer, criterion, Config.DEVICE,
                          save_dir=f"{Config.CHECKPOINT_DIR}/val_seed{seed}_{variant_name}",
                          early_stop_metric=Config.EARLY_STOPPING_METRIC)

        trainer.train(train_loader, val_loader,
                      num_epochs=num_epochs, patience=patience)

        trainer.load_checkpoint('best_model.pt')
        test_metrics, _, _, _ = trainer.evaluate(test_loader)

        seed_results[variant_name] = {
            'auc': test_metrics['auc'],
            'auprc': test_metrics['auprc'],
            'accuracy': test_metrics['accuracy'],
            'f1': test_metrics['f1'],
        }

        # Clean up checkpoint
        ckpt_path = os.path.join(trainer.save_dir, 'best_model.pt')
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    return seed_results


def multi_seed_experiment(dataset_name, num_seeds=10, num_epochs=100, patience=20):
    """Run experiments across multiple random seeds. Returns {variant: {metric: [values]}}."""
    seeds = list(range(42, 42 + num_seeds))

    all_results = {name: {'auc': [], 'auprc': [], 'accuracy': [], 'f1': []}
                   for name in MODEL_VARIANTS}

    print(f"\n{'='*70}")
    print(f"MULTI-SEED EXPERIMENT: {dataset_name} ({num_seeds} seeds)")
    print(f"{'='*70}")

    for i, seed in enumerate(seeds):
        print(f"\n--- Seed {i+1}/{num_seeds} (seed={seed}) ---")
        result = run_single_seed(dataset_name, seed,
                                 num_epochs=num_epochs, patience=patience)

        for variant_name, metrics in result.items():
            for metric_name, value in metrics.items():
                all_results[variant_name][metric_name].append(value)

        # Print progress
        for variant_name in MODEL_VARIANTS:
            auc_vals = all_results[variant_name]['auc']
            print(f"  {variant_name}: AUC={result[variant_name]['auc']:.4f} "
                  f"(running mean={np.mean(auc_vals):.4f} +/- {np.std(auc_vals):.4f})")

    return all_results


# ═══════════════════════════════════════════════════════════════════
# 2. K-FOLD CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════

def kfold_experiment(dataset_name, k=5, num_epochs=100, patience=20):
    """Stratified k-fold cross-validation. Returns {variant: {metric: [values]}}."""
    Config.set_seed(Config.SEED)

    data_handler = MolecularAnomalyDataset(
        dataset_name=dataset_name,
        root=Config.DATA_ROOT,
        anomaly_ratio=Config.ANOMALY_RATIO
    )
    raw_dataset = data_handler.load_dataset()

    # Get labels for stratification
    is_regression = (dataset_name == 'ZINC')
    labels = []
    for i in range(len(raw_dataset)):
        data = raw_dataset[i]
        if is_regression:
            labels.append(data.y.view(-1).item())
        else:
            labels.append(data.y.view(-1).item())

    if is_regression:
        median_y = np.median(labels)
        strat_labels = [1 if l > median_y else 0 for l in labels]
    else:
        strat_labels = [int(l) for l in labels]

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=Config.SEED)

    all_results = {name: {'auc': [], 'auprc': [], 'accuracy': [], 'f1': []}
                   for name in MODEL_VARIANTS}

    print(f"\n{'='*70}")
    print(f"K-FOLD CROSS-VALIDATION: {dataset_name} ({k} folds)")
    print(f"{'='*70}")

    for fold_i, (train_val_idx, test_idx) in enumerate(skf.split(range(len(raw_dataset)), strat_labels)):
        print(f"\n--- Fold {fold_i+1}/{k} ---")

        # Further split train_val into train/val (85/15)
        train_val_labels = [strat_labels[i] for i in train_val_idx]
        from sklearn.model_selection import train_test_split
        train_idx, val_idx = train_test_split(
            range(len(train_val_idx)),
            test_size=0.15,
            random_state=Config.SEED,
            stratify=train_val_labels
        )
        # Map back to original indices
        train_idx = [train_val_idx[i] for i in train_idx]
        val_idx = [train_val_idx[i] for i in val_idx]

        # Inject anomalies into train split only (split-then-inject)
        processed = []
        anomaly_set = set(
            np.random.choice(train_idx,
                             size=int(Config.ANOMALY_RATIO * len(train_idx)),
                             replace=False)
        )

        # Also inject into val/test for ZINC
        if is_regression and Config.ZINC_INJECT_ALL_SPLITS:
            val_anomaly_set = set(
                np.random.choice(val_idx,
                                 size=int(Config.ANOMALY_RATIO * len(val_idx)),
                                 replace=False)
            )
            test_anomaly_set = set(
                np.random.choice(test_idx,
                                 size=int(Config.ANOMALY_RATIO * len(test_idx)),
                                 replace=False)
            )
        else:
            val_anomaly_set = set()
            test_anomaly_set = set()

        all_anomaly_indices = anomaly_set | val_anomaly_set | test_anomaly_set
        strategies = list(Config.PERTURBATION_STRATEGIES.keys())
        weights = list(Config.PERTURBATION_STRATEGIES.values())

        for i in range(len(raw_dataset)):
            data = raw_dataset[i].clone()

            # Normalize
            if not hasattr(data, 'edge_attr') or data.edge_attr is None:
                num_edges = data.edge_index.size(1)
                data.edge_attr = torch.zeros(num_edges, 1, dtype=torch.long)
            elif data.edge_attr.dim() == 1:
                data.edge_attr = data.edge_attr.unsqueeze(1).long().clamp(0, 3)
            elif data.edge_attr.dim() == 2 and data.edge_attr.size(1) > 1:
                data.edge_attr = data.edge_attr[:, 0:1].long().clamp(0, 3)

            if is_regression:
                data.y = data.y.view(-1).float()
            else:
                data.y = data.y.view(-1).long()
            data.x = data.x.float()

            if i in all_anomaly_indices:
                strategy = np.random.choice(strategies, p=weights)
                data = data_handler.generate_anomaly(data, strategy=strategy)
            else:
                data.anomaly_label = torch.tensor([0], dtype=torch.long)
                data.original_label = data.y.clone()
                if is_regression:
                    median_y_val = median_y
                    data.y = torch.tensor(
                        [1 if data.y.item() > median_y_val else 0],
                        dtype=torch.long
                    )

            processed.append(data)

        train_data = [processed[i] for i in train_idx]
        val_data = [processed[i] for i in val_idx]
        test_data = [processed[i] for i in test_idx]

        train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=Config.BATCH_SIZE)
        test_loader = DataLoader(test_data, batch_size=Config.BATCH_SIZE)

        sample = processed[0]
        in_channels = sample.x.size(1)

        for variant_name, variant_config in MODEL_VARIANTS.items():
            Config.set_seed(Config.SEED)

            if variant_config['edge_aware']:
                model = EdgeAwareGNN(
                    in_channels=in_channels,
                    hidden_channels=Config.HIDDEN_DIM,
                    num_classes=2,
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
                    num_classes=2,
                    num_layers=Config.NUM_LAYERS,
                    dropout=Config.DROPOUT
                ).to(Config.DEVICE)

            optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE,
                                   weight_decay=Config.WEIGHT_DECAY)
            criterion = DualObjectiveLoss(alpha=0.5, beta=0.3, gamma=0.2)

            trainer = Trainer(model, optimizer, criterion, Config.DEVICE,
                              save_dir=f"{Config.CHECKPOINT_DIR}/val_fold{fold_i}_{variant_name}",
                              early_stop_metric=Config.EARLY_STOPPING_METRIC)

            trainer.train(train_loader, val_loader,
                          num_epochs=num_epochs, patience=patience)

            trainer.load_checkpoint('best_model.pt')
            test_metrics, _, _, _ = trainer.evaluate(test_loader)

            for metric_name in ['auc', 'auprc', 'accuracy', 'f1']:
                all_results[variant_name][metric_name].append(test_metrics[metric_name])

            # Clean up
            ckpt_path = os.path.join(trainer.save_dir, 'best_model.pt')
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

            print(f"  {variant_name}: AUC={test_metrics['auc']:.4f} "
                  f"AUPRC={test_metrics['auprc']:.4f}")

    return all_results


# ═══════════════════════════════════════════════════════════════════
# 3. WILCOXON SIGNED-RANK TEST
# ═══════════════════════════════════════════════════════════════════

def wilcoxon_test(multi_seed_results, metric='auc'):
    """
    Pairwise Wilcoxon signed-rank test between GCN_baseline and each edge-aware model.
    Tests H0: the median difference is zero (no improvement).
    """
    print(f"\n{'='*70}")
    print(f"WILCOXON SIGNED-RANK TEST (metric={metric})")
    print(f"{'='*70}")

    baseline_scores = np.array(multi_seed_results['GCN_baseline'][metric])

    results = {}
    for variant_name in MODEL_VARIANTS:
        if variant_name == 'GCN_baseline':
            continue

        variant_scores = np.array(multi_seed_results[variant_name][metric])

        if len(baseline_scores) < 3:
            print(f"  {variant_name}: Need at least 3 seeds for Wilcoxon test (got {len(baseline_scores)})")
            continue

        try:
            stat, p_value = wilcoxon(baseline_scores, variant_scores, alternative='less')
            # alternative='less' tests: baseline < variant (one-sided)
        except ValueError as e:
            # All differences are zero
            stat, p_value = 0.0, 1.0
            print(f"  {variant_name}: Cannot compute Wilcoxon ({e})")

        significant = p_value < 0.05
        delta = np.mean(variant_scores) - np.mean(baseline_scores)

        results[variant_name] = {
            'statistic': float(stat),
            'p_value': float(p_value),
            'significant': bool(significant),
            'mean_delta': float(delta),
            'baseline_mean': float(np.mean(baseline_scores)),
            'variant_mean': float(np.mean(variant_scores)),
        }

        sig_marker = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "n.s."
        print(f"  GCN vs {variant_name}: "
              f"delta={delta:+.4f} | W={stat:.1f} | p={p_value:.4f} {sig_marker}")

    return results


# ═══════════════════════════════════════════════════════════════════
# 4. EDGE-FEATURE ABLATION
# ═══════════════════════════════════════════════════════════════════

def ablation_experiment(dataset_name, num_seeds=3, num_epochs=100, patience=20):
    """
    Edge-feature ablation study:
    - full_edges:     Normal edge features (baseline)
    - no_edges:       Set all edge_attr to zero (remove edge info)
    - random_edges:   Randomize edge_attr values (scramble edge info)
    - constant_edges: Set all edge_attr to same value (remove edge variety)

    Only runs edge-aware models (GINE variants) since GCN already ignores edges.
    """
    print(f"\n{'='*70}")
    print(f"EDGE-FEATURE ABLATION: {dataset_name}")
    print(f"{'='*70}")

    ablation_modes = ['full_edges', 'no_edges', 'random_edges', 'constant_edges']
    edge_aware_variants = {k: v for k, v in MODEL_VARIANTS.items() if v['edge_aware']}

    all_results = {f"{variant}_{mode}": {'auc': [], 'auprc': [], 'accuracy': [], 'f1': []}
                   for variant, mode in product(edge_aware_variants, ablation_modes)}

    seeds = list(range(42, 42 + num_seeds))

    for seed_i, seed in enumerate(seeds):
        Config.set_seed(seed)
        print(f"\n--- Ablation Seed {seed_i+1}/{num_seeds} (seed={seed}) ---")

        data_handler = MolecularAnomalyDataset(
            dataset_name=dataset_name,
            root=Config.DATA_ROOT,
            anomaly_ratio=Config.ANOMALY_RATIO
        )
        raw_dataset = data_handler.load_dataset()
        processed, train_idx, val_idx, test_idx = data_handler.split_then_inject(raw_dataset)

        # For each ablation mode, modify edge_attr in the dataset
        for mode in ablation_modes:
            ablated_data = []
            for data in processed:
                d = data.clone()
                if mode == 'no_edges':
                    d.edge_attr = torch.zeros_like(d.edge_attr)
                elif mode == 'random_edges':
                    d.edge_attr = torch.randint(0, Config.NUM_BOND_TYPES,
                                                d.edge_attr.shape, dtype=d.edge_attr.dtype)
                elif mode == 'constant_edges':
                    d.edge_attr = torch.zeros_like(d.edge_attr)
                    # All edges same type (single bond = 0)
                # full_edges: no modification
                ablated_data.append(d)

            train_data = [ablated_data[i] for i in train_idx]
            val_data = [ablated_data[i] for i in val_idx]
            test_data = [ablated_data[i] for i in test_idx]

            train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_data, batch_size=Config.BATCH_SIZE)
            test_loader = DataLoader(test_data, batch_size=Config.BATCH_SIZE)

            sample = ablated_data[0]
            in_channels = sample.x.size(1)

            for variant_name, variant_config in edge_aware_variants.items():
                Config.set_seed(seed)

                model = EdgeAwareGNN(
                    in_channels=in_channels,
                    hidden_channels=Config.HIDDEN_DIM,
                    num_classes=2,
                    edge_dim=16,
                    num_bond_types=Config.NUM_BOND_TYPES,
                    mechanism=variant_config['edge_mechanism'],
                    num_layers=Config.NUM_LAYERS,
                    dropout=Config.DROPOUT
                ).to(Config.DEVICE)

                optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE,
                                       weight_decay=Config.WEIGHT_DECAY)
                criterion = DualObjectiveLoss(alpha=0.5, beta=0.3, gamma=0.2)

                run_name = f"{variant_name}_{mode}"
                trainer = Trainer(model, optimizer, criterion, Config.DEVICE,
                                  save_dir=f"{Config.CHECKPOINT_DIR}/abl_{run_name}_s{seed}",
                                  early_stop_metric=Config.EARLY_STOPPING_METRIC)

                trainer.train(train_loader, val_loader,
                              num_epochs=num_epochs, patience=patience)

                trainer.load_checkpoint('best_model.pt')
                test_metrics, _, _, _ = trainer.evaluate(test_loader)

                for metric_name in ['auc', 'auprc', 'accuracy', 'f1']:
                    all_results[run_name][metric_name].append(test_metrics[metric_name])

                # Clean up
                ckpt_path = os.path.join(trainer.save_dir, 'best_model.pt')
                if os.path.exists(ckpt_path):
                    os.remove(ckpt_path)

        # Print progress for this seed
        for variant_name in edge_aware_variants:
            for mode in ablation_modes:
                run_name = f"{variant_name}_{mode}"
                mean_auc = np.mean(all_results[run_name]['auc'])
                print(f"  {run_name}: AUC={mean_auc:.4f}")

    return all_results


# ═══════════════════════════════════════════════════════════════════
# REPORTING
# ═══════════════════════════════════════════════════════════════════

def print_summary_table(results, title, metrics=['auc', 'auprc', 'accuracy', 'f1']):
    """Print a formatted summary table with mean +/- std."""
    print(f"\n{title}")
    print(f"{'Model':<25} " + " ".join(f"{m.upper():>14}" for m in metrics))
    print("-" * (25 + 15 * len(metrics)))

    for variant_name in MODEL_VARIANTS:
        if variant_name not in results:
            continue
        row = f"{variant_name:<25} "
        for m in metrics:
            vals = results[variant_name][m]
            if len(vals) > 1:
                row += f"{np.mean(vals):.4f}+/-{np.std(vals):.4f} "
            else:
                row += f"{np.mean(vals):.4f}          "
        print(row)


def print_ablation_table(ablation_results):
    """Print ablation results in a readable format."""
    print(f"\n{'='*70}")
    print("EDGE-FEATURE ABLATION RESULTS (AUC, mean +/- std)")
    print(f"{'='*70}")

    ablation_modes = ['full_edges', 'no_edges', 'random_edges', 'constant_edges']
    edge_aware_variants = {k: v for k, v in MODEL_VARIANTS.items() if v['edge_aware']}

    # Header
    print(f"{'Variant':<20} " + " ".join(f"{m:>18}" for m in ablation_modes))
    print("-" * (20 + 19 * len(ablation_modes)))

    for variant_name in edge_aware_variants:
        row = f"{variant_name:<20} "
        for mode in ablation_modes:
            run_name = f"{variant_name}_{mode}"
            if run_name in ablation_results:
                vals = ablation_results[run_name]['auc']
                row += f"{np.mean(vals):.4f}+/-{np.std(vals):.3f}   "
            else:
                row += f"{'N/A':>18} "
        print(row)

    # Compute degradation
    print(f"\n--- Degradation from full_edges (AUC drop) ---")
    for variant_name in edge_aware_variants:
        full_key = f"{variant_name}_full_edges"
        if full_key not in ablation_results:
            continue
        full_auc = np.mean(ablation_results[full_key]['auc'])
        for mode in ['no_edges', 'random_edges', 'constant_edges']:
            mode_key = f"{variant_name}_{mode}"
            if mode_key in ablation_results:
                mode_auc = np.mean(ablation_results[mode_key]['auc'])
                drop = full_auc - mode_auc
                pct = (drop / full_auc) * 100 if full_auc > 0 else 0
                print(f"  {variant_name} full→{mode}: "
                      f"{drop:+.4f} ({pct:+.1f}%)")


def save_results(all_results, dataset_name, save_dir):
    """Save all validation results to JSON."""
    os.makedirs(save_dir, exist_ok=True)

    # Convert numpy arrays to lists for JSON serialization
    serializable = {}
    for key, metrics in all_results.items():
        serializable[key] = {}
        for metric_name, values in metrics.items():
            serializable[key][metric_name] = {
                'values': [float(v) for v in values],
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
            }

    filepath = os.path.join(save_dir, f"validation_{dataset_name}.json")
    with open(filepath, 'w') as f:
        json.dump(serializable, f, indent=2)

    print(f"\n[Saved] Validation results → {filepath}")
    return filepath


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Statistical Validation Suite')
    parser.add_argument('--dataset', type=str, default='ZINC',
                        choices=['MUTAG', 'HIV', 'ZINC'],
                        help='Dataset to validate on')
    parser.add_argument('--seeds', type=int, default=10,
                        help='Number of random seeds (default: 10)')
    parser.add_argument('--folds', type=int, default=5,
                        help='Number of CV folds (default: 5)')
    parser.add_argument('--ablation_seeds', type=int, default=3,
                        help='Seeds for ablation study (default: 3)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Max epochs per run (default: 100)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--skip_kfold', action='store_true',
                        help='Skip k-fold cross-validation')
    parser.add_argument('--skip_ablation', action='store_true',
                        help='Skip ablation study')
    args = parser.parse_args()

    Config.create_dirs()
    Config.set_seed()

    # Override config dataset
    Config.DATASET_NAME = args.dataset

    all_validation = {}
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = f"{Config.SAVE_DIR}/validation_{args.dataset}_{timestamp}"

    # ── 1. MULTI-SEED ─────────────────────────────────────────
    print("\n" + "="*80)
    print("STEP 1: MULTI-SEED EXPERIMENTS")
    print("="*80)

    seed_results = multi_seed_experiment(
        args.dataset, num_seeds=args.seeds,
        num_epochs=args.epochs, patience=args.patience
    )
    print_summary_table(seed_results,
                        f"\n{'='*70}\nMULTI-SEED RESULTS ({args.seeds} seeds)\n{'='*70}")
    all_validation['multi_seed'] = seed_results

    # ── 2. K-FOLD ─────────────────────────────────────────────
    if not args.skip_kfold:
        print("\n" + "="*80)
        print("STEP 2: K-FOLD CROSS-VALIDATION")
        print("="*80)

        kfold_results = kfold_experiment(
            args.dataset, k=args.folds,
            num_epochs=args.epochs, patience=args.patience
        )
        print_summary_table(kfold_results,
                            f"\n{'='*70}\nK-FOLD RESULTS ({args.folds} folds)\n{'='*70}")
        all_validation['kfold'] = kfold_results
    else:
        print("\n[Skipping k-fold cross-validation]")

    # ── 3. WILCOXON ───────────────────────────────────────────
    print("\n" + "="*80)
    print("STEP 3: WILCOXON SIGNED-RANK TEST")
    print("="*80)

    for metric in ['auc', 'auprc', 'f1']:
        wilcoxon_results = wilcoxon_test(seed_results, metric=metric)
        all_validation[f'wilcoxon_{metric}'] = wilcoxon_results

    # ── 4. ABLATION ───────────────────────────────────────────
    if not args.skip_ablation:
        print("\n" + "="*80)
        print("STEP 4: EDGE-FEATURE ABLATION")
        print("="*80)

        ablation_results = ablation_experiment(
            args.dataset, num_seeds=args.ablation_seeds,
            num_epochs=args.epochs, patience=args.patience
        )
        print_ablation_table(ablation_results)
        all_validation['ablation'] = ablation_results
    else:
        print("\n[Skipping ablation study]")

    # ── SAVE ──────────────────────────────────────────────────
    # Flatten for saving (nested results with numpy arrays)
    save_data = {}
    for section, data in all_validation.items():
        save_data[section] = {}
        for key, metrics in data.items():
            save_data[section][key] = {}
            for metric_name, values in metrics.items():
                if isinstance(values, list):
                    save_data[section][key][metric_name] = [float(v) for v in values]
                elif isinstance(values, dict):
                    save_data[section][key][metric_name] = values
                else:
                    save_data[section][key][metric_name] = float(values)

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'validation_results.json'), 'w') as f:
        json.dump(save_data, f, indent=2)

    # ── FINAL SUMMARY ─────────────────────────────────────────
    print(f"\n\n{'='*80}")
    print(f"VALIDATION COMPLETE — {args.dataset}")
    print(f"{'='*80}")

    print(f"\n📊 Multi-Seed Summary ({args.seeds} seeds):")
    for variant_name in MODEL_VARIANTS:
        auc_vals = seed_results[variant_name]['auc']
        print(f"  {variant_name:<20} AUC: {np.mean(auc_vals):.4f} +/- {np.std(auc_vals):.4f}")

    print(f"\n📈 Significance (Wilcoxon, GCN vs each):")
    if 'wilcoxon_auc' in all_validation:
        for variant_name, w_result in all_validation['wilcoxon_auc'].items():
            sig = "✓ SIGNIFICANT" if w_result['significant'] else "✗ not significant"
            print(f"  GCN vs {variant_name:<18} p={w_result['p_value']:.4f} {sig}")

    print(f"\n📁 Results saved to: {save_dir}/")
    print(f"\n[Done] Validation complete.")


if __name__ == '__main__':
    main()
