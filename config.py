import torch
import os

class Config:
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Task mode: 'anomaly_detection', 'classification', 'both'
    TASK = 'both'

    # Dataset settings
    DATASET_NAME = 'ZINC'  # Options: 'MUTAG', 'HIV', 'ZINC'
    DATA_ROOT = './data'

    # Anomaly generation
    ANOMALY_RATIO = 0.15  # 15% injected anomalies
    PERTURBATION_STRATEGIES = {
        'bond_type_swap': 0.3,      # Swap bond types randomly
        'edge_addition': 0.25,      # Add spurious edges
        'edge_removal': 0.25,       # Remove critical edges
        'valency_violation': 0.2,   # Create chemically invalid valencies
    }

    # Model architecture
    HIDDEN_DIM = 128
    NUM_LAYERS = 3
    DROPOUT = 0.3

    # Edge feature dimensions
    NUM_BOND_TYPES = 4  # single, double, triple, aromatic

    # Training
    BATCH_SIZE = 128
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 5e-4
    NUM_EPOCHS = 100
    EARLY_STOPPING_PATIENCE = 20
    GRADIENT_CLIP = 1.0  # Max gradient norm

    # Early stopping metric: 'auc' or 'auprc'
    # Use 'auprc' for class-imbalanced datasets like HIV
    # For ZINC anomaly detection (balanced injection), 'auc' works well too
    EARLY_STOPPING_METRIC = 'auprc'

    # ZINC-specific: whether to inject anomalies into val/test for evaluation
    # ZINC is a regression dataset with no natural binary labels,
    # so we inject anomalies into ALL splits for meaningful AUC/AUPRC evaluation
    ZINC_INJECT_ALL_SPLITS = True

    # ZINC-specific: number of atom types for one-hot encoding
    ZINC_NUM_ATOM_TYPES = 28

    # Evaluation
    SEED = 42

    # Visualization
    UMAP_N_NEIGHBORS = 15
    UMAP_MIN_DIST = 0.1

    # Output
    SAVE_DIR = './results'
    CHECKPOINT_DIR = './checkpoints'

    @classmethod
    def create_dirs(cls):
        os.makedirs(cls.SAVE_DIR, exist_ok=True)
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cls.DATA_ROOT, exist_ok=True)

    @classmethod
    def set_seed(cls, seed=None):
        """Set random seeds for reproducibility"""
        if seed is None:
            seed = cls.SEED
        import random
        random.seed(seed)
        import numpy as np
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


# Variant configurations for ablation study
MODEL_VARIANTS = {
    'GCN_baseline': {
        'edge_aware': False,
        'edge_mechanism': None,
        'description': 'Standard GCN (bond-blind)'
    },
    'GINE_concat': {
        'edge_aware': True,
        'edge_mechanism': 'concat',
        'description': 'GINE with edge concatenation'
    },
    'GINE_additive': {
        'edge_aware': True,
        'edge_mechanism': 'additive',
        'description': 'GINE with additive projection'
    },
    'GINE_gating': {
        'edge_aware': True,
        'edge_mechanism': 'gating',
        'description': 'GINE with edge gating'
    }
}
