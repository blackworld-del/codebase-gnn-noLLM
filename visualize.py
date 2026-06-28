"""
Visualization utilities for model analysis.
Uses Agg backend for headless environments.
"""

import matplotlib
matplotlib.use('Agg')  # Must be before pyplot import
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from sklearn.manifold import TSNE
import os

# Font setup for potential CJK characters
try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
except:
    pass
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_training_history(train_losses, val_metrics, save_path=None):
    """Plot training loss and validation metrics over epochs"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Training loss
    axes[0].plot(train_losses, 'b-', alpha=0.7)
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')

    # Validation AUC
    val_aucs = [m['auc'] for m in val_metrics]
    axes[1].plot(val_aucs, 'r-', alpha=0.7)
    axes[1].set_title('Validation AUC')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('AUC')

    # Validation AUPRC
    val_auprcs = [m['auprc'] for m in val_metrics]
    axes[2].plot(val_auprcs, 'g-', alpha=0.7)
    axes[2].set_title('Validation AUPRC')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('AUPRC')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_umap_embeddings(embeddings, labels, title='UMAP Projection', save_path=None):
    """Plot UMAP projection of learned embeddings"""
    try:
        import umap
    except ImportError:
        print("[Warning] umap-learn not installed, using t-SNE instead")
        return plot_tsne_embeddings(embeddings, labels, title, save_path)

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embedding_2d = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(embedding_2d[:, 0], embedding_2d[:, 1],
                        c=labels, cmap='coolwarm', alpha=0.6, s=10)
    ax.set_title(title)
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    plt.colorbar(scatter, label='Class (0=Normal, 1=Anomaly)')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_tsne_embeddings(embeddings, labels, title='t-SNE Projection', save_path=None):
    """Plot t-SNE projection as fallback"""
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embedding_2d = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(embedding_2d[:, 0], embedding_2d[:, 1],
                        c=labels, cmap='coolwarm', alpha=0.6, s=10)
    ax.set_title(title)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    plt.colorbar(scatter, label='Class (0=Normal, 1=Anomaly)')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_roc_curve(labels, scores, model_name, save_path=None):
    """Plot ROC curve"""
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, 'b-', lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve - {model_name}')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_pr_curve(labels, scores, model_name, save_path=None):
    """Plot Precision-Recall curve"""
    from sklearn.metrics import precision_recall_curve, average_precision_score

    precision, recall, _ = precision_recall_curve(labels, scores)
    avg_precision = average_precision_score(labels, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, 'g-', lw=2,
            label=f'{model_name} (AP = {avg_precision:.4f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'Precision-Recall Curve - {model_name}')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm, save_path=None):
    """Plot confusion matrix"""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title('Confusion Matrix')
    plt.colorbar(im)
    classes = ['Normal', 'Anomaly']
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_model_comparison(comparison_metrics, metric='auc', save_path=None):
    """Bar chart comparing models on a specific metric"""
    models = list(comparison_metrics.keys())
    values = [comparison_metrics[m][metric] for m in models]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, values, color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0'])
    ax.set_ylabel(metric.upper())
    ax.set_title(f'Model Comparison - {metric.upper()}')
    ax.set_ylim(0, 1.05)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_anomaly_score_distribution(normal_scores, anomaly_scores, save_path=None):
    """Plot distribution of anomaly scores for normal vs anomalous samples"""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(normal_scores, bins=50, alpha=0.5, label='Normal', color='blue', density=True)
    ax.hist(anomaly_scores, bins=50, alpha=0.5, label='Anomaly', color='red', density=True)
    ax.set_xlabel('Anomaly Score')
    ax.set_ylabel('Density')
    ax.set_title('Anomaly Score Distribution')
    ax.legend(loc='best')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
