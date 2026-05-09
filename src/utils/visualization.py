"""Visualization helpers for analysis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12


def plot_accuracy_curves(histories, labels, save_path, title="Training Curves"):
    """Plot training/validation accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for history, label in zip(histories, labels):
        axes[0].plot(history["train_acc"], label=label)
        axes[0].set_title("Train Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(history["val_acc"], label=label)
        axes[1].set_title("Validation Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_temperature_sensitivity(results, save_path):
    """Plot top-1 accuracy vs. temperature."""
    temps = [r["temperature"] for r in results]
    accs = [r["top1"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(temps, accs, "o-", linewidth=2, markersize=8)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Knowledge Distillation: Temperature Sensitivity")
    ax.set_xscale("log", base=2)
    ax.grid(alpha=0.3)
    ax.set_xticks(temps)
    ax.set_xticklabels([str(t) for t in temps])
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_capacity_gap(results, save_path):
    """Bar chart: student-only vs student+KD for different capacity gaps."""
    labels = [r["label"] for r in results]
    student_accs = [r["student_only"] for r in results]
    kd_accs = [r["student_kd"] for r in results]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, student_accs, width, label="Student Only", color="#3498db")
    bars2 = ax.bar(x + width / 2, kd_accs, width, label="Student + KD", color="#e74c3c")

    ax.set_xlabel("Teacher → Student Pair")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Knowledge Distillation: Capacity Gap Analysis")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Annotate differences
    for i, (s, k) in enumerate(zip(student_accs, kd_accs)):
        diff = k - s
        color = "green" if diff > 0 else "red"
        ax.annotate(f"{diff:+.2f}%", (x[i], max(s, k) + 0.5), ha="center", fontsize=10, color=color)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confidence_distribution(confidences_list, labels, save_path):
    """Plot confidence histograms for multiple models."""
    fig, axes = plt.subplots(1, len(confidences_list), figsize=(5 * len(confidences_list), 4), sharey=True)
    if len(confidences_list) == 1:
        axes = [axes]

    for ax, confs, label in zip(axes, confidences_list, labels):
        ax.hist(confs, bins=20, range=(0, 1), alpha=0.7, color="#3498db", edgecolor="black")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Count")
        ax.set_title(f"{label}\n(mean={np.mean(confs):.3f})")
        ax.axvline(np.mean(confs), color="red", linestyle="--", linewidth=1.5)

    plt.suptitle("Prediction Confidence Distribution")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_tsne(features_list, labels_list, titles, save_path, n_classes=10):
    """Plot t-SNE visualization of features."""
    from sklearn.manifold import TSNE

    fig, axes = plt.subplots(1, len(features_list), figsize=(6 * len(features_list), 5))
    if len(features_list) == 1:
        axes = [axes]

    # Select subset of classes
    unique_classes = sorted(set(labels_list[0].tolist()))[:n_classes]
    cmap = plt.cm.tab10

    for ax, feats, lbls, title in zip(axes, features_list, labels_list, titles):
        # Subsample and select classes
        mask = np.isin(lbls, unique_classes)
        feats_sub = feats[mask][:2000]  # limit points for speed
        lbls_sub = lbls[mask][:2000]

        if len(feats_sub) > 1:
            tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
            embedded = tsne.fit_transform(feats_sub)

            for c in unique_classes:
                idx = lbls_sub == c
                ax.scatter(embedded[idx, 0], embedded[idx, 1], s=10, alpha=0.6,
                           color=cmap(c % 10), label=f"Class {c}")

        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.12, 0.5), fontsize=8)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
