"""t-SNE analysis for comparing learned representations across models."""
import numpy as np
import torch
from sklearn.manifold import TSNE
from pathlib import Path


@torch.no_grad()
def extract_features(model, loader, device="cuda", max_batches=None):
    """Extract penultimate features from a model for all (or some) batches."""
    model.eval()
    model.to(device)

    features_list = []
    labels_list = []

    for i, (inputs, targets) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        inputs = inputs.to(device)
        _, feats = model(inputs)
        features_list.append(feats.cpu().numpy())
        labels_list.append(targets.numpy())

    features = np.concatenate(features_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return features, labels


def compute_tsne(features, n_components=2, perplexity=30, random_state=42):
    """Compute t-SNE embedding."""
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state, n_iter=1000)
    return tsne.fit_transform(features)


def compute_silhouette_score(features, labels):
    """Compute silhouette score as a quantitative measure of clustering quality."""
    from sklearn.metrics import silhouette_score
    # Subsample for efficiency
    n_samples = min(5000, len(features))
    idx = np.random.choice(len(features), n_samples, replace=False)
    return silhouette_score(features[idx], labels[idx])
