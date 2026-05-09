"""Confidence and calibration analysis for model predictions."""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_calibration_curve(logits, targets, n_bins=15):
    """Compute reliability diagram data: per-bin accuracy and confidence.

    Returns:
        bin_accuracies: mean accuracy per bin
        bin_confidences: mean confidence per bin
        bin_sizes: number of samples per bin
    """
    probs = F.softmax(logits, dim=1) if isinstance(logits, torch.Tensor) else None
    if isinstance(logits, np.ndarray):
        logits = torch.from_numpy(logits)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)

    probs = F.softmax(logits, dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = predictions.eq(targets).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

    bin_accuracies = []
    bin_confidences = []
    bin_sizes = []

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        n_b = in_bin.sum().item()

        if n_b == 0:
            bin_accuracies.append(0.0)
            bin_confidences.append(bin_centers[i].item())
            bin_sizes.append(0)
        else:
            bin_accuracies.append(correct[in_bin].mean().item())
            bin_confidences.append(confidences[in_bin].mean().item())
            bin_sizes.append(n_b)

    return bin_accuracies, bin_confidences, bin_sizes


def compute_ece(logits, targets, n_bins=15):
    """Compute Expected Calibration Error."""
    bin_accs, bin_confs, bin_sizes = compute_calibration_curve(logits, targets, n_bins)
    total = sum(bin_sizes)
    ece = sum(
        (s / total) * abs(acc - conf)
        for acc, conf, s in zip(bin_accs, bin_confs, bin_sizes)
        if s > 0
    )
    return ece


@torch.no_grad()
def analyze_predictions(model, loader, device="cuda"):
    """Full prediction analysis: accuracy, ECE, confidences, calibration data."""
    model.eval()
    model.to(device)

    all_logits = []
    all_targets = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits, _ = model(inputs)
        all_logits.append(logits.cpu())
        all_targets.append(targets)

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)

    probs = F.softmax(logits, dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = predictions.eq(targets)
    accuracy = correct.float().mean().item()

    ece = compute_ece(logits, targets)
    bin_accs, bin_confs, bin_sizes = compute_calibration_curve(logits, targets)

    return {
        "accuracy": accuracy,
        "ece": ece,
        "confidences": confidences.numpy(),
        "predictions": predictions.numpy(),
        "targets": targets.numpy(),
        "correct": correct.numpy(),
        "bin_accuracies": bin_accs,
        "bin_confidences": bin_confs,
        "bin_sizes": bin_sizes,
    }
