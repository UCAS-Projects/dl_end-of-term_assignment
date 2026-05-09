"""Evaluation metrics."""
import torch


def topk_accuracy(logits, targets, k=1):
    """Compute top-k accuracy."""
    _, pred = logits.topk(k, dim=1)
    correct = pred.eq(targets.view(-1, 1).expand_as(pred))
    return correct.float().sum().item() / targets.size(0)


def count_parameters(model):
    """Count trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def expected_calibration_error(logits, targets, n_bins=15):
    """
    Compute Expected Calibration Error (ECE).

    ECE measures how well the predicted confidences match accuracy.
    Lower is better.
    """
    probs = torch.softmax(logits, dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = predictions.eq(targets).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() == 0:
            continue
        n_b = in_bin.sum().float()
        acc_b = correct[in_bin].mean()
        conf_b = confidences[in_bin].mean()
        ece += (n_b / len(targets)) * torch.abs(acc_b - conf_b)

    return ece.item()


def compute_metrics(logits, targets):
    """Compute a dict of standard metrics."""
    return {
        "top1": topk_accuracy(logits, targets, k=1),
        "top5": topk_accuracy(logits, targets, k=5),
        "loss": torch.nn.functional.cross_entropy(logits, targets).item(),
    }
