"""
Attention Transfer (Zagoruyko & Komodakis, 2017).

Attention map at spatial location (i,j) for layer with C channels:
    A(i,j) = sum_c |F(i,j,c)|^p

Normalized and matched via L2 loss between student and teacher attention maps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionTransferLoss(nn.Module):
    """Attention Transfer loss computation.

    Args:
        p: Power for attention computation (default 2, i.e., squared activations)
    """

    def __init__(self, p=2):
        super().__init__()
        self.p = p

    def attention_map(self, features):
        """Compute spatial attention map from features.

        Args:
            features: (B, C, H, W) tensor

        Returns:
            attention: (B, H*W) normalized attention map
        """
        # Sum over channels with power p
        att = features.abs().pow(self.p).sum(dim=1)  # (B, H, W)
        att = att.view(att.size(0), -1)  # (B, H*W)
        # L2 normalize
        att = F.normalize(att, p=2, dim=1)
        return att

    def forward(self, student_features, teacher_features):
        """Compute AT loss from dicts of intermediate features.

        Assumes matching keys in student and teacher feature dicts.
        """
        loss = 0.0
        count = 0

        for key in student_features:
            if key in teacher_features:
                s_att = self.attention_map(student_features[key])
                t_att = self.attention_map(teacher_features[key])
                loss += F.mse_loss(s_att, t_att.detach())
                count += 1

        return loss / count if count > 0 else 0.0


class KDLossWithAttention(nn.Module):
    """Combined KD + Attention Transfer loss.

    L_total = (1-alpha) * CE + alpha * T^2 * KL + beta * AT
    """

    def __init__(self, beta=1000.0, at_p=2):
        super().__init__()
        from src.distillation.kd_logit import KLLoss

        self.kl_loss = KLLoss()
        self.at_loss_fn = AttentionTransferLoss(p=at_p)
        self.beta = beta

    def forward(
        self,
        student_logits,
        teacher_logits,
        labels,
        temperature=4.0,
        alpha=0.5,
        student_features=None,
        teacher_features=None,
    ):
        ce = F.cross_entropy(student_logits, labels)
        kd = self.kl_loss(student_logits, teacher_logits, temperature)

        at = 0.0
        if student_features is not None and teacher_features is not None:
            at = self.at_loss_fn(student_features, teacher_features)

        total = (1 - alpha) * ce + alpha * kd + self.beta * at

        return {
            "total": total,
            "ce_loss": ce,
            "kd_loss": kd,
            "at_loss": at if isinstance(at, torch.Tensor) else torch.tensor(at),
        }
