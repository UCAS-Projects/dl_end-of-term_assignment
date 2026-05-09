"""
Hinton's Knowledge Distillation Loss (2015).

L_KD = (1-alpha) * CE + alpha * T^2 * KL(softmax(teacher/T) || softmax(student/T))

The T^2 scaling keeps gradient magnitude constant when temperature changes
(Hinton et al. 2015, Section 2.1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KLLoss(nn.Module):
    """KL-divergence loss between student and teacher logits, with T^2 scaling."""

    def forward(self, student_logits, teacher_logits, temperature):
        s = F.log_softmax(student_logits / temperature, dim=1)
        t = F.softmax(teacher_logits / temperature, dim=1)
        kl = F.kl_div(s, t, reduction="batchmean")
        return temperature**2 * kl


class KDDistillationLoss(nn.Module):
    """
    Hinton Knowledge Distillation loss.

    total = (1 - alpha) * CE(student, labels) + alpha * T^2 * KL(teacher || student)
    """

    def __init__(self):
        super().__init__()
        self.kl_loss = KLLoss()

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
        total = (1 - alpha) * ce + alpha * kd

        return {
            "total": total,
            "ce_loss": ce,
            "kd_loss": kd,
        }
