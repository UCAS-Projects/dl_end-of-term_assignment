"""
Adaptive Temperature Scheduling for Knowledge Distillation.

Key insight: early in training, high T provides rich inter-class similarity
information. Later, as the student becomes more confident, lower T helps
focus on fine-grained discrimination.

T(epoch) = T_min + (T_max - T_min) * decay(epoch / total_epochs)
"""

import math


class AdaptiveTemperatureScheduler:
    """Schedules distillation temperature during training.

    Args:
        T_max: Maximum temperature (start of training)
        T_min: Minimum temperature (end of training)
        schedule: Decay schedule type ("cosine", "linear", "step", "exponential")
        total_epochs: Total number of training epochs
    """

    def __init__(self, T_max=20.0, T_min=2.0, schedule="cosine", total_epochs=200):
        self.T_max = T_max
        self.T_min = T_min
        self.schedule = schedule
        self.total_epochs = total_epochs

    def get_temperature(self, epoch):
        """Get temperature for the given epoch (0-indexed)."""
        if self.total_epochs <= 1:
            return self.T_min

        progress = epoch / (self.total_epochs - 1)
        return self.T_min + (self.T_max - self.T_min) * self._decay(progress)

    def _decay(self, progress):
        """Compute decay factor in [0, 1] based on schedule type."""
        progress = max(0.0, min(1.0, progress))

        if self.schedule == "cosine":
            return 0.5 * (1 + math.cos(math.pi * progress))
        elif self.schedule == "linear":
            return 1.0 - progress
        elif self.schedule == "exponential":
            return math.exp(-4.0 * progress)
        elif self.schedule == "step":
            return 1.0 if progress < 0.5 else 0.0
        elif self.schedule == "step_third":
            # T_max for first 1/3, T_min after
            return 1.0 if progress < 1.0 / 3 else 0.0
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")


def get_temperature_schedule(name, T_max=20.0, T_min=2.0, total_epochs=200):
    """Factory function for creating adaptive temperature schedulers."""
    return AdaptiveTemperatureScheduler(
        T_max=T_max, T_min=T_min, schedule=name, total_epochs=total_epochs
    )
