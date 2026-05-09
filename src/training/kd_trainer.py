"""Knowledge Distillation training loop."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from src.utils.metrics import compute_metrics


class KDTrainer:
    """Trainer for Knowledge Distillation with flexible loss composition."""

    def __init__(self, teacher, student, kd_criterion, device="cuda", log_dir=None, experiment_name="kd_train"):
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.kd_criterion = kd_criterion
        self.device = device
        self.experiment_name = experiment_name
        self.writer = SummaryWriter(str(Path(log_dir) / experiment_name)) if log_dir else None

        # Freeze teacher
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
        self.best_acc = 0.0
        self.best_epoch = 0

    def train_epoch(self, loader, optimizer, epoch, temperature, alpha):
        self.student.train()
        total_loss = 0.0
        total_acc = 0.0
        n_batches = len(loader)

        pbar = tqdm(loader, desc=f"Epoch {epoch}")
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            optimizer.zero_grad()

            # Forward through student and teacher
            s_logits, s_penultimate = self.student(inputs)
            with torch.no_grad():
                t_logits, t_penultimate = self.teacher(inputs)

            # KD loss
            loss_dict = self.kd_criterion(
                student_logits=s_logits,
                teacher_logits=t_logits,
                labels=targets,
                temperature=temperature,
                alpha=alpha,
                student_features=self.student.features,
                teacher_features=self.teacher.features,
            )

            if isinstance(loss_dict, dict):
                total = loss_dict["total"]
            else:
                total = loss_dict
                loss_dict = {"total": total}

            total.backward()
            optimizer.step()

            metrics = compute_metrics(s_logits, targets)
            total_loss += metrics["loss"]
            total_acc += metrics["top1"]

            pbar.set_postfix({"loss": f"{total.item():.3f}", "acc": f"{metrics['top1']:.3f}"})

            if self.writer:
                step = epoch * n_batches + batch_idx
                for k, v in loss_dict.items():
                    if isinstance(v, torch.Tensor):
                        self.writer.add_scalar(f"train/{k}", v.item(), step)

        return total_loss / n_batches, total_acc / n_batches

    @torch.no_grad()
    def validate(self, loader):
        self.student.eval()
        total_loss = 0.0
        total_acc = 0.0

        for inputs, targets in loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            logits, _ = self.student(inputs)
            loss = F.cross_entropy(logits, targets)
            metrics = compute_metrics(logits, targets)
            total_loss += loss.item()
            total_acc += metrics["top1"]

        n = len(loader)
        return total_loss / n, total_acc / n

    def fit(self, train_loader, val_loader, epochs=200, lr=0.1, momentum=0.9, weight_decay=5e-4, scheduler_type="cosine", temperature=4.0, alpha=0.5, adaptive_t_scheduler=None, checkpoint_dir=None, save_best=True):
        """Full KD training loop with optional adaptive temperature."""
        optimizer = torch.optim.SGD(
            self.student.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )

        if scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        elif scheduler_type == "step":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)
        else:
            scheduler = None

        for epoch in range(1, epochs + 1):
            # Get current temperature
            if adaptive_t_scheduler:
                current_T = adaptive_t_scheduler.get_temperature(epoch - 1)
            else:
                current_T = temperature

            train_loss, train_acc = self.train_epoch(train_loader, optimizer, epoch, current_T, alpha)

            if scheduler:
                scheduler.step()

            val_loss, val_acc = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            if self.writer:
                self.writer.add_scalar("val/loss", val_loss, epoch)
                self.writer.add_scalar("val/acc", val_acc, epoch)
                self.writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
                self.writer.add_scalar("temperature", current_T, epoch)

            print(f"Epoch {epoch:3d} | T={current_T:.1f} | Train Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            if val_acc > self.best_acc and save_best and checkpoint_dir:
                self.best_acc = val_acc
                self.best_epoch = epoch
                self.save_checkpoint(checkpoint_dir / f"{self.experiment_name}_best.pt")

        if checkpoint_dir:
            self.save_checkpoint(checkpoint_dir / f"{self.experiment_name}_last.pt")

        return {
            "train_acc": self.train_accs,
            "train_loss": self.train_losses,
            "val_acc": self.val_accs,
            "val_loss": self.val_losses,
            "best_acc": self.best_acc,
            "best_epoch": self.best_epoch,
        }

    def save_checkpoint(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.student.state_dict(),
                "best_acc": self.best_acc,
                "best_epoch": self.best_epoch,
            },
            path,
        )
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.student.load_state_dict(ckpt["model_state_dict"])
        self.best_acc = ckpt.get("best_acc", 0.0)
        print(f"Loaded checkpoint from {path} (best acc: {self.best_acc:.4f})")
