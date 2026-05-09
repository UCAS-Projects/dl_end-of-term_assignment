"""Standard training utilities."""
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from src.utils.metrics import compute_metrics
from src.utils.reproducibility import seed_everything


class Trainer:
    """Standard supervised training loop."""

    def __init__(self, model, device="cuda", log_dir=None, experiment_name="train"):
        self.model = model.to(device)
        self.device = device
        self.experiment_name = experiment_name
        self.writer = SummaryWriter(str(Path(log_dir) / experiment_name)) if log_dir else None

        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
        self.best_acc = 0.0
        self.best_epoch = 0

    def train_epoch(self, loader, optimizer, criterion, epoch):
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        n_batches = len(loader)

        pbar = tqdm(loader, desc=f"Epoch {epoch}")
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            optimizer.zero_grad()
            logits, _ = self.model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            metrics = compute_metrics(logits, targets)
            total_loss += metrics["loss"]
            total_acc += metrics["top1"]

            pbar.set_postfix({"loss": f"{metrics['loss']:.3f}", "acc": f"{metrics['top1']:.3f}"})

            if self.writer:
                step = epoch * n_batches + batch_idx
                self.writer.add_scalar("train/loss", metrics["loss"], step)
                self.writer.add_scalar("train/acc", metrics["top1"], step)

        return total_loss / n_batches, total_acc / n_batches

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0

        for inputs, targets in loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            logits, _ = self.model(inputs)
            loss = nn.functional.cross_entropy(logits, targets)
            metrics = compute_metrics(logits, targets)
            total_loss += loss.item()
            total_acc += metrics["top1"]

        n = len(loader)
        return total_loss / n, total_acc / n

    def fit(self, train_loader, val_loader, epochs=200, lr=0.1, momentum=0.9, weight_decay=5e-4, scheduler_type="cosine", checkpoint_dir=None, save_best=True):
        """Full training loop."""
        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
        criterion = nn.CrossEntropyLoss()

        if scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        elif scheduler_type == "step":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)
        else:
            scheduler = None

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, epoch)
            val_loss, val_acc = self.validate(val_loader)

            if scheduler:
                scheduler.step()

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            if self.writer:
                self.writer.add_scalar("val/loss", val_loss, epoch)
                self.writer.add_scalar("val/acc", val_acc, epoch)
                self.writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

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
                "model_state_dict": self.model.state_dict(),
                "best_acc": self.best_acc,
                "best_epoch": self.best_epoch,
            },
            path,
        )
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.best_acc = ckpt.get("best_acc", 0.0)
        print(f"Loaded checkpoint from {path} (best acc: {self.best_acc:.4f})")
