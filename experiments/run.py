"""Main experiment runner script - orchestrates all experiments."""
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from src.utils.reproducibility import seed_everything
from src.utils.config import load_config
from src.data.cifar100 import get_cifar100_loaders
from src.models.registry import create_model
from src.training.trainer import Trainer
from src.training.kd_trainer import KDTrainer
from src.distillation.kd_logit import KDDistillationLoss
from src.distillation.attention_transfer import KDLossWithAttention
from src.distillation.adaptive_temperature import AdaptiveTemperatureScheduler
from src.utils.metrics import count_parameters


def train_teacher(config_path):
    """Train a teacher model from scratch."""
    config = load_config(config_path)
    seed_everything(config.get("seed", 42))

    device = config.get("device", "cuda")
    print(f"\n{'='*60}")
    print(f"Training Teacher: {config['teacher']['model']}")
    print(f"{'='*60}")

    train_loader, test_loader = get_cifar100_loaders(
        data_dir=config["data"]["data_dir"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"].get("num_workers", 2),
    )

    model = create_model(config["teacher"]["model"], num_classes=100)
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:.2f}M")

    trainer = Trainer(
        model, device=device, log_dir=config["logging"]["log_dir"],
        experiment_name=f"teacher_{config['teacher']['model']}"
    )

    history = trainer.fit(
        train_loader, test_loader,
        epochs=config["training"]["epochs"],
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
        weight_decay=config["training"]["weight_decay"],
        scheduler_type=config["training"]["scheduler"],
        checkpoint_dir=Path(config["logging"]["checkpoint_dir"]),
        save_best=True,
    )

    # Save final checkpoint with standard name
    ckpt_path = Path(config["logging"]["checkpoint_dir"]) / f"teacher_{config['teacher']['model']}.pt"
    trainer.save_checkpoint(ckpt_path)

    print(f"\nTeacher training complete! Best acc: {history['best_acc']:.4f}")
    return history


def train_student_baseline(config_path):
    """Train a student from scratch (no KD)."""
    config = load_config(config_path)
    seed_everything(config.get("seed", 42))

    device = config.get("device", "cuda")
    student_name = config["student"]["model"]
    print(f"\n{'='*60}")
    print(f"Training Student Baseline: {student_name}")
    print(f"{'='*60}")

    train_loader, test_loader = get_cifar100_loaders(
        data_dir=config["data"]["data_dir"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"].get("num_workers", 2),
    )

    model = create_model(student_name, num_classes=100)
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:.2f}M")

    trainer = Trainer(
        model, device=device, log_dir=config["logging"]["log_dir"],
        experiment_name=f"student_{student_name}_baseline"
    )

    history = trainer.fit(
        train_loader, test_loader,
        epochs=config["training"]["epochs"],
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
        weight_decay=config["training"]["weight_decay"],
        scheduler_type=config["training"]["scheduler"],
        checkpoint_dir=Path(config["logging"]["checkpoint_dir"]),
        save_best=True,
    )

    ckpt_path = Path(config["logging"]["checkpoint_dir"]) / f"student_{student_name}_baseline.pt"
    trainer.save_checkpoint(ckpt_path)

    print(f"\nStudent baseline training complete! Best acc: {history['best_acc']:.4f}")
    return history


def train_kd(config_path):
    """Train with Knowledge Distillation."""
    config = load_config(config_path)
    seed_everything(config.get("seed", 42))

    device = config.get("device", "cuda")
    teacher_name = config["teacher"]["model"]
    student_name = config["student"]["model"]
    method = config["distillation"]["method"]
    T = config["distillation"]["temperature"]
    alpha = config["distillation"]["alpha"]

    print(f"\n{'='*60}")
    print(f"KD Training: {teacher_name} -> {student_name}")
    print(f"Method: {method}, T={T}, alpha={alpha}")
    print(f"{'='*60}")

    train_loader, test_loader = get_cifar100_loaders(
        data_dir=config["data"]["data_dir"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"].get("num_workers", 2),
    )

    # Create teacher and load checkpoint
    teacher = create_model(teacher_name, num_classes=100)
    teacher_ckpt = torch.load(config["teacher"]["checkpoint"], map_location=device)
    teacher.load_state_dict(teacher_ckpt["model_state_dict"])
    teacher.eval()

    # Create student
    student = create_model(student_name, num_classes=100)

    # Choose KD loss
    if method == "hinton_kd":
        kd_criterion = KDDistillationLoss()
    elif method == "attention_transfer":
        kd_criterion = KDLossWithAttention(beta=config.get("beta", 1000.0))
    else:
        raise ValueError(f"Unknown distillation method: {method}")

    # Adaptive temperature
    adaptive_scheduler = None
    if config["distillation"].get("adaptive_temperature"):
        at_config = config["distillation"]["adaptive_temperature"]
        adaptive_scheduler = AdaptiveTemperatureScheduler(
            T_max=at_config.get("T_max", 20.0),
            T_min=at_config.get("T_min", 2.0),
            schedule=at_config.get("schedule", "cosine"),
            total_epochs=config["training"]["epochs"],
        )

    exp_name = f"kd_{teacher_name}_to_{student_name}_{method}_T{T}_a{alpha}"
    trainer = KDTrainer(
        teacher, student, kd_criterion,
        device=device,
        log_dir=config["logging"]["log_dir"],
        experiment_name=exp_name,
    )

    history = trainer.fit(
        train_loader, test_loader,
        epochs=config["training"]["epochs"],
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
        weight_decay=config["training"]["weight_decay"],
        scheduler_type=config["training"]["scheduler"],
        temperature=T,
        alpha=alpha,
        adaptive_t_scheduler=adaptive_scheduler,
        checkpoint_dir=Path(config["logging"]["checkpoint_dir"]),
        save_best=True,
    )

    ckpt_path = Path(config["logging"]["checkpoint_dir"]) / f"{exp_name}.pt"
    trainer.save_checkpoint(ckpt_path)

    print(f"\nKD training complete! Best acc: {history['best_acc']:.4f}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["teacher", "baseline", "kd"])
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    if args.mode == "teacher":
        train_teacher(args.config)
    elif args.mode == "baseline":
        train_student_baseline(args.config)
    elif args.mode == "kd":
        train_kd(args.config)
