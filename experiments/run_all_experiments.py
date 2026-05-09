"""
Run all experiments for the Knowledge Distillation project.

Experiments:
  1. Reproduce classic KD results
  2. Temperature sensitivity analysis
  3. Teacher-student capacity gap
  4. Cross-architecture distillation
  5. t-SNE visualization
  6. Confidence distribution & ECE
  7. Adaptive temperature scheduling (proposed improvement)
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from src.utils.reproducibility import seed_everything
from src.data.cifar100 import get_cifar100_loaders
from src.models.registry import create_model
from src.training.trainer import Trainer
from src.training.kd_trainer import KDTrainer
from src.distillation.kd_logit import KDDistillationLoss
from src.distillation.attention_transfer import KDLossWithAttention
from src.distillation.adaptive_temperature import AdaptiveTemperatureScheduler
from src.utils.metrics import count_parameters, topk_accuracy, expected_calibration_error
from src.utils.visualization import (
    plot_accuracy_curves, plot_temperature_sensitivity,
    plot_capacity_gap, plot_confidence_distribution, plot_tsne
)

RESULTS_DIR = Path("results")
TABLES_DIR = RESULTS_DIR / "tables"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
LOG_DIR = RESULTS_DIR / "logs"
FIG_DIR = RESULTS_DIR / "figures"

device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 128
EPOCHS = 200


def load_teacher(model_name):
    """Load a pre-trained teacher model."""
    model = create_model(model_name, num_classes=100)
    ckpt_path = CHECKPOINT_DIR / f"teacher_{model_name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def train_model(model, train_loader, test_loader, epochs, lr, exp_name):
    """Train a model from scratch (standard CE training)."""
    trainer = Trainer(model, device=device, log_dir=LOG_DIR, experiment_name=exp_name)
    history = trainer.fit(
        train_loader, test_loader,
        epochs=epochs, lr=lr,
        scheduler_type="cosine",
        checkpoint_dir=CHECKPOINT_DIR,
        save_best=True,
    )
    return history, model


def train_kd_model(teacher, student, train_loader, test_loader, epochs, lr, T, alpha, exp_name, at_loss=None, adaptive_t=None):
    """Train a student with Knowledge Distillation."""
    kd_criterion = at_loss if at_loss else KDDistillationLoss()
    trainer = KDTrainer(
        teacher, student, kd_criterion,
        device=device, log_dir=LOG_DIR, experiment_name=exp_name,
    )
    history = trainer.fit(
        train_loader, test_loader,
        epochs=epochs, lr=lr,
        temperature=T, alpha=alpha,
        adaptive_t_scheduler=adaptive_t,
        scheduler_type="cosine",
        checkpoint_dir=CHECKPOINT_DIR,
        save_best=True,
    )
    return history, student


@torch.no_grad()
def evaluate_model(model, loader):
    """Evaluate model and return metrics + confidences + features."""
    model.eval()
    all_logits = []
    all_targets = []
    all_features = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits, features = model(inputs)
        all_logits.append(logits.cpu())
        all_targets.append(targets)
        all_features.append(features.cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    features = torch.cat(all_features)

    confidences = torch.softmax(logits, dim=1).max(dim=1).values.numpy()
    predictions = logits.argmax(dim=1)
    acc = predictions.eq(targets).float().mean().item()
    ece = expected_calibration_error(logits, targets)

    return {
        "accuracy": acc,
        "ece": ece,
        "confidences": confidences,
        "logits": logits.numpy(),
        "targets": targets.numpy(),
        "features": features.numpy(),
    }


def exp1_reproduce_kd():
    """Experiment 1: Reproduce classic KD results."""
    print("\n" + "="*70)
    print("Experiment 1: Reproduce Classic KD (Hinton 2015) + Attention Transfer")
    print("="*70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    results = {}

    # (a) Student baselines
    for student_name, lr in [("resnet18", 0.1), ("wrn16_2", 0.1)]:
        print(f"\n--- Training baseline: {student_name} ---")
        seed_everything(42)
        student = create_model(student_name, num_classes=100)
        history, _ = train_model(student, train_loader, test_loader, EPOCHS, lr, f"baseline_{student_name}")
        eval_result = evaluate_model(student, test_loader)
        results[f"baseline_{student_name}"] = {
            "accuracy": eval_result["accuracy"] * 100,
            "ece": eval_result["ece"],
            "params_M": count_parameters(student),
        }

    # (b) KD: WRN-40-2 -> WRN-16-2 (Hinton KD)
    for teacher_name, student_name, method, T, alpha, beta, lr in [
        ("wrn40_2", "wrn16_2", "hinton_kd", 4.0, 0.5, None, 0.05),
        ("resnet50", "resnet18", "hinton_kd", 4.0, 0.5, None, 0.05),
        ("wrn40_2", "wrn16_2", "attention_transfer", 4.0, 0.5, 1000.0, 0.05),
        ("resnet50", "resnet18", "attention_transfer", 4.0, 0.5, 1000.0, 0.05),
    ]:
        print(f"\n--- KD: {teacher_name} -> {student_name} ({method}) ---")
        seed_everything(42)
        teacher = load_teacher(teacher_name)
        student = create_model(student_name, num_classes=100)

        at_loss = KDLossWithAttention(beta=beta) if method == "attention_transfer" else None
        exp_name = f"kd_{teacher_name}_to_{student_name}_{method}"
        history, student = train_kd_model(teacher, student, train_loader, test_loader, EPOCHS, lr, T, alpha, exp_name, at_loss=at_loss)
        eval_result = evaluate_model(student, test_loader)

        results[f"kd_{teacher_name}_to_{student_name}_{method}"] = {
            "accuracy": eval_result["accuracy"] * 100,
            "ece": eval_result["ece"],
            "params_M": count_parameters(student),
        }

    # Save results
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "exp1_reproduce.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print table
    print("\n" + "-"*70)
    print(f"{'Method':<40} {'Top-1':>8} {'ECE':>8} {'Params':>10}")
    print("-"*70)
    for k, v in results.items():
        print(f"{k:<40} {v['accuracy']:>7.2f}% {v['ece']:>7.4f} {v['params_M']:>7.2f}M")

    return results


def exp2_temperature_sweep():
    """Experiment 2: Temperature sensitivity."""
    print("\n" + "="*70)
    print("Experiment 2: Temperature Sensitivity Analysis")
    print("="*70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    teacher = load_teacher("wrn40_2")
    temperatures = [1, 2, 4, 8, 16, 32]
    results = []

    for T in temperatures:
        print(f"\n--- Temperature T={T} ---")
        seed_everything(42)
        student = create_model("wrn16_2", num_classes=100)
        _, student = train_kd_model(
            teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=T, alpha=0.5,
            exp_name=f"temp_sweep_T{T}"
        )
        eval_result = evaluate_model(student, test_loader)
        results.append({"temperature": T, "top1": eval_result["accuracy"] * 100, "ece": eval_result["ece"]})

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "exp2_temperature.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_temperature_sensitivity(results, FIG_DIR / "temperature" / "temp_sensitivity.png")

    print("\n" + "-"*40)
    print(f"{'T':>5} {'Top-1':>10} {'ECE':>10}")
    print("-"*40)
    for r in results:
        print(f"{r['temperature']:>5} {r['top1']:>9.2f}% {r['ece']:>9.4f}")

    return results


def exp3_capacity_gap():
    """Experiment 3: Teacher-student capacity gap."""
    print("\n" + "="*70)
    print("Experiment 3: Capacity Gap Analysis (Cho & Hariharan 2019)")
    print("="*70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    pairs = [
        ("wrn40_2", "wrn16_2", "Small gap (same family)"),
        ("resnet50", "resnet18", "Medium gap (same family)"),
        ("wrn40_2", "resnet18", "Cross-family gap"),
        ("resnet50", "wrn16_2", "Large gap (cross-family)"),
    ]
    results = []

    for teacher_name, student_name, label in pairs:
        print(f"\n--- {label}: {teacher_name} -> {student_name} ---")

        # Student only
        seed_everything(42)
        student_only = create_model(student_name, num_classes=100)
        history_s, s_model = train_model(student_only, train_loader, test_loader, EPOCHS, 0.1, f"gap_student_{student_name}")
        eval_s = evaluate_model(s_model, test_loader)

        # Student + KD
        seed_everything(42)
        teacher = load_teacher(teacher_name)
        student_kd = create_model(student_name, num_classes=100)
        _, kd_model = train_kd_model(
            teacher, student_kd, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=4.0, alpha=0.5,
            exp_name=f"gap_kd_{teacher_name}_{student_name}"
        )
        eval_kd = evaluate_model(kd_model, test_loader)

        results.append({
            "label": label,
            "teacher": teacher_name,
            "student": student_name,
            "student_only": eval_s["accuracy"] * 100,
            "student_kd": eval_kd["accuracy"] * 100,
            "ece_student": eval_s["ece"],
            "ece_kd": eval_kd["ece"],
            "improvement": (eval_kd["accuracy"] - eval_s["accuracy"]) * 100,
        })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "exp3_capacity_gap.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_capacity_gap(results, FIG_DIR / "capacity_gap" / "capacity_gap.png")

    print("\n" + "-"*80)
    print(f"{'Pair':<35} {'Student':>10} {'KD':>10} {'Delta':>10}")
    print("-"*80)
    for r in results:
        print(f"{r['label']:<35} {r['student_only']:>9.2f}% {r['student_kd']:>9.2f}% {r['improvement']:>+9.2f}%")

    return results


def exp4_cross_architecture():
    """Experiment 4: Cross-architecture distillation + AT ablation."""
    print("\n" + "="*70)
    print("Experiment 4: Cross-Architecture Distillation & AT Ablation")
    print("="*70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    configs = [
        # (teacher, student, method, label)
        ("wrn40_2", "wrn16_2", "hinton_kd", "Same-family: WRN→WRN"),
        ("resnet50", "resnet18", "hinton_kd", "Same-family: RN→RN"),
        ("resnet50", "wrn16_2", "hinton_kd", "Cross: ResNet→WRN"),
        ("wrn40_2", "resnet18", "hinton_kd", "Cross: WRN→ResNet"),
    ]
    results = []

    for teacher_name, student_name, method, label in configs:
        print(f"\n--- {label} ---")
        seed_everything(42)
        teacher = load_teacher(teacher_name)
        student = create_model(student_name, num_classes=100)
        _, student = train_kd_model(
            teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=4.0, alpha=0.5,
            exp_name=f"cross_{teacher_name}_{student_name}"
        )
        eval_result = evaluate_model(student, test_loader)
        results.append({
            "label": label,
            "teacher": teacher_name,
            "student": student_name,
            "accuracy": eval_result["accuracy"] * 100,
            "ece": eval_result["ece"],
        })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "exp4_cross_arch.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "-"*60)
    print(f"{'Configuration':<30} {'Top-1':>10} {'ECE':>10}")
    print("-"*60)
    for r in results:
        print(f"{r['label']:<30} {r['accuracy']:>9.2f}% {r['ece']:>9.4f}")

    return results


def exp5_tsne():
    """Experiment 5: t-SNE visualization of learned representations."""
    print("\n" + "="*70)
    print("Experiment 5: t-SNE Feature Visualization")
    print("="*70)

    _, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=2)

    # Load models
    models_to_viz = [
        ("Teacher (WRN-40-2)", load_teacher("wrn40_2")),
        ("Student WRN-16-2 (no KD)", None),
        ("Student WRN-16-2 + KD", None),
    ]

    # Load student baseline
    student_b = create_model("wrn16_2", num_classes=100)
    ckpt_b = CHECKPOINT_DIR / "student_wrn16_2_baseline_best.pt"
    if ckpt_b.exists():
        student_b.load_state_dict(torch.load(ckpt_b, map_location=device)["model_state_dict"])
    student_b.to(device).eval()
    models_to_viz[1] = ("Student WRN-16-2 (no KD)", student_b)

    # Load KD student
    student_kd = create_model("wrn16_2", num_classes=100)
    ckpt_kd = CHECKPOINT_DIR / "kd_wrn40_2_to_wrn16_2_hinton_kd_best.pt"
    if ckpt_kd.exists():
        student_kd.load_state_dict(torch.load(ckpt_kd, map_location=device)["model_state_dict"])
    student_kd.to(device).eval()
    models_to_viz[2] = ("Student WRN-16-2 + KD", student_kd)

    features_list, labels_list, titles = [], [], []
    for title, model in models_to_viz:
        eval_r = evaluate_model(model, test_loader)
        features_list.append(eval_r["features"])
        labels_list.append(eval_r["targets"])
        titles.append(title)

    plot_tsne(features_list, labels_list, titles, FIG_DIR / "tsne" / "feature_tsne.png", n_classes=10)

    print("t-SNE visualization saved.")
    return {"status": "done"}


def exp6_confidence_analysis():
    """Experiment 6: Confidence distribution and calibration analysis."""
    print("\n" + "="*70)
    print("Experiment 6: Confidence Distribution & ECE Analysis")
    print("="*70)

    _, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=2)

    # Teacher
    teacher = load_teacher("wrn40_2")
    eval_t = evaluate_model(teacher, test_loader)
    teacher_acc = eval_t["accuracy"] * 100

    # Student baseline
    student_b = create_model("wrn16_2", num_classes=100)
    ckpt_b = CHECKPOINT_DIR / "student_wrn16_2_baseline_best.pt"
    if ckpt_b.exists():
        student_b.load_state_dict(torch.load(ckpt_b, map_location=device)["model_state_dict"])
    student_b.to(device).eval()
    eval_s = evaluate_model(student_b, test_loader)

    # Student + KD
    student_kd = create_model("wrn16_2", num_classes=100)
    ckpt_kd = CHECKPOINT_DIR / "kd_wrn40_2_to_wrn16_2_hinton_kd_best.pt"
    if ckpt_kd.exists():
        student_kd.load_state_dict(torch.load(ckpt_kd, map_location=device)["model_state_dict"])
    student_kd.to(device).eval()
    eval_kd = evaluate_model(student_kd, test_loader)

    confidences_list = [eval_t["confidences"], eval_s["confidences"], eval_kd["confidences"]]
    labels_conf = [
        f"Teacher WRN-40-2\nAcc={teacher_acc:.1f}% ECE={eval_t['ece']:.3f}",
        f"Student WRN-16-2\nAcc={eval_s['accuracy']*100:.1f}% ECE={eval_s['ece']:.3f}",
        f"Student+KD\nAcc={eval_kd['accuracy']*100:.1f}% ECE={eval_kd['ece']:.3f}",
    ]

    plot_confidence_distribution(confidences_list, labels_conf, FIG_DIR / "confidence" / "confidence_dist.png")

    results = {
        "teacher": {"acc": teacher_acc, "ece": eval_t["ece"]},
        "student": {"acc": eval_s["accuracy"] * 100, "ece": eval_s["ece"]},
        "student_kd": {"acc": eval_kd["accuracy"] * 100, "ece": eval_kd["ece"]},
    }
    with open(TABLES_DIR / "exp6_confidence.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'Model':<25} {'Acc':>8} {'ECE':>8}")
    print("-"*45)
    print(f"{'Teacher WRN-40-2':<25} {results['teacher']['acc']:>7.2f}% {results['teacher']['ece']:>7.4f}")
    print(f"{'Student WRN-16-2':<25} {results['student']['acc']:>7.2f}% {results['student']['ece']:>7.4f}")
    print(f"{'Student + KD':<25} {results['student_kd']['acc']:>7.2f}% {results['student_kd']['ece']:>7.4f}")

    return results


def exp7_adaptive_temperature():
    """Experiment 7: Adaptive temperature scheduling (proposed improvement)."""
    print("\n" + "="*70)
    print("Experiment 7: Adaptive Temperature Scheduling (Proposed Improvement)")
    print("="*70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    teacher = load_teacher("wrn40_2")

    # Compare fixed vs adaptive temperatures
    # Also test on large capacity gap scenario
    configs = [
        # (student, exp_label, T_config)
        ("wrn16_2", "fixed_T4", None, 4.0),
        ("wrn16_2", "fixed_T16", None, 16.0),
        ("wrn16_2", "adaptive_cosine", "cosine", None),
        ("wrn16_2", "adaptive_linear", "linear", None),
        ("wrn16_2", "adaptive_step", "step", None),
        # Large gap scenario
        ("resnet18", "fixed_T4_gap", None, 4.0),
        ("resnet18", "adaptive_cosine_gap", "cosine", None),
    ]

    results = []
    for student_name, exp_label, schedule_name, fixed_T in configs:
        print(f"\n--- {exp_label} ({student_name}) ---")
        seed_everything(42)
        student = create_model(student_name, num_classes=100)

        adaptive_t = None
        current_T = fixed_T or 4.0
        if schedule_name:
            adaptive_t = AdaptiveTemperatureScheduler(
                T_max=20.0, T_min=2.0, schedule=schedule_name, total_epochs=EPOCHS
            )
            current_T = "adaptive"

        _, student = train_kd_model(
            teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=(fixed_T or 4.0), alpha=0.5,
            exp_name=f"adaptive_{exp_label}",
            adaptive_t=adaptive_t,
        )
        eval_result = evaluate_model(student, test_loader)
        results.append({
            "label": exp_label,
            "student": student_name,
            "schedule": schedule_name or f"fixed_T={fixed_T}",
            "accuracy": eval_result["accuracy"] * 100,
            "ece": eval_result["ece"],
        })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "exp7_adaptive_temp.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "-"*60)
    print(f"{'Configuration':<30} {'Top-1':>10} {'ECE':>10}")
    print("-"*60)
    for r in results:
        print(f"{r['label']:<30} {r['accuracy']:>9.2f}% {r['ece']:>9.4f}")

    return results


ALL_EXPERIMENTS = {
    "1": ("Reproduce Classic KD + AT", exp1_reproduce_kd),
    "2": ("Temperature Sensitivity", exp2_temperature_sweep),
    "3": ("Capacity Gap Analysis", exp3_capacity_gap),
    "4": ("Cross-Architecture Distillation", exp4_cross_architecture),
    "5": ("t-SNE Visualization", exp5_tsne),
    "6": ("Confidence & ECE Analysis", exp6_confidence_analysis),
    "7": ("Adaptive Temperature (Proposed)", exp7_adaptive_temperature),
}


def main():
    parser = argparse.ArgumentParser(description="Run KD experiments")
    parser.add_argument("--exp", type=str, default="all", help="Experiment number(s) or 'all'")
    parser.add_argument("--skip-teachers", action="store_true", help="Skip experiments that need teachers")
    args = parser.parse_args()

    if args.exp == "all":
        exps_to_run = list(ALL_EXPERIMENTS.keys())
    else:
        exps_to_run = args.exp.split(",")

    all_results = {}
    for exp_num in exps_to_run:
        exp_num = exp_num.strip()
        if exp_num in ALL_EXPERIMENTS:
            name, fn = ALL_EXPERIMENTS[exp_num]
            try:
                result = fn()
                all_results[exp_num] = {"name": name, "result": str(result)[:500]}
            except FileNotFoundError as e:
                print(f"Experiment {exp_num} ({name}) SKIPPED: {e}")
                print("  Run teacher training first: python experiments/run.py teacher --config configs/experiment/teacher_wrn40_2.yaml")
        else:
            print(f"Unknown experiment: {exp_num}")

    # Save summary
    summary_path = TABLES_DIR / f"all_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {summary_path}")


if __name__ == "__main__":
    main()
