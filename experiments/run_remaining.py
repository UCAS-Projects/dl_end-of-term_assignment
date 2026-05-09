"""
Optimized runner for remaining experiments.
Reuses existing results from exp1 and partial exp2 to avoid redundant training.

Savings:
  - Exp 3: reuses student baselines + 2 KD pairs from exp1 → only 2 new pairs
  - Exp 4: fully covered by Exp 3 → skipped
  - Exp 7: reuses fixed T=4 (exp1), T=16 (exp2) → only 5 new configs
"""

import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.utils.reproducibility import seed_everything
from src.data.cifar100 import get_cifar100_loaders
from src.models.registry import create_model
from src.training.trainer import Trainer
from src.training.kd_trainer import KDTrainer
from src.distillation.kd_logit import KDDistillationLoss
from src.distillation.adaptive_temperature import AdaptiveTemperatureScheduler
from src.utils.metrics import count_parameters, expected_calibration_error

RESULTS_DIR = Path("results")
TABLES_DIR = RESULTS_DIR / "tables"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
LOG_DIR = RESULTS_DIR / "logs"

device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 128
EPOCHS = 200
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_teacher(model_name):
    from src.models.registry import create_model
    model = create_model(model_name, num_classes=100)
    ckpt_path = CHECKPOINT_DIR / f"teacher_{model_name}.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def evaluate_model(model, loader):
    model.eval()
    all_logits, all_targets = [], []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits, _ = model(inputs)
        all_logits.append(logits.cpu())
        all_targets.append(targets)
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    acc = logits.argmax(dim=1).eq(targets).float().mean().item()
    ece = expected_calibration_error(logits, targets)
    return {"accuracy": acc, "ece": ece}


def train_kd_model(teacher, student, train_loader, test_loader, epochs, lr, T, alpha,
                   exp_name, adaptive_t=None):
    kd_criterion = KDDistillationLoss()
    trainer = KDTrainer(teacher, student, kd_criterion,
                         device=device, log_dir=LOG_DIR, experiment_name=exp_name)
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


# =============================================================================
# Exp 2 (completion): T=8, 16, 32
# =============================================================================
def complete_exp2():
    print("\n" + "=" * 70)
    print("Exp 2 (completion): Temperature T=8, 16, 32")
    print("=" * 70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    teacher = load_teacher("wrn40_2")

    # Load existing results for T=1,2,4
    existing_path = TABLES_DIR / "exp2_temperature.json"
    if existing_path.exists():
        with open(existing_path) as f:
            results = json.load(f)
        done_temps = {r["temperature"] for r in results}
    else:
        results = []
        done_temps = set()

    for T in [8, 16, 32]:
        if T in done_temps:
            print(f"T={T} already done, skipping.")
            continue
        print(f"\n--- Temperature T={T} ---")
        seed_everything(42)
        student = create_model("wrn16_2", num_classes=100)
        _, student = train_kd_model(
            teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=T, alpha=0.5,
            exp_name=f"temp_sweep_T{T}"
        )
        eval_result = evaluate_model(student, test_loader)
        results.append({
            "temperature": T,
            "top1": eval_result["accuracy"] * 100,
            "ece": eval_result["ece"]
        })

    # Sort by temperature
    results.sort(key=lambda x: x["temperature"])

    with open(TABLES_DIR / "exp2_temperature.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "-" * 40)
    print(f"{'T':>5} {'Top-1':>10} {'ECE':>10}")
    print("-" * 40)
    for r in results:
        print(f"{r['temperature']:>5} {r['top1']:>9.2f}% {r['ece']:>9.4f}")
    return results


# =============================================================================
# Exp 3 (optimized): Capacity Gap. Only run 2 new cross-family pairs.
# =============================================================================
def run_exp3_optimized():
    print("\n" + "=" * 70)
    print("Exp 3 (optimized): Capacity Gap Analysis")
    print("=" * 70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)

    # Load existing baselines from exp1
    with open(TABLES_DIR / "exp1_reproduce.json") as f:
        exp1 = json.load(f)

    student_only_wrn = exp1["baseline_wrn16_2"]["accuracy"]
    student_only_rn = exp1["baseline_resnet18"]["accuracy"]
    ece_student_wrn = exp1["baseline_wrn16_2"]["ece"]
    ece_student_rn = exp1["baseline_resnet18"]["ece"]

    # Reuse KD results from exp1
    kd_wrn_wrn_acc = exp1["kd_wrn40_2_to_wrn16_2_hinton_kd"]["accuracy"]
    kd_wrn_wrn_ece = exp1["kd_wrn40_2_to_wrn16_2_hinton_kd"]["ece"]
    kd_rn_rn_acc = exp1["kd_resnet50_to_resnet18_hinton_kd"]["accuracy"]
    kd_rn_rn_ece = exp1["kd_resnet50_to_resnet18_hinton_kd"]["ece"]

    results = [
        {"label": "WRN->WRN\n(Small Gap)", "teacher": "wrn40_2", "student": "wrn16_2",
         "student_only": student_only_wrn, "student_kd": kd_wrn_wrn_acc,
         "ece_student": ece_student_wrn, "ece_kd": kd_wrn_wrn_ece,
         "improvement": kd_wrn_wrn_acc - student_only_wrn},
        {"label": "ResNet->ResNet\n(Medium Gap)", "teacher": "resnet50", "student": "resnet18",
         "student_only": student_only_rn, "student_kd": kd_rn_rn_acc,
         "ece_student": ece_student_rn, "ece_kd": kd_rn_rn_ece,
         "improvement": kd_rn_rn_acc - student_only_rn},
    ]

    # Now train the 2 new cross-family pairs
    new_pairs = [
        ("wrn40_2", "resnet18", "WRN->ResNet\n(Cross-Arch)"),
        ("resnet50", "wrn16_2", "ResNet->WRN\n(Large Gap)"),
    ]

    for teacher_name, student_name, label in new_pairs:
        print(f"\n--- {label}: {teacher_name} -> {student_name} ---")

        seed_everything(42)
        teacher = load_teacher(teacher_name)
        student = create_model(student_name, num_classes=100)
        _, student = train_kd_model(
            teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=4.0, alpha=0.5,
            exp_name=f"gap_kd_{teacher_name}_{student_name}"
        )
        eval_kd = evaluate_model(student, test_loader)

        student_only_acc = student_only_rn if student_name == "resnet18" else student_only_wrn
        student_only_ece = ece_student_rn if student_name == "resnet18" else ece_student_wrn

        results.append({
            "label": label,
            "teacher": teacher_name,
            "student": student_name,
            "student_only": student_only_acc,
            "student_kd": eval_kd["accuracy"] * 100,
            "ece_student": student_only_ece,
            "ece_kd": eval_kd["ece"],
            "improvement": eval_kd["accuracy"] * 100 - student_only_acc,
        })

    with open(TABLES_DIR / "exp3_capacity_gap.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "-" * 80)
    print(f"{'Pair':<30} {'Student':>10} {'KD':>10} {'Delta':>10}")
    print("-" * 80)
    for r in results:
        print(f"{r['label']:<30} {r['student_only']:>9.2f}% {r['student_kd']:>9.2f}% {r['improvement']:>+9.2f}%")
    return results


# =============================================================================
# Exp 7 (optimized): Adaptive Temperature. Reuse fixed T=4 (exp1), T=16 (exp2).
# =============================================================================
def run_exp7_optimized():
    print("\n" + "=" * 70)
    print("Exp 7 (optimized): Adaptive Temperature Scheduling")
    print("=" * 70)

    train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE, num_workers=4)
    teacher = load_teacher("wrn40_2")

    # Reuse fixed T=4 from exp1
    with open(TABLES_DIR / "exp1_reproduce.json") as f:
        exp1 = json.load(f)
    fixed_t4_acc = exp1["kd_wrn40_2_to_wrn16_2_hinton_kd"]["accuracy"]
    fixed_t4_ece = exp1["kd_wrn40_2_to_wrn16_2_hinton_kd"]["ece"]

    # Reuse fixed T=16 from exp2 if available
    exp2_path = TABLES_DIR / "exp2_temperature.json"
    fixed_t16_acc = None
    fixed_t16_ece = None
    if exp2_path.exists():
        with open(exp2_path) as f:
            exp2_data = json.load(f)
        for r in exp2_data:
            if r["temperature"] == 16:
                fixed_t16_acc = r["top1"]
                fixed_t16_ece = r["ece"]
                break

    # Baseline student
    student_baseline_acc = exp1["baseline_wrn16_2"]["accuracy"]
    student_baseline_ece = exp1["baseline_wrn16_2"]["ece"]
    student_rn_baseline_acc = exp1["baseline_resnet18"]["accuracy"]

    results = [
        {"label": "No KD (Baseline)", "student": "wrn16_2",
         "schedule": "N/A", "accuracy": student_baseline_acc, "ece": student_baseline_ece},
        {"label": "Fixed T=4 (Best Fixed)", "student": "wrn16_2",
         "schedule": "fixed_T=4.0", "accuracy": fixed_t4_acc, "ece": fixed_t4_ece},
    ]

    if fixed_t16_acc is not None:
        results.append(
            {"label": "Fixed T=16", "student": "wrn16_2",
             "schedule": "fixed_T=16.0", "accuracy": fixed_t16_acc, "ece": fixed_t16_ece}
        )
    else:
        # Train T=16 if not done yet (shouldn't happen if exp2 completes first)
        print("T=16 not found in exp2, training now...")
        seed_everything(42)
        student = create_model("wrn16_2", num_classes=100)
        _, student = train_kd_model(
            teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=16.0, alpha=0.5,
            exp_name="temp_sweep_T16"
        )
        eval_r = evaluate_model(student, test_loader)
        results.append(
            {"label": "Fixed T=16", "student": "wrn16_2",
             "schedule": "fixed_T=16.0", "accuracy": eval_r["accuracy"] * 100, "ece": eval_r["ece"]}
        )

    # Check if we have fixed T=4 for the large-gap pair (ResNet-50 → WRN-16-2)
    # Exp 3 should produce this; if not, train it now.
    gap_fixed_t4 = None
    gap_fixed_ece = None
    exp3_path = TABLES_DIR / "exp3_capacity_gap.json"
    if exp3_path.exists():
        with open(exp3_path) as f:
            exp3_data = json.load(f)
        for r in exp3_data:
            if "Large Gap" in r.get("label", ""):
                gap_fixed_t4 = r["student_kd"]
                gap_fixed_ece = r.get("ece_kd", None)
                break

    if gap_fixed_t4 is None:
        print("Large-gap fixed T=4 not found, training now (ResNet-50 -> WRN-16-2)...")
        teacher_rn50 = load_teacher("resnet50")
        seed_everything(42)
        student = create_model("wrn16_2", num_classes=100)
        _, student = train_kd_model(
            teacher_rn50, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=4.0, alpha=0.5,
            exp_name="gap_kd_resnet50_wrn16_2"
        )
        eval_r = evaluate_model(student, test_loader)
        gap_fixed_t4 = eval_r["accuracy"] * 100
        gap_fixed_ece = eval_r["ece"]

    results.append(
        {"label": "Fixed T=4 (Large Gap)", "student": "wrn16_2",
         "schedule": "fixed_T=4.0_rn50", "accuracy": gap_fixed_t4, "ece": gap_fixed_ece}
    )

    # Adaptive temperature schedules (proposed improvement)
    adaptive_configs = [
        ("wrn40_2", "wrn16_2", "Adaptive Cosine (Proposed)", "cosine", "adaptive_cosine_norm"),
        ("wrn40_2", "wrn16_2", "Adaptive Linear", "linear", "adaptive_linear_norm"),
        ("wrn40_2", "wrn16_2", "Adaptive Step", "step", "adaptive_step_norm"),
        # Large gap: ResNet-50 → WRN-16-2
        ("resnet50", "wrn16_2", "Adaptive Cosine (Large Gap)", "cosine", "adaptive_cosine_gap"),
    ]

    for teacher_name, student_name, label, schedule_name, exp_tag in adaptive_configs:
        print(f"\n--- {label} ({schedule_name}): {teacher_name} -> {student_name} ---")

        seed_everything(42)
        current_teacher = load_teacher(teacher_name)
        student = create_model(student_name, num_classes=100)
        adaptive_t = AdaptiveTemperatureScheduler(
            T_max=20.0, T_min=2.0, schedule=schedule_name, total_epochs=EPOCHS
        )
        _, student = train_kd_model(
            current_teacher, student, train_loader, test_loader,
            epochs=EPOCHS, lr=0.05, T=4.0, alpha=0.5,
            exp_name=exp_tag,
            adaptive_t=adaptive_t,
        )
        eval_result = evaluate_model(student, test_loader)
        results.append({
            "label": label,
            "student": student_name,
            "schedule": schedule_name,
            "accuracy": eval_result["accuracy"] * 100,
            "ece": eval_result["ece"],
        })

    # Also add baseline for large gap (student only)
    results.append({
        "label": "No KD Baseline (Large Gap)", "student": "wrn16_2",
        "schedule": "N/A", "accuracy": student_baseline_acc, "ece": student_baseline_ece,
    })

    with open(TABLES_DIR / "exp7_adaptive_temp.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "-" * 65)
    print(f"{'Configuration':<35} {'Top-1':>10} {'ECE':>10}")
    print("-" * 65)
    for r in results:
        print(f"{r['label']:<35} {r['accuracy']:>9.2f}% {r['ece']:>9.4f}")
    return results


# =============================================================================
# Main
# =============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run remaining experiments with reuse")
    parser.add_argument("--exp", type=str, default="all",
                        help="2, 3, 7, or 'all' (default: all)")
    parser.add_argument("--skip-finalize", action="store_true",
                        help="Skip final report figure generation")
    args = parser.parse_args()

    if args.exp == "all":
        stages = ["2", "3", "7", "finalize"]
    else:
        stages = args.exp.split(",")

    for stage in stages:
        stage = stage.strip()
        if stage == "2":
            complete_exp2()
        elif stage == "3":
            run_exp3_optimized()
        elif stage == "7":
            run_exp7_optimized()
        elif stage == "finalize" and not args.skip_finalize:
            print("\n" + "=" * 70)
            print("Generating final report figures...")
            print("=" * 70)
            from report.finalize_report import (
                fig1_benchmark, fig2_temperature, fig3_capacity_gap,
                fig4_adaptive_temp, fig5_schedule_curves, fig6_confidence,
                generate_final_table
            )
            fig1_benchmark()
            fig2_temperature()
            fig3_capacity_gap()
            fig4_adaptive_temp()
            fig5_schedule_curves()
            fig6_confidence()
            generate_final_table()
            print("\nDone! All figures saved to report/figures/")

    # Save summary
    summary = {}
    for name in ["exp1_reproduce", "exp2_temperature", "exp3_capacity_gap",
                  "exp6_confidence", "exp7_adaptive_temp"]:
        path = TABLES_DIR / f"{name}.json"
        if path.exists():
            with open(path) as f:
                summary[name] = json.load(f)

    summary_path = TABLES_DIR / f"all_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
