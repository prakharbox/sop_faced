#!/usr/bin/env python

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


try:
    import optuna
    from optuna.exceptions import TrialPruned
except ImportError as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "Optuna is required for this pipeline. Install it with `pip install optuna` "
        "or reinstall from requirements.txt."
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser("Sequential FACED 8 s Optuna tuning + final training pipeline")
    parser.add_argument("--data_path", required=True, help="Path to the already prepared 8 s FACED dataset")
    parser.add_argument("--checkpoint", required=True, help="Path to labram-base.pth")
    parser.add_argument("--output_root", required=True, help="Root directory for tuning and final outputs")

    parser.add_argument("--tuning_folds", type=int, nargs="*", default=[0, 1, 2, 3, 4],
                        help="Folds used during Optuna tuning")
    parser.add_argument("--final_folds", type=int, nargs="*", default=list(range(10)),
                        help="Folds used in the final 10-fold run")
    parser.add_argument("--n_trials", type=int, default=24,
                        help="Total number of Optuna trials")
    parser.add_argument("--study_name", default="faced_8s_optuna")
    parser.add_argument("--sampler_seed", type=int, default=0)
    parser.add_argument("--startup_trials", type=int, default=6,
                        help="Number of startup trials before pruning becomes active")

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--clip_grad", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input_size", type=int, default=1600)
    parser.add_argument("--val_fold_offset", type=int, default=1)
    parser.add_argument("--n_folds", type=int, default=10)

    parser.add_argument("--print_only", action="store_true")
    parser.add_argument("--force_rerun", action="store_true")
    return parser.parse_args()


def run_command(command, cwd, print_only=False):
    printable = " ".join(str(item) for item in command)
    print(printable, flush=True)
    if not print_only:
        subprocess.run(command, cwd=str(cwd), check=True)


def training_log_is_complete(log_path, epochs):
    if not log_path.exists():
        return False
    last_line = None
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                last_line = line
    if last_line is None:
        return False
    try:
        row = json.loads(last_line)
    except json.JSONDecodeError:
        return False
    return row.get("epoch") == epochs - 1


def launch_training(args, data_path, checkpoint, output_dir, log_dir, fold, params, disable_test, print_only=False):
    command = [
        sys.executable,
        "run_class_finetuning.py",
        "--output_dir", str(output_dir),
        "--log_dir", str(log_dir),
        "--model", "labram_base_patch200_200",
        "--finetune", str(checkpoint),
        "--data_path", str(data_path),
        "--dataset", "FACED",
        "--fold", str(fold),
        "--n_folds", str(args.n_folds),
        "--val_fold_offset", str(args.val_fold_offset),
        "--input_size", str(args.input_size),
        "--batch_size", str(args.batch_size),
        "--lr", str(params["lr"]),
        "--weight_decay", str(params["weight_decay"]),
        "--epochs", str(args.epochs),
        "--warmup_epochs", str(args.warmup_epochs),
        "--layer_decay", str(params["layer_decay"]),
        "--drop_path", str(params["drop_path"]),
        "--clip_grad", str(args.clip_grad),
        "--smoothing", str(params["smoothing"]),
        "--disable_rel_pos_bias",
        "--abs_pos_emb",
        "--disable_qkv_bias",
        "--seed", str(args.seed),
        "--no_auto_resume",
    ]
    if disable_test:
        command.append("--disable_test_during_finetuning")
    run_command(command, cwd=REPO_ROOT, print_only=print_only)


def read_rows(log_path):
    rows = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def choose_best_val_row(rows):
    return max(rows, key=lambda row: (row.get("val_trial_accuracy", float("-inf")), row.get("epoch", -1)))


def mean_std(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def summarize_final_variant(variant_root):
    per_fold = []
    for fold_dir in sorted(path for path in variant_root.iterdir() if path.is_dir() and path.name.startswith("fold")):
        log_path = fold_dir / "output" / "log.txt"
        if not log_path.exists():
            continue
        rows = read_rows(log_path)
        if not rows:
            continue
        best = choose_best_val_row(rows)
        per_fold.append({
            "fold": fold_dir.name,
            "epoch": best["epoch"],
            "val_trial_accuracy": best["val_trial_accuracy"],
            "test_trial_accuracy": best["test_trial_accuracy"],
            "test_trial_balanced_accuracy": best.get("test_trial_balanced_accuracy"),
            "test_trial_f1_weighted": best.get("test_trial_f1_weighted"),
            "test_trial_cohen_kappa": best.get("test_trial_cohen_kappa"),
            "test_accuracy": best.get("test_accuracy"),
            "test_balanced_accuracy": best.get("test_balanced_accuracy"),
            "test_f1_weighted": best.get("test_f1_weighted"),
            "test_cohen_kappa": best.get("test_cohen_kappa"),
            "test_loss": best.get("test_loss"),
        })

    if not per_fold:
        return None

    summary = {
        "num_folds": len(per_fold),
        "per_fold": per_fold,
    }
    for metric in [
        "val_trial_accuracy",
        "test_trial_accuracy",
        "test_trial_balanced_accuracy",
        "test_trial_f1_weighted",
        "test_trial_cohen_kappa",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_f1_weighted",
        "test_cohen_kappa",
        "test_loss",
    ]:
        values = [item[metric] for item in per_fold if item.get(metric) is not None]
        if values:
            mean, std = mean_std(values)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
    return summary


def main():
    args = parse_args()
    data_path = Path(args.data_path).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output_root = Path(args.output_root).resolve()
    tuning_root = output_root / "optuna_tuning"
    final_root = output_root / "final_full_run"
    storage_path = output_root / "optuna_study.db"

    if not (data_path / "metadata.csv").exists():
        raise FileNotFoundError(f"Prepared FACED dataset not found at {data_path}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint}")

    tuning_root.mkdir(parents=True, exist_ok=True)
    final_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "data_path": str(data_path),
        "checkpoint": str(checkpoint),
        "tuning_folds": args.tuning_folds,
        "final_folds": args.final_folds,
        "n_trials": args.n_trials,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "warmup_epochs": args.warmup_epochs,
        "clip_grad": args.clip_grad,
        "sampler_seed": args.sampler_seed,
    }
    (output_root / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed, n_startup_trials=args.startup_trials)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=args.startup_trials, n_warmup_steps=1)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{storage_path}",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    def objective(trial):
        params = {
            "lr": trial.suggest_float("lr", 2e-5, 2e-4, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 5e-3, 1e-1, log=True),
            "drop_path": trial.suggest_categorical("drop_path", [0.0, 0.05, 0.1, 0.15]),
            "layer_decay": trial.suggest_categorical("layer_decay", [0.55, 0.65, 0.75, 0.85]),
            "smoothing": trial.suggest_categorical("smoothing", [0.0, 0.05, 0.1, 0.15]),
        }

        trial_root = tuning_root / f"trial_{trial.number:03d}"
        trial_root.mkdir(parents=True, exist_ok=True)
        (trial_root / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

        fold_scores = []
        fold_summaries = []
        for step_idx, fold in enumerate(args.tuning_folds):
            output_dir = trial_root / f"fold{fold}" / "output"
            log_dir = trial_root / f"fold{fold}" / "tensorboard"
            log_path = output_dir / "log.txt"

            if (not args.force_rerun) and training_log_is_complete(log_path, args.epochs):
                print(f"Reusing completed tuning run: trial {trial.number} fold {fold}", flush=True)
            else:
                launch_training(
                    args=args,
                    data_path=data_path,
                    checkpoint=checkpoint,
                    output_dir=output_dir,
                    log_dir=log_dir,
                    fold=fold,
                    params=params,
                    disable_test=True,
                    print_only=args.print_only,
                )

            rows = read_rows(log_path)
            best = choose_best_val_row(rows)
            fold_score = best["val_trial_accuracy"]
            fold_scores.append(fold_score)
            fold_summaries.append({
                "fold": fold,
                "epoch": best["epoch"],
                "val_trial_accuracy": fold_score,
                "val_trial_balanced_accuracy": best.get("val_trial_balanced_accuracy"),
                "val_trial_f1_weighted": best.get("val_trial_f1_weighted"),
                "val_trial_cohen_kappa": best.get("val_trial_cohen_kappa"),
                "val_loss": best.get("val_loss"),
            })

            current_mean = statistics.mean(fold_scores)
            trial.report(current_mean, step=step_idx)
            if trial.should_prune():
                (trial_root / "trial_summary.json").write_text(
                    json.dumps(
                        {
                            "status": "pruned",
                            "params": params,
                            "completed_folds": fold_summaries,
                            "current_mean_val_trial_accuracy": current_mean,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                raise TrialPruned()

        mean_score, std_score = mean_std(fold_scores)
        summary = {
            "status": "complete",
            "params": params,
            "mean_val_trial_accuracy": mean_score,
            "std_val_trial_accuracy": std_score,
            "per_fold": fold_summaries,
        }
        (trial_root / "trial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return mean_score

    existing_trials = len(study.trials)
    remaining_trials = max(args.n_trials - existing_trials, 0)
    print(
        f"Optuna study '{args.study_name}' has {existing_trials} existing trials. "
        f"Running {remaining_trials} additional trials to reach {args.n_trials} total.",
        flush=True,
    )
    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials, gc_after_trial=True)

    completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        raise RuntimeError("No completed Optuna trials found.")

    best_trial = study.best_trial
    best_payload = {
        "trial_number": best_trial.number,
        "value": best_trial.value,
        "params": best_trial.params,
    }
    (output_root / "best_trial.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

    trials_csv = output_root / "optuna_trials.csv"
    study.trials_dataframe().to_csv(trials_csv, index=False)

    print(
        f"Selected best trial {best_trial.number} with mean validation trial accuracy "
        f"{best_trial.value * 100:.2f}%",
        flush=True,
    )

    final_trial_root = final_root / f"trial_{best_trial.number:03d}"
    final_trial_root.mkdir(parents=True, exist_ok=True)
    (final_trial_root / "params.json").write_text(json.dumps(best_trial.params, indent=2), encoding="utf-8")

    for fold in args.final_folds:
        output_dir = final_trial_root / f"fold{fold}" / "output"
        log_dir = final_trial_root / f"fold{fold}" / "tensorboard"
        log_path = output_dir / "log.txt"
        if (not args.force_rerun) and training_log_is_complete(log_path, args.epochs):
            print(f"Reusing completed final run: trial {best_trial.number} fold {fold}", flush=True)
            continue
        launch_training(
            args=args,
            data_path=data_path,
            checkpoint=checkpoint,
            output_dir=output_dir,
            log_dir=log_dir,
            fold=fold,
            params=best_trial.params,
            disable_test=False,
            print_only=args.print_only,
        )

    final_summary = summarize_final_variant(final_trial_root)
    if final_summary is None:
        raise RuntimeError("No completed final runs found.")
    final_summary["selected_trial_number"] = best_trial.number
    final_summary["selected_params"] = best_trial.params
    (final_root / "final_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    with (final_root / "final_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "selected_trial_number",
            "num_folds",
            "test_trial_accuracy_mean",
            "test_trial_accuracy_std",
            "test_trial_balanced_accuracy_mean",
            "test_trial_balanced_accuracy_std",
            "test_trial_f1_weighted_mean",
            "test_trial_f1_weighted_std",
            "test_trial_cohen_kappa_mean",
            "test_trial_cohen_kappa_std",
        ])
        writer.writerow([
            best_trial.number,
            final_summary["num_folds"],
            final_summary.get("test_trial_accuracy_mean", ""),
            final_summary.get("test_trial_accuracy_std", ""),
            final_summary.get("test_trial_balanced_accuracy_mean", ""),
            final_summary.get("test_trial_balanced_accuracy_std", ""),
            final_summary.get("test_trial_f1_weighted_mean", ""),
            final_summary.get("test_trial_f1_weighted_std", ""),
            final_summary.get("test_trial_cohen_kappa_mean", ""),
            final_summary.get("test_trial_cohen_kappa_std", ""),
        ])

    print("=== Done ===", flush=True)
    print(
        "Final test trial accuracy: "
        f"{final_summary['test_trial_accuracy_mean'] * 100:.2f}% +- {final_summary['test_trial_accuracy_std'] * 100:.2f} pts",
        flush=True,
    )


if __name__ == "__main__":
    main()
