#!/usr/bin/env python

import argparse
import csv
import itertools
import json
import math
import statistics
import subprocess
import sys
from copy import deepcopy
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "labram_base_patch200_200"

SHORT_NAMES = {
    "batch_size": "bs",
    "clip_grad": "cg",
    "drop_path": "dp",
    "layer_decay": "ld",
    "lr": "lr",
    "model_ema": "ema",
    "weight_decay": "wd",
}


def parse_args():
    parser = argparse.ArgumentParser("FACED hyperparameter tuning workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--raw-input-dir", required=True)
    prepare.add_argument("--prepared-root", required=True)
    prepare.add_argument("--force", action="store_true")
    prepare.add_argument("--print-only", action="store_true")

    tune = subparsers.add_parser("run-tuning")
    tune.add_argument("--config", required=True)
    tune.add_argument("--prepared-root", required=True)
    tune.add_argument("--runs-root", required=True)
    tune.add_argument("--checkpoint", required=True)
    tune.add_argument("--folds", type=int, nargs="*")
    tune.add_argument("--print-only", action="store_true")
    tune.add_argument("--force-rerun", action="store_true")

    summarize_tuning = subparsers.add_parser("summarize-tuning")
    summarize_tuning.add_argument("--config", required=True)
    summarize_tuning.add_argument("--runs-root", required=True)

    final_run = subparsers.add_parser("run-final")
    final_run.add_argument("--config", required=True)
    final_run.add_argument("--prepared-root", required=True)
    final_run.add_argument("--runs-root", required=True)
    final_run.add_argument("--checkpoint", required=True)
    final_run.add_argument("--config-slug")
    final_run.add_argument("--best-from-summary", action="store_true")
    final_run.add_argument("--folds", type=int, nargs="*")
    final_run.add_argument("--print-only", action="store_true")
    final_run.add_argument("--force-rerun", action="store_true")

    summarize_final = subparsers.add_parser("summarize-final")
    summarize_final.add_argument("--config", required=True)
    summarize_final.add_argument("--runs-root", required=True)
    summarize_final.add_argument("--config-slug")
    summarize_final.add_argument("--best-from-summary", action="store_true")

    return parser.parse_args()


def load_config(path_str):
    path = Path(path_str).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_path"] = path
    config.setdefault("experiment_name", path.stem)
    config.setdefault("model", DEFAULT_MODEL)
    config.setdefault("selection_metric", "val_trial_accuracy")
    config.setdefault("dataset", {})
    config.setdefault("fixed_args", {})
    config.setdefault("search_space", {})
    config.setdefault("tuning_folds", [0, 1, 2, 3, 4])
    config.setdefault("final_folds", list(range(config["dataset"].get("n_folds", 10))))
    config["dataset"].setdefault("n_folds", 10)
    config["dataset"].setdefault("split_seed", 2024)
    config["dataset"].setdefault("val_fold_offset", 1)
    return config


def prepared_dataset_dir(prepared_root, config):
    return Path(prepared_root).resolve() / config["experiment_name"]


def experiment_root(runs_root, config):
    return Path(runs_root).resolve() / config["experiment_name"]


def tuning_root(runs_root, config):
    return experiment_root(runs_root, config) / "tuning"


def final_root(runs_root, config):
    return experiment_root(runs_root, config) / "final"


def python_executable():
    return sys.executable


def run_command(command, cwd, print_only=False):
    printable = " ".join(str(item) for item in command)
    print(printable)
    if not print_only:
        subprocess.run(command, cwd=str(cwd), check=True)


def format_value(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 1e-3 and abs(value) < 1e3:
            return f"{value:g}".replace(".", "p").replace("-", "m")
        return f"{value:.0e}".replace("+", "").replace(".", "p").replace("-", "m")
    return str(value).replace(".", "p").replace("-", "m")


def slug_for_variant(variant):
    parts = []
    for key in sorted(variant):
        short = SHORT_NAMES.get(key, key)
        parts.append(f"{short}{format_value(variant[key])}")
    return "_".join(parts)


def iter_variants(config):
    if "_single_variant" in config:
        variant, slug = config["_single_variant"]
        yield variant, slug
        return

    search_space = config.get("search_space", {})
    if not search_space:
        yield {}, "default"
        return

    keys = sorted(search_space)
    values = [search_space[key] for key in keys]
    for combo in itertools.product(*values):
        variant = dict(zip(keys, combo))
        yield variant, slug_for_variant(variant)


def cli_args_from_mapping(mapping):
    args = []
    for key in sorted(mapping):
        value = mapping[key]
        if value is None:
            continue
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        args.extend([flag, str(value)])
    return args


def resolved_args(config, variant):
    merged = deepcopy(config.get("fixed_args", {}))
    merged.update(variant)
    return merged


def run_is_complete(log_path, expected_epochs):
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
        record = json.loads(last_line)
    except json.JSONDecodeError:
        return False
    return record.get("epoch") == expected_epochs - 1


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def prepare_data(config, raw_input_dir, prepared_root, force=False, print_only=False):
    dataset_dir = prepared_dataset_dir(prepared_root, config)
    info_path = dataset_dir / "dataset_info.json"
    if info_path.exists() and not force:
        print(f"Dataset already prepared at {dataset_dir}")
        return dataset_dir

    command = [
        python_executable(),
        "dataset_maker/make_FACED.py",
        "--input_dir",
        str(Path(raw_input_dir).resolve()),
        "--output_dir",
        str(dataset_dir),
        "--window_seconds",
        str(config["dataset"]["window_seconds"]),
        "--stride_seconds",
        str(config["dataset"]["stride_seconds"]),
        "--n_folds",
        str(config["dataset"]["n_folds"]),
        "--split_seed",
        str(config["dataset"]["split_seed"]),
    ]
    run_command(command, cwd=REPO_ROOT, print_only=print_only)
    return dataset_dir


def launch_runs(config, prepared_root, runs_root, checkpoint, fold_list, phase, print_only=False, skip_existing=True):
    dataset_dir = prepared_dataset_dir(prepared_root, config)
    if not (dataset_dir / "metadata.csv").exists():
        raise FileNotFoundError(f"Prepared dataset not found at {dataset_dir}")

    phase_root = tuning_root(runs_root, config) if phase == "tuning" else final_root(runs_root, config)
    phase_root.mkdir(parents=True, exist_ok=True)

    disable_test = phase == "tuning"
    for variant, slug in iter_variants(config):
        variant_root = phase_root / slug
        save_json(
            variant_root / "resolved_config.json",
            {
                "experiment_name": config["experiment_name"],
                "phase": phase,
                "dataset": config["dataset"],
                "model": config["model"],
                "selection_metric": config["selection_metric"],
                "variant": variant,
                "resolved_args": resolved_args(config, variant),
                "folds": fold_list,
            },
        )

        merged_args = resolved_args(config, variant)
        epochs = int(merged_args["epochs"])
        for fold in fold_list:
            output_dir = variant_root / f"fold{fold}" / "output"
            log_dir = variant_root / f"fold{fold}" / "tensorboard"
            log_file = output_dir / "log.txt"
            if skip_existing and run_is_complete(log_file, epochs):
                print(f"Skipping completed run: {slug} fold {fold}")
                continue

            output_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)

            command = [
                python_executable(),
                "run_class_finetuning.py",
                "--output_dir",
                str(output_dir),
                "--log_dir",
                str(log_dir),
                "--model",
                config["model"],
                "--finetune",
                str(Path(checkpoint).resolve()),
                "--data_path",
                str(dataset_dir),
                "--dataset",
                "FACED",
                "--fold",
                str(fold),
                "--n_folds",
                str(config["dataset"]["n_folds"]),
                "--val_fold_offset",
                str(config["dataset"]["val_fold_offset"]),
                "--input_size",
                str(config["dataset"]["input_size"]),
                "--no_auto_resume",
            ]
            if disable_test:
                command.append("--disable_test_during_finetuning")
            command.extend(cli_args_from_mapping(merged_args))
            run_command(command, cwd=REPO_ROOT, print_only=print_only)


def read_log_rows(log_path):
    rows = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def choose_best_row(rows, metric):
    return max(rows, key=lambda row: (row.get(metric, float("-inf")), row.get("epoch", -1)))


def mean_std(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def summarize_phase(config, runs_root, phase, config_slug=None, best_from_summary=False):
    phase_root = tuning_root(runs_root, config) if phase == "tuning" else final_root(runs_root, config)
    if best_from_summary:
        summary_path = tuning_root(runs_root, config) / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Tuning summary not found at {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config_slug = summary["ranked_configs"][0]["config_slug"]

    variant_dirs = []
    if config_slug:
        variant_dirs = [phase_root / config_slug]
    elif phase_root.exists():
        variant_dirs = sorted(path for path in phase_root.iterdir() if path.is_dir())

    ranked_configs = []
    selection_metric = config["selection_metric"]
    for variant_dir in variant_dirs:
        fold_dirs = sorted(path for path in variant_dir.iterdir() if path.is_dir() and path.name.startswith("fold"))
        per_fold = []
        for fold_dir in fold_dirs:
            log_path = fold_dir / "output" / "log.txt"
            if not log_path.exists():
                continue
            rows = read_log_rows(log_path)
            if not rows:
                continue
            best = choose_best_row(rows, selection_metric)
            per_fold.append(
                {
                    "fold": fold_dir.name,
                    "epoch": best["epoch"],
                    "metrics": best,
                }
            )

        if not per_fold:
            continue

        metric_names = sorted(
            {
                key
                for fold in per_fold
                for key, value in fold["metrics"].items()
                if key not in {"epoch", "n_parameters"} and isinstance(value, (int, float)) and not math.isinf(value)
            }
        )
        summary_metrics = {}
        for metric_name in metric_names:
            values = [fold["metrics"][metric_name] for fold in per_fold if metric_name in fold["metrics"]]
            if not values:
                continue
            mean, std = mean_std(values)
            summary_metrics[metric_name] = {"mean": mean, "std": std}

        ranked_configs.append(
            {
                "config_slug": variant_dir.name,
                "num_folds": len(per_fold),
                "selection_metric": selection_metric,
                "selection_mean": summary_metrics[selection_metric]["mean"],
                "selection_std": summary_metrics[selection_metric]["std"],
                "metrics": summary_metrics,
                "per_fold": per_fold,
                "resolved_config_path": str((variant_dir / "resolved_config.json").resolve()),
            }
        )

    ranked_configs.sort(key=lambda item: (-item["selection_mean"], item["selection_std"], item["config_slug"]))

    payload = {
        "experiment_name": config["experiment_name"],
        "phase": phase,
        "selection_metric": selection_metric,
        "ranked_configs": ranked_configs,
    }
    save_json(phase_root / "summary.json", payload)

    csv_path = phase_root / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "rank",
                "config_slug",
                "num_folds",
                "selection_metric",
                "selection_mean",
                "selection_std",
                "test_trial_accuracy_mean",
                "test_trial_accuracy_std",
                "val_trial_accuracy_mean",
                "val_trial_accuracy_std",
            ]
        )
        for rank, item in enumerate(ranked_configs, start=1):
            metrics = item["metrics"]
            writer.writerow(
                [
                    rank,
                    item["config_slug"],
                    item["num_folds"],
                    item["selection_metric"],
                    metrics.get(item["selection_metric"], {}).get("mean", ""),
                    metrics.get(item["selection_metric"], {}).get("std", ""),
                    metrics.get("test_trial_accuracy", {}).get("mean", ""),
                    metrics.get("test_trial_accuracy", {}).get("std", ""),
                    metrics.get("val_trial_accuracy", {}).get("mean", ""),
                    metrics.get("val_trial_accuracy", {}).get("std", ""),
                ]
            )

    print(f"Wrote summary to {phase_root / 'summary.json'}")
    if ranked_configs:
        best = ranked_configs[0]
        print(
            f"Best config: {best['config_slug']} "
            f"({selection_metric} mean={best['selection_mean'] * 100:.2f}%, std={best['selection_std'] * 100:.2f} pts)"
        )
    else:
        print("No completed runs found.")


def load_selected_variant(config, runs_root, config_slug=None, best_from_summary=False):
    if best_from_summary:
        summary_path = tuning_root(runs_root, config) / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Tuning summary not found at {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config_slug = summary["ranked_configs"][0]["config_slug"]

    if not config_slug:
        raise ValueError("Provide --config-slug or use --best-from-summary")

    resolved_config_path = tuning_root(runs_root, config) / config_slug / "resolved_config.json"
    if not resolved_config_path.exists():
        raise FileNotFoundError(f"Resolved config not found at {resolved_config_path}")
    resolved_config = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    return config_slug, resolved_config


def run_final(config, prepared_root, runs_root, checkpoint, fold_list, config_slug=None, best_from_summary=False, print_only=False, skip_existing=True):
    selected_slug, resolved_config = load_selected_variant(config, runs_root, config_slug=config_slug, best_from_summary=best_from_summary)
    selected_variant = resolved_config.get("variant", {})
    selected_config = deepcopy(config)
    selected_config["search_space"] = {}
    selected_config["_single_variant"] = (selected_variant, selected_slug)
    selected_config["fixed_args"] = resolved_args(config, selected_variant)
    phase_root = final_root(runs_root, config) / selected_slug
    save_json(
        phase_root / "resolved_config.json",
        {
            "selected_from_tuning": selected_slug,
            "dataset": selected_config["dataset"],
            "model": selected_config["model"],
            "fixed_args": selected_config["fixed_args"],
            "folds": fold_list,
        },
    )
    launch_runs(
        selected_config,
        prepared_root=prepared_root,
        runs_root=runs_root,
        checkpoint=checkpoint,
        fold_list=fold_list,
        phase="final",
        print_only=print_only,
        skip_existing=skip_existing,
    )


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.command == "prepare-data":
        prepare_data(
            config,
            raw_input_dir=args.raw_input_dir,
            prepared_root=args.prepared_root,
            force=args.force,
            print_only=args.print_only,
        )
    elif args.command == "run-tuning":
        folds = args.folds or config["tuning_folds"]
        launch_runs(
            config,
            prepared_root=args.prepared_root,
            runs_root=args.runs_root,
            checkpoint=args.checkpoint,
            fold_list=folds,
            phase="tuning",
            print_only=args.print_only,
            skip_existing=not args.force_rerun,
        )
    elif args.command == "summarize-tuning":
        summarize_phase(config, runs_root=args.runs_root, phase="tuning")
    elif args.command == "run-final":
        folds = args.folds or config["final_folds"]
        run_final(
            config,
            prepared_root=args.prepared_root,
            runs_root=args.runs_root,
            checkpoint=args.checkpoint,
            fold_list=folds,
            config_slug=args.config_slug,
            best_from_summary=args.best_from_summary,
            print_only=args.print_only,
            skip_existing=not args.force_rerun,
        )
    elif args.command == "summarize-final":
        summarize_phase(
            config,
            runs_root=args.runs_root,
            phase="final",
            config_slug=args.config_slug,
            best_from_summary=args.best_from_summary,
        )


if __name__ == "__main__":
    main()
