# FACED Fine-Tuning With LaBraM

This guide runs 9-class, subject-independent emotion recognition on the FACED processed EEG files on the lab machine at `/home/admin/Downloads/FACED-Labram-V2`.

## What This Pipeline Does

1. Reads `Processed_data/subXXX.pkl` FACED subject files.
2. Resamples each trial from `250 Hz` to `200 Hz` so it matches LaBraM's fixed `200`-sample patching.
3. Cuts each 30-second trial into `8 s` windows with a configurable stride.
4. Creates deterministic subject folds for subject-independent evaluation.
5. Fine-tunes LaBraM on window-level samples.
6. Reports both window-level and trial-level metrics. For FACED, the main metric to watch is `trial_accuracy`.

## Expected Inputs

- FACED processed subject files, for example:
  - `/home/admin/Downloads/FACED-Labram-V2/Processed_data/Processed_data/sub000.pkl`
- LaBraM checkpoint:
  - [labram-base.pth](/home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth)

## 1. Create The Environment

From [LaBraM](/home/admin/Downloads/FACED-Labram-V2/LaBraM):

```bash
conda create -n labram python=3.11
conda activate labram
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia
conda install tensorboardX
pip install -r requirements.txt
```

If `requirements.txt` gives trouble on Linux, install the non-DeepSpeed dependencies manually and skip `deepspeed==0.4.0` unless you specifically need `--enable_deepspeed`.

## 2. Build The FACED Windows

Run this once:

```bash
python dataset_maker/make_FACED.py \
  --input_dir /home/admin/Downloads/FACED-Labram-V2/Processed_data/Processed_data \
  --output_dir /home/admin/Downloads/FACED-Labram-V2/FACED_prepared \
  --window_seconds 8 \
  --stride_seconds 4 \
  --n_folds 10 \
  --split_seed 2024
```

This creates:

- `/home/admin/Downloads/FACED-Labram-V2/FACED_prepared/windows/...`
- `/home/admin/Downloads/FACED-Labram-V2/FACED_prepared/metadata.csv`
- `/home/admin/Downloads/FACED-Labram-V2/FACED_prepared/folds.json`
- `/home/admin/Downloads/FACED-Labram-V2/FACED_prepared/dataset_info.json`

## 3. Train One Fold

From [LaBraM](/home/admin/Downloads/FACED-Labram-V2/LaBraM):

```bash
python run_class_finetuning.py \
  --output_dir /home/admin/Downloads/FACED-Labram-V2/outputs/faced_fold0 \
  --log_dir /home/admin/Downloads/FACED-Labram-V2/logs/faced_fold0 \
  --model labram_base_patch200_200 \
  --finetune /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth \
  --data_path /home/admin/Downloads/FACED-Labram-V2/FACED_prepared \
  --dataset FACED \
  --fold 0 \
  --n_folds 10 \
  --val_fold_offset 1 \
  --input_size 1600 \
  --batch_size 32 \
  --lr 1e-4 \
  --weight_decay 0.05 \
  --epochs 50 \
  --warmup_epochs 5 \
  --layer_decay 0.65 \
  --drop_path 0.1 \
  --disable_rel_pos_bias \
  --abs_pos_emb \
  --disable_qkv_bias \
  --seed 0
```

Notes:

- `--input_size 1600` matches the `8 s x 200 Hz` window length.
- `trial_accuracy` is the most important metric for FACED.
- The saved best checkpoint is `checkpoint-best.pth` inside the output directory.

## 4. Evaluate A Trained Fold

```bash
python run_class_finetuning.py \
  --eval \
  --output_dir /home/admin/Downloads/FACED-Labram-V2/outputs/faced_fold0 \
  --model labram_base_patch200_200 \
  --resume /home/admin/Downloads/FACED-Labram-V2/outputs/faced_fold0/checkpoint-best.pth \
  --data_path /home/admin/Downloads/FACED-Labram-V2/FACED_prepared \
  --dataset FACED \
  --fold 0 \
  --n_folds 10 \
  --val_fold_offset 1 \
  --input_size 1600 \
  --batch_size 32 \
  --disable_rel_pos_bias \
  --abs_pos_emb \
  --disable_qkv_bias
```

## 5. Run All 10 Folds

Use the bash helper script:

```bash
bash scripts/run_faced_10fold.sh \
  /home/admin/Downloads/FACED-Labram-V2/FACED_prepared \
  /home/admin/Downloads/FACED-Labram-V2/outputs \
  /home/admin/Downloads/FACED-Labram-V2/logs \
  /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth
```

If you prefer PowerShell on Linux, the existing script also works with `pwsh`:

```bash
pwsh -File scripts/run_faced_10fold.ps1 \
  -DataRoot /home/admin/Downloads/FACED-Labram-V2/FACED_prepared \
  -OutputRoot /home/admin/Downloads/FACED-Labram-V2/outputs \
  -LogRoot /home/admin/Downloads/FACED-Labram-V2/logs \
  -Checkpoint /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth
```

## 6. What To Report

For each fold, report:

- `trial_accuracy`
- `trial_balanced_accuracy`
- `trial_f1_weighted`
- `trial_cohen_kappa`

Then average those metrics across the 10 folds.

## 7. Hyperparameter Tuning

The repo now includes a config-driven tuning workflow in:

- [faced_tuning.py](/home/admin/Downloads/FACED-Labram-V2/LaBraM/scripts/faced_tuning.py)
- [faced_tune_8s.json](/home/admin/Downloads/FACED-Labram-V2/LaBraM/configs/faced_tune_8s.json)
- [faced_tune_4s.json](/home/admin/Downloads/FACED-Labram-V2/LaBraM/configs/faced_tune_4s.json)

The tuning workflow is intentionally split into two phases:

1. tune on the validation fold only
2. after choosing the best config, rerun it with full test evaluation

During tuning, test-fold evaluation is disabled so model selection is based only on validation performance.

### 8 s Tuning

Prepare the `8 s / 4 s` dataset variant:

```bash
python scripts/faced_tuning.py prepare-data \
  --config configs/faced_tune_8s.json \
  --raw-input-dir /home/admin/Downloads/FACED-Labram-V2/Processed_data/Processed_data \
  --prepared-root /home/admin/Downloads/FACED-Labram-V2/prepared_data
```

Run the 8 s sweep on the tuning folds listed in the config:

```bash
python scripts/faced_tuning.py run-tuning \
  --config configs/faced_tune_8s.json \
  --prepared-root /home/admin/Downloads/FACED-Labram-V2/prepared_data \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs \
  --checkpoint /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth
```

Summarize the sweep and rank configs by mean `val_trial_accuracy`:

```bash
python scripts/faced_tuning.py summarize-tuning \
  --config configs/faced_tune_8s.json \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs
```

Run the selected best 8 s config on all 10 folds with test evaluation enabled:

```bash
python scripts/faced_tuning.py run-final \
  --config configs/faced_tune_8s.json \
  --prepared-root /home/admin/Downloads/FACED-Labram-V2/prepared_data \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs \
  --checkpoint /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth \
  --best-from-summary
```

Summarize the final 8 s run:

```bash
python scripts/faced_tuning.py summarize-final \
  --config configs/faced_tune_8s.json \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs \
  --best-from-summary
```

### 4 s Tuning

Prepare the `4 s / 2 s` dataset variant:

```bash
python scripts/faced_tuning.py prepare-data \
  --config configs/faced_tune_4s.json \
  --raw-input-dir /home/admin/Downloads/FACED-Labram-V2/Processed_data/Processed_data \
  --prepared-root /home/admin/Downloads/FACED-Labram-V2/prepared_data
```

Run the 4 s sweep:

```bash
python scripts/faced_tuning.py run-tuning \
  --config configs/faced_tune_4s.json \
  --prepared-root /home/admin/Downloads/FACED-Labram-V2/prepared_data \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs \
  --checkpoint /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth
```

Summarize the sweep:

```bash
python scripts/faced_tuning.py summarize-tuning \
  --config configs/faced_tune_4s.json \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs
```

Run the selected best 4 s config on all 10 folds:

```bash
python scripts/faced_tuning.py run-final \
  --config configs/faced_tune_4s.json \
  --prepared-root /home/admin/Downloads/FACED-Labram-V2/prepared_data \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs \
  --checkpoint /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth \
  --best-from-summary
```

Summarize the final 4 s run:

```bash
python scripts/faced_tuning.py summarize-final \
  --config configs/faced_tune_4s.json \
  --runs-root /home/admin/Downloads/FACED-Labram-V2/hparam_runs \
  --best-from-summary
```

### Search Spaces Included

The default search spaces are intentionally narrow and practical:

- `8 s`: tunes `lr`, `drop_path`, `layer_decay`, and `clip_grad`
- `4 s`: tunes `batch_size`, `lr`, `drop_path`, `layer_decay`, and `clip_grad`

If you want to enlarge or shrink the search, edit the JSON config files directly.

## 8. Simple Unattended 8 s Pipeline

If your `8 s / 4 s` FACED dataset is already prepared and you want one command that:

1. runs an Optuna-based hyperparameter search on the prepared `8 s` dataset
2. automatically selects the best trial by mean validation `trial_accuracy`
3. runs the final 10-fold training with that selected trial

use:

```bash
bash scripts/run_faced_8s_hparam_and_final.sh \
  /home/admin/Downloads/FACED-Labram-V2/FACED_prepared \
  /home/admin/Downloads/FACED-Labram-V2/hparam_pipeline_runs \
  /home/admin/Downloads/FACED-Labram-V2/LaBraM/checkpoints/labram-base.pth
```

This uses the existing prepared `8 s` dataset directly. It does not rebuild the data.

By default, the script:

- tunes on folds `0 1 2 3 4`
- uses Optuna TPE search with pruning
- searches over `lr`, `weight_decay`, `drop_path`, `layer_decay`, and `smoothing`
- keeps the proven `8 s` data preparation and batch setup fixed
- then reruns the selected best config on all 10 folds

Outputs are written under the output root you provide:

- `optuna_study.db`
- `optuna_trials.csv`
- `best_trial.json`
- `final_full_run/final_summary.json`
- `final_full_run/final_summary.csv`

The final number to report remains the mean test `trial_accuracy` from `final_full_run/final_summary.json`.

## Practical Defaults

- Window length: `8 s`
- Stride: `4 s`
- Batch size: `32`
- LR: `1e-4`
- Epochs: `50`
- Warmup: `5`
- Weight decay: `0.05`
- Layer decay: `0.65`

## Troubleshooting

- If CUDA runs out of memory, reduce `--batch_size` to `16`.
- If training is unstable, try `--lr 5e-5`.
- If you want more overlap, rebuild the dataset with `--stride_seconds 2`.
- If you rebuild the dataset with a new window or stride, point `--data_path` to the rebuilt output directory.
