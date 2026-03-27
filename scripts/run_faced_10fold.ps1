param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,

    [Parameter(Mandatory = $true)]
    [string]$OutputRoot,

    [Parameter(Mandatory = $true)]
    [string]$LogRoot,

    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,

    [int]$Epochs = 50,
    [int]$BatchSize = 32,
    [double]$LearningRate = 1e-4
)

$ErrorActionPreference = "Stop"

for ($fold = 0; $fold -lt 10; $fold++) {
    $foldOutput = Join-Path $OutputRoot ("faced_fold" + $fold)
    $foldLog = Join-Path $LogRoot ("faced_fold" + $fold)

    New-Item -ItemType Directory -Force -Path $foldOutput | Out-Null
    New-Item -ItemType Directory -Force -Path $foldLog | Out-Null

    python run_class_finetuning.py `
        --output_dir $foldOutput `
        --log_dir $foldLog `
        --model labram_base_patch200_200 `
        --finetune $Checkpoint `
        --data_path $DataRoot `
        --dataset FACED `
        --fold $fold `
        --n_folds 10 `
        --val_fold_offset 1 `
        --input_size 1600 `
        --batch_size $BatchSize `
        --lr $LearningRate `
        --weight_decay 0.05 `
        --epochs $Epochs `
        --warmup_epochs 5 `
        --layer_decay 0.65 `
        --drop_path 0.1 `
        --disable_rel_pos_bias `
        --abs_pos_emb `
        --disable_qkv_bias `
        --seed 0
}
