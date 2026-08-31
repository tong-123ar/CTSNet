<#
Re-train unfinished model-dataset combinations (with checkpoint resume support)
Already completed (no need to retrain):
  Tongji: convnextv2, swinv2, vgg16
  CASIA: convnextv2, vgg16
  IITD: convnextv2
#>

$root_data = "D:\PythonProject3\ctsnet\cnnvit\dataset"
$weight_root = Join-Path -Path (Get-Location) -ChildPath "weights"
$tasks = @(
    # ============ Rank-1 < 0.70 的模型组合 ============

    # CASIA
    @{ds="CASIA"; train="$root_data\CASIA\train.txt"; val="$root_data\CASIA\val.txt"; num=620; model="mobilenetv3"},
    @{ds="CASIA"; train="$root_data\CASIA\train.txt"; val="$root_data\CASIA\val.txt"; num=620; model="shuffletransformer"},
    @{ds="CASIA"; train="$root_data\CASIA\train.txt"; val="$root_data\CASIA\val.txt"; num=620; model="swinv2"},

    # COEP
    @{ds="COEP"; train="$root_data\COEP\train.txt"; val="$root_data\COEP\val.txt"; num=163; model="mobilenetv3"},
    @{ds="COEP"; train="$root_data\COEP\train.txt"; val="$root_data\COEP\val.txt"; num=163; model="shuffletransformer"},

    # IITD
    @{ds="IITD"; train="$root_data\IITD\train.txt"; val="$root_data\IITD\val.txt"; num=460; model="inceptionv3"},
    @{ds="IITD"; train="$root_data\IITD\train.txt"; val="$root_data\IITD\val.txt"; num=460; model="mobilenetv3"},
    @{ds="IITD"; train="$root_data\IITD\train.txt"; val="$root_data\IITD\val.txt"; num=460; model="shuffletransformer"},
    @{ds="IITD"; train="$root_data\IITD\train.txt"; val="$root_data\IITD\val.txt"; num=460; model="swinv2"},
    @{ds="IITD"; train="$root_data\IITD\train.txt"; val="$root_data\IITD\val.txt"; num=460; model="efficientnet"},

    # REST (所有模型都 < 0.70)
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="resnet18"},
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="convnextv2"},
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="inceptionv3"},
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="mobilenetv3"},
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="shuffletransformer"},
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="swinv2"},
    @{ds="REST"; train="$root_data\REST\train.txt"; val="$root_data\REST\val.txt"; num=358; model="efficientnet"},

    # Tongji
    @{ds="Tongji"; train="$root_data\Tongji\train.txt"; val="$root_data\Tongji\val.txt"; num=600; model="mobilenetv3"},
    @{ds="Tongji"; train="$root_data\Tongji\train.txt"; val="$root_data\Tongji\val.txt"; num=600; model="shuffletransformer"},
    @{ds="Tongji"; train="$root_data\Tongji\train.txt"; val="$root_data\Tongji\val.txt"; num=600; model="swinv2"}
)
$total = $tasks.Count
$current = 0
$resume_count = 0
$fresh_count = 0
$no_resume_count = 0

Write-Host "`nTotal remaining tasks: $total" -ForegroundColor Yellow
Write-Host "Weights root dir: $weight_root`n" -ForegroundColor Yellow

foreach ($task in $tasks) {
    $current++

    # Check if this task should skip resume (vgg16 models)
    if ($task.ContainsKey("no_resume") -and $task.no_resume -eq $true) {
        $no_resume_count++
        Write-Host "`n[$current/$total] =========================================" -ForegroundColor Cyan
        Write-Host "Training: $($task.ds) | $($task.model) | num_classes=$($task.num)" -ForegroundColor Cyan
        Write-Host "[FRESH] Force fresh start (no resume) for $($task.model)" -ForegroundColor Magenta
        Write-Host "=========================================" -ForegroundColor Cyan

        # Force fresh start - delete checkpoint if exists
        $checkpoint_path = Join-Path -Path $weight_root -ChildPath $task.ds | Join-Path -ChildPath $task.model | Join-Path -ChildPath "ckpts" | Join-Path -ChildPath "last.pth"
        if (Test-Path $checkpoint_path) {
            Write-Host "[INFO] Deleting existing checkpoint: $checkpoint_path" -ForegroundColor Yellow
            Remove-Item $checkpoint_path -Force
        }

        $cmd = "python train.py --dataset $($task.ds) --model $($task.model) --train-txt $($task.train) --val-txt $($task.val) --num-classes $($task.num) --weight-root `"$weight_root`""
        Invoke-Expression $cmd
    }
    else {
        $checkpoint_path = Join-Path -Path $weight_root -ChildPath $task.ds | Join-Path -ChildPath $task.model | Join-Path -ChildPath "ckpts" | Join-Path -ChildPath "last.pth"

        if (Test-Path $checkpoint_path) {
            $resume_count++
            Write-Host "`n[$current/$total] =========================================" -ForegroundColor Cyan
            Write-Host "Training: $($task.ds) | $($task.model) | num_classes=$($task.num)" -ForegroundColor Cyan
            Write-Host "[RESUME] Found checkpoint: $checkpoint_path" -ForegroundColor Yellow
            Write-Host "=========================================" -ForegroundColor Cyan

            $cmd = "python train.py --dataset $($task.ds) --model $($task.model) --train-txt $($task.train) --val-txt $($task.val) --num-classes $($task.num) --weight-root `"$weight_root`" --resume `"$checkpoint_path`""
            Invoke-Expression $cmd
        } else {
            $fresh_count++
            Write-Host "`n[$current/$total] =========================================" -ForegroundColor Cyan
            Write-Host "Training: $($task.ds) | $($task.model) | num_classes=$($task.num)" -ForegroundColor Cyan
            Write-Host "[FRESH] No checkpoint found, starting from scratch" -ForegroundColor Gray
            Write-Host "=========================================" -ForegroundColor Cyan

            $cmd = "python train.py --dataset $($task.ds) --model $($task.model) --train-txt $($task.train) --val-txt $($task.val) --num-classes $($task.num) --weight-root `"$weight_root`""
            Invoke-Expression $cmd
        }
    }

    $ec = $LASTEXITCODE
    if ($ec -ne 0) {
        Write-Host "`n[FAIL] $($task.ds) $($task.model) training failed, exitcode=$ec" -ForegroundColor Red
        Write-Host "You can resume later by running this script again." -ForegroundColor Yellow
    } else {
        Write-Host "`n[PASS] $($task.ds) $($task.model) training completed" -ForegroundColor Green
    }
}

Write-Host "`n=========================================" -ForegroundColor Cyan
Write-Host "All remaining training tasks finished!" -ForegroundColor Green
Write-Host "Summary:" -ForegroundColor Yellow
Write-Host "  - Resumed from checkpoint: $resume_count tasks" -ForegroundColor Yellow
Write-Host "  - Started from scratch (no checkpoint): $fresh_count tasks" -ForegroundColor Yellow
Write-Host "  - Force fresh start (no resume): $no_resume_count tasks" -ForegroundColor Magenta
Write-Host "  - Total tasks: $total" -ForegroundColor Yellow
Write-Host "=========================================" -ForegroundColor Cyan

Read-Host "`nPress Enter to close"