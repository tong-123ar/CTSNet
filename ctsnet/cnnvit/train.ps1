<#
Execute in PyCharm Terminal: .\run_all_experiments.ps1
Datasets: Tongji, REST, IITD, COEP, CASIA
Models: resnet18, vgg16, convnextv2, inceptionv3, mobilenetv3, shuffletransformer, swinv2
Mode: Full real training, NOT test‑run
If one pair fails, mark FAIL and continue to next task, do not exit overall
#>

$root_data = "D:\PythonProject3\ctsnet\cnnvit\dataset"
$weight_root = Join-Path (Get-Location) "weights"

$datasets = @(
    @{name="Tongji";   train="$root_data\Tongji\train.txt";   val="$root_data\Tongji\val.txt";   num_classes=600},
    @{name="REST";     train="$root_data\REST\train.txt";     val="$root_data\REST\val.txt";     num_classes=358},
    @{name="IITD";     train="$root_data\IITD\train.txt";     val="$root_data\IITD\val.txt";     num_classes=460},
    @{name="COEP";     train="$root_data\COEP\train.txt";     val="$root_data\COEP\val.txt";     num_classes=163},
    @{name="CASIA";    train="$root_data\CASIA\train.txt";    val="$root_data\CASIA\val.txt";    num_classes=620}
)

# 7 models strictly aligned with build_model
$models = @("resnet18","vgg16","convnextv2","inceptionv3","mobilenetv3","shuffletransformer","swinv2")

Write-Host "`nWeights root dir: $weight_root" -ForegroundColor Yellow
Write-Host "Mode: Full real training" -ForegroundColor Cyan

foreach ($ds in $datasets) {
    foreach ($md in $models) {

        Write-Host "`n=========================" -ForegroundColor Cyan
        Write-Host "Training: $($ds.name) | $md | num_classes=$($ds.num_classes)" -ForegroundColor Cyan
        Write-Host "=========================" -ForegroundColor Cyan

        python train.py `
            --dataset $($ds.name) `
            --model $md `
            --train-txt $($ds.train) `
            --val-txt $($ds.val) `
            --num-classes $($ds.num_classes) `
            --weight-root "$weight_root"

        $ec = $LASTEXITCODE
        if ($ec -ne 0){
            Write-Host "`n[FAIL] $($ds.name) $md training failed, exitcode=$ec" -ForegroundColor Red
        }else{
            Write-Host "`n[PASS] $($ds.name) $md training completed" -ForegroundColor Green
        }
    }
}

Write-Host "`nAll dataset‑model training tasks finished!" -ForegroundColor Green
Read-Host "Press Enter to close"