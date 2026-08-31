<#
Execute in PyCharm Terminal: .\run_all_experiments.ps1
Datasets: Tongji, IITD, CASIA, COEP
Models: resnet18, vgg16
#>

$root_data = "D:\PythonProject3\ctsnet\dataset\data_x_1_!"


$weight_root = Join-Path (Get-Location) "compnew_weights_conmix"


$datasets = @(
    @{name="Tongji"; train="$root_data\Tongji\train.txt"; val="$root_data\Tongji\val.txt"; num_classes=600},
    @{name="IITD"; train="$root_data\IITD\train.txt"; val="$root_data\IITD\val.txt"; num_classes=460},
    @{name="CASIA"; train="$root_data\CASIA\train.txt"; val="$root_data\CASIA\val.txt"; num_classes=620},
    @{name="COEP"; train="$root_data\COEP\train.txt"; val="$root_data\COEP\val.txt"; num_classes=163}
)

$models = @("compnew")

Write-Host "`nWeights root dir: $weight_root" -ForegroundColor Yellow

foreach ($ds in $datasets) {
    foreach ($md in $models) {

        Write-Host "`n=========================" -ForegroundColor Cyan
        Write-Host "Start training: $($ds.name) | $md | num_classes=$($ds.num_classes)" -ForegroundColor Cyan
        Write-Host "=========================" -ForegroundColor Cyan

        python train.py `
            --dataset $($ds.name) `
            --model $md `
            --train-txt $($ds.train) `
            --val-txt $($ds.val) `
            --num-classes $($ds.num_classes) `
            --weight-root "$weight_root"

        if ($LASTEXITCODE -ne 0){
            Write-Host "`n【ERROR】$($ds.name) $md training failed, exit all tasks" -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }
}

Write-Host "`n✅ All training tasks completed!" -ForegroundColor Green