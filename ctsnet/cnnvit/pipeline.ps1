<#
Execute in PyCharm Terminal: .\train.ps1
Datasets: Tongji, REST, IITD, COEP, CASIA
Models: resnet18, vgg16, convnextv2, inceptionv3, mobilenetv3, shuffletransformer, swinv2
Mode: Full real training pipeline
Sequence: complete all training loops first → then run getrank1.py → geteer.py → getroc.py one‑shot
Evaluation scripts load all data internally, no extra command‑line arguments passed.
If one training fails, mark FAIL and continue to next dataset‑model pair, do not exit overall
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

$models = @("resnet18","vgg16","convnextv2","inceptionv3","mobilenetv3","shuffletransformer","swinv2")

Write-Host "`nWeights root dir: $weight_root" -ForegroundColor Yellow
Write-Host "Pipeline: finish ALL training first -> single run getrank1 -> geteer -> getroc" -ForegroundColor Cyan

# --------------------------
# Stage1: complete all training tasks
# --------------------------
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

        $ec_train = $LASTEXITCODE
        if ($ec_train -ne 0){
            Write-Host "`n[FAIL] $($ds.name) $md Training failed, exitcode=$ec_train" -ForegroundColor Red
            continue
        }
        Write-Host "`n[PASS] $($ds.name) $md Training completed" -ForegroundColor Green
    }
}

Write-Host "`n🎉 All training jobs finished, start unified evaluation" -ForegroundColor Green

# --------------------------
# Stage2: one‑shot evaluation after all training done
# --------------------------

Write-Host "`nRun getrank1.py" -ForegroundColor Cyan
python getrank1.py
$ec_rank1 = $LASTEXITCODE
if ($ec_rank1 -ne 0){
    Write-Host "[WARN] getrank1 failed, exitcode=$ec_rank1" -ForegroundColor Yellow
}else{
    Write-Host "[PASS] getrank1 finished" -ForegroundColor Green
}

Write-Host "`nRun geteer.py" -ForegroundColor Cyan
python geteer.py
$ec_eer = $LASTEXITCODE
if ($ec_eer -ne 0){
    Write-Host "[WARN] geteer failed, exitcode=$ec_eer" -ForegroundColor Yellow
}else{
    Write-Host "[PASS] geteer finished" -ForegroundColor Green
}

Write-Host "`nRun getroc.py" -ForegroundColor Cyan
python getroc.py
$ec_roc = $LASTEXITCODE
if ($ec_roc -ne 0){
    Write-Host "[WARN] getroc failed, exitcode=$ec_roc" -ForegroundColor Yellow
}else{
    Write-Host "[PASS] getroc finished" -ForegroundColor Green
}

Write-Host "`n✅ Entire pipeline finished!" -ForegroundColor Green
Read-Host "Press Enter to close"