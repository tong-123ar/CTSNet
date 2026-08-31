import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
WORK = r"D:\PythonProject3\ctsnet\work"
external_attn = r"D:\PythonProject3\External-Attention-pytorch"

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(external_attn))

import os
import re
import importlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from functools import partial

from PalmprintDataset import PalmprintDataset

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ===================== 配置参数 =====================
class Config:
    # 数据集配置
    DATASET = "Tongji"
    NUM_CLASSES = 600

    # 数据路径
    TRAIN_TXT = r"D:\PythonProject3\ctsnet\dataset\data_x_1_!\Tongji\train.txt"
    VAL_TXT = r"D:\PythonProject3\ctsnet\dataset\data_x_1_!\Tongji\val.txt"

    # 训练参数
    WEIGHT_ROOT = "./backbone_weights"
    BATCH_SIZE = 8
    EPOCHS = 20
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    IMG_SIZE = [224, 224]
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===================== 模型构建函数（基于各文件测试代码） =====================
def build_backbone_model(model_name: str, num_classes: int):
    """
    根据模型名称，使用官方测试代码中的参数构建模型
    """
    from functools import partial
    import torch.nn as nn

    if model_name == "CaiT":
        from model.backbone.CaiT import CaiT
        model = CaiT(
            img_size=224,
            patch_size=16,
            embed_dim=192,
            depth=24,
            num_heads=4,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            init_scale=1e-5,
            depth_token_only=2
        )
        # 替换分类头
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "CeiT":
        from model.backbone.CeiT import CeIT, Image2Tokens
        model = CeIT(
            hybrid_backbone=Image2Tokens(),
            patch_size=4,
            embed_dim=192,
            depth=12,
            num_heads=3,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "CoaT":
        from model.backbone.CoaT import CoaT
        model = CoaT(
            patch_size=4,
            embed_dims=[152, 152, 152, 152],
            serial_depths=[2, 2, 2, 2],
            parallel_depth=6,
            num_heads=8,
            mlp_ratios=[4, 4, 4, 4]
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "ConTNet":
        from model.backbone.ConTNet import build_model
        model = build_model(
            use_avgdown=True,
            relative=True,
            qkv_bias=True,
            pre_norm=True,
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "ConViT":
        from model.backbone.ConViT import VisionTransformer
        model = VisionTransformer(
            num_heads=16,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "ConvMixer":
        from model.backbone.ConvMixer import ConvMixer
        model = ConvMixer(dim=512, depth=12,num_classes=600)
        # ConvMixer 使用 classifier
        if hasattr(model, 'classifier'):
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "convnextv2":
        from model.backbone.convnextv2 import convnextv2_atto
        model = convnextv2_atto()
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "CPVT":
        from model.backbone.CPVT import CPVTV2
        model = CPVTV2(
            patch_size=4,
            embed_dims=[64, 128, 320, 512],
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[8, 8, 4, 4],
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            depths=[3, 4, 6, 3],
            sr_ratios=[8, 4, 2, 1]
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "DeiT":
        from model.backbone.DeiT import DistilledVisionTransformer
        model = DistilledVisionTransformer(
            patch_size=16,
            embed_dim=384,
            depth=12,
            num_classes=600,
            num_heads=6,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )
        # DeiT 输出是 (logits, distilled_logits)，取第一个
        # 分类头是 head
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "HATNet":
        from model.backbone.HATNet import HATNet
        model = HATNet(
            dims=[48, 96, 240, 384],
            head_dim=48,
            expansions=[8, 8, 4, 4],
            grid_sizes=[8, 7, 7, 1],
            num_classes=600,
            ds_ratios=[8, 4, 2, 1],
            depths=[2, 2, 6, 3]
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "LeViT":
        from model.backbone.LeViT import LeViT
        # LeViT 需要 specification 参数，使用 LeViT 默认配置
        # 查看 LeViT.py 中的 specification 列表，使用第一个
        model = LeViT(
            num_classes=600
        )
        # LeViT 使用 head 作为分类头
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "MobileViT":
        from model.backbone.MobileViT import mobilevit_xxs
        model = mobilevit_xxs()
        # MobileViT 使用 fc 作为分类头
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        elif hasattr(model, 'classifier'):
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "PIT":
        from model.backbone.PIT import PoolingTransformer
        model = PoolingTransformer(
            image_size=224,
            patch_size=14,
            stride=7,
            base_dims=[64, 64, 64],
            depth=[3, 6, 4],
            heads=[4, 8, 16],
            mlp_ratio=4
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "PVT":
        from model.backbone.PVT import PyramidVisionTransformer
        model = PyramidVisionTransformer(
            patch_size=4,
            embed_dims=[64, 128, 320, 512],
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[8, 8, 4, 4],
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            depths=[2, 2, 2, 2],
            sr_ratios=[8, 4, 2, 1]
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "resnet":
        from model.backbone.resnet import ResNet50
        model = ResNet50(600)
        # ResNet 使用 fc 作为分类头
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "resnext":
        from model.backbone.resnext import ResNeXt50
        model = ResNeXt50(600)
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "TnT":
        from model.backbone.TnT import TNT
        model = TNT(
            img_size=224,
            patch_size=16,
            outer_dim=384,
            inner_dim=24,
            depth=12,
            outer_num_heads=6,
            inner_num_heads=4,
            qkv_bias=False,
            inner_stride=4
        )
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "VOLO":
        from model.backbone.VOLO import VOLO
        model = VOLO(
            [4, 4, 8, 2],
            embed_dims=[192, 384, 384, 384],
            num_heads=[6, 12, 12, 12],
            mlp_ratios=[3, 3, 3, 3],
            downsamples=[True, False, False, False],
            outlook_attention=[True, False, False, False],
            post_layers=['ca', 'ca'],
            num_classes=600
        )
        # VOLO 输出是 tuple，取第一个作为 logits
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
        return model

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ===================== 模型列表 =====================
BACKBONE_MODELS = [
     "convnextv2", "CPVT", "DeiT",
    "HATNet",  "PIT", "PVT",
    "resnet", "resnext", "TnT", "VOLO"
]


# ===================== 单通道转三通道 =====================
class ChannelAdapter(nn.Module):
    """将单通道图像复制为三通道"""

    def forward(self, x):
        return x.repeat(1, 3, 1, 1)


# ===================== 预测试函数 =====================
def dry_run_model(model_name, model, adapter, device, num_classes=600):
    """用随机张量测试模型能否正常前向传播"""
    try:
        dummy_input = torch.randn(1, 1, 224, 224).to(device)
        dummy_input = adapter(dummy_input)

        model.eval()
        with torch.no_grad():
            outputs = model(dummy_input)

        # 处理可能的输出格式
        if isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            logits = outputs

        if logits.shape != (1, num_classes):
            return False, f"Shape mismatch: expected {(1, num_classes)}, got {logits.shape}", None

        return True, f"✅ Passed! Output shape: {logits.shape}", logits.shape

    except Exception as e:
        return False, f"❌ Failed: {str(e)}", None


# ===================== 训练函数 =====================
def train_backbone(model_name, args, skip_dry_run=False):
    """训练单个 backbone 模型"""

    print("\n" + "=" * 70)
    print(f"🚀 Training with Backbone: {model_name}")
    print("=" * 70)

    # 构建模型
    try:
        model = build_backbone_model(model_name, args.NUM_CLASSES)
    except Exception as e:
        print(f"❌ Failed to build model: {e}")
        return 0.0, model_name

    adapter = ChannelAdapter()
    model = model.to(args.DEVICE)
    adapter = adapter.to(args.DEVICE)

    # 预测试
    if not skip_dry_run:
        print(f"\n🔍 Running dry run test for {model_name}...")
        success, msg, shape = dry_run_model(model_name, model, adapter, args.DEVICE, args.NUM_CLASSES)
        print(f"   {msg}")

        if not success:
            print(f"⚠️  Model {model_name} failed dry run, skipping training.")
            return 0.0, model_name
        print(f"   ✅ Dry run passed, starting training...\n")

    # 创建实验目录
    exp_root = os.path.join(args.WEIGHT_ROOT, args.DATASET, model_name)
    ckpt_dir = os.path.join(exp_root, "ckpts")
    vis_dir = os.path.join(exp_root, "visual")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    log_path = os.path.join(exp_root, "train_log.txt")

    def write_log(text):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        print(text)

    write_log("=" * 60)
    write_log(f"Experiment: {args.DATASET} | {model_name}")
    write_log("=" * 60)
    write_log(f"Experiment dir: {exp_root}")
    write_log(f"Input size: 224x224")
    write_log(f"Num classes: {args.NUM_CLASSES}")
    write_log(f"Batch size: {args.BATCH_SIZE}")
    write_log(f"Epochs: {args.EPOCHS}")
    write_log(f"Device: {args.DEVICE}")

    # 数据加载
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    train_dataset = PalmprintDataset(
        txt=args.TRAIN_TXT,
        transform=train_transform,
        target_size=(224, 224)
    )
    val_dataset = PalmprintDataset(
        txt=args.VAL_TXT,
        transform=val_transform,
        target_size=(224, 224)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.LR, weight_decay=args.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.EPOCHS)

    # 训练循环
    best_val_acc = 0.0
    patience_counter = 0
    patience = 3

    write_log("\nepoch,train_loss,val_loss,val_acc,lr")

    for epoch in range(1, args.EPOCHS + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.EPOCHS}")
        for imgs, labels in pbar:
            imgs = imgs.to(args.DEVICE)
            labels = labels.to(args.DEVICE)
            imgs = adapter(imgs)

            optimizer.zero_grad()
            outputs = model(imgs)

            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = torch.max(logits, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Val"):
                imgs = imgs.to(args.DEVICE)
                labels = labels.to(args.DEVICE)
                imgs = adapter(imgs)

                outputs = model(imgs)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs

                loss = criterion(logits, labels)
                val_loss += loss.item()
                _, preds = torch.max(logits, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        log_str = f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f},{val_acc:.6f},{current_lr:.6f}"
        write_log(log_str)
        write_log(f"Epoch {epoch} | TrainLoss:{avg_train_loss:.4f} | ValLoss:{avg_val_loss:.4f} | ValAcc:{val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'best_val_acc': best_val_acc,
                'model_name': model_name
            }, os.path.join(ckpt_dir, 'best.pth'))
            write_log(f"New best val acc {best_val_acc:.4f}, save best.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                write_log(f"Early stop triggered after {patience} epochs.")
                break

    torch.save({
        'model': model.state_dict(),
        'epoch': epoch,
        'best_val_acc': best_val_acc,
        'model_name': model_name
    }, os.path.join(ckpt_dir, 'last.pth'))

    write_log(f"Training finished. Best Val Acc: {best_val_acc:.4f}")
    return best_val_acc, model_name


# ===================== 主函数 =====================
def main():
    args = Config()

    # 要测试的模型列表
    models_to_test = BACKBONE_MODELS

    print("=" * 70)
    print("🔬 Backbone Model Search for Palmprint Recognition")
    print("=" * 70)
    print(f"Dataset: {args.DATASET}")
    print(f"Input size: 224x224 (unified)")
    print(f"Total models to test: {len(models_to_test)}")
    print(f"Models: {models_to_test}")
    print("=" * 70)

    # ===== Phase 1: Dry Run =====
    print("\n" + "=" * 70)
    print("🔍 PHASE 1: DRY RUN TESTING ALL MODELS")
    print("=" * 70)

    dry_run_results = {}
    for model_name in models_to_test:
        print(f"\n📌 Testing {model_name}...")
        try:
            model = build_backbone_model(model_name, args.NUM_CLASSES)
            adapter = ChannelAdapter()
            model = model.to(args.DEVICE)
            adapter = adapter.to(args.DEVICE)

            success, msg, shape = dry_run_model(model_name, model, adapter, args.DEVICE, args.NUM_CLASSES)
            dry_run_results[model_name] = success
            print(f"   {msg}")
        except Exception as e:
            dry_run_results[model_name] = False
            print(f"   ❌ Failed: {str(e)}")

    # 汇总
    print("\n" + "-" * 70)
    print("📊 DRY RUN SUMMARY:")
    passed = [name for name, ok in dry_run_results.items() if ok]
    failed = [name for name, ok in dry_run_results.items() if not ok]
    print(f"  ✅ Passed ({len(passed)}): {passed}")
    print(f"  ❌ Failed ({len(failed)}): {failed}")
    print("-" * 70)

    # ===== Phase 2: Training =====
    print("\n" + "=" * 70)
    print("🚀 PHASE 2: TRAINING MODELS")
    print("=" * 70)
    print(f"Training {len(passed)} models (skipping {len(failed)} failed models)")

    results = {}

    for idx, model_name in enumerate(passed, 1):
        print(f"\n{'=' * 70}")
        print(f"📌 [{idx}/{len(passed)}] Training: {model_name}")
        print(f"{'=' * 70}")

        try:
            best_acc, name = train_backbone(model_name, args, skip_dry_run=True)
            results[name] = best_acc

            print("\n📊 Current Ranking:")
            sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
            for rank, (n, acc) in enumerate(sorted_results, 1):
                print(f"  {rank}. {n}: {acc:.4f}")

        except Exception as e:
            print(f"❌ {model_name} training failed: {str(e)}")
            results[model_name] = 0.0

    # 加入未通过的模型
    for name in failed:
        results[name] = 0.0

    # 最终结果
    print("\n" + "=" * 70)
    print("🏆 FINAL RESULTS - Backbone Model Ranking")
    print("=" * 70)

    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

    print("\nRank | Model Name | Best Val Acc | Status")
    print("-" * 60)
    for rank, (name, acc) in enumerate(sorted_results, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f" {rank}."
        status = "✅" if name in passed else "❌"
        print(f"{medal} | {name:<15} | {acc:.4f}    | {status}")

    result_path = os.path.join(args.WEIGHT_ROOT, args.DATASET, "backbone_comparison_results.txt")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)

    with open(result_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f"Backbone Model Comparison - {args.DATASET}\n")
        f.write(f"Input Size: 224x224\n")
        f.write("=" * 70 + "\n\n")
        f.write("Rank | Model Name | Best Val Acc | Status\n")
        f.write("-" * 60 + "\n")
        for rank, (name, acc) in enumerate(sorted_results, 1):
            status = "Passed" if name in passed else "Failed"
            f.write(f"{rank:4d} | {name:<15} | {acc:.4f}    | {status}\n")

    print(f"\n📁 Results saved to: {result_path}")
    print("\n" + "=" * 70)
    print("✅ ALL BACKBONE MODELS PROCESSED COMPLETELY!")
    print("=" * 70)


if __name__ == "__main__":
    # 修复 NumPy 兼容性
    import numpy as np

    if not hasattr(np, 'int'):
        np.int = int

    main()