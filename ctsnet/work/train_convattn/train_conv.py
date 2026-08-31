import sys
from pathlib import Path

# train.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
WORK = r"D:\PythonProject3\ctsnet\work"
conv_module = r"D:\PythonProject3\External-Attention-pytorch"

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(conv_module))

import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from compnew_conv import compnew
from PalmprintDataset import PalmprintDataset

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ===================== 配置参数 =====================
class Config:
    # 数据集配置
    DATASET = "Tongji"  # Tongji, IITD, CASIA, COEP
    NUM_CLASSES = 600  # Tongji:600, IITD:460, CASIA:620, COEP:163

    # 数据路径
    TRAIN_TXT = r"D:\PythonProject3\ctsnet\dataset\data_x_1_!\Tongji\train.txt"
    VAL_TXT = r"D:\PythonProject3\ctsnet\dataset\data_x_1_!\Tongji\val.txt"

    # 训练参数
    WEIGHT_ROOT = "./compnew_weights_eca_lconv"
    BATCH_SIZE = 32
    EPOCHS = 80
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    IMG_SIZE = [128, 128]
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ===================== 所有要测试的卷积类型 =====================
    CONV_TYPES = [
        "condconv",
        "dsconv",
        "dynamicconv",
        "mbconv"
    ]
    MODEL = 'compnew'


def build_model(name, num_classes, conv_type):
    if name == "compnew":
        return compnew(num_classes=num_classes, conv_type=conv_type)
    else:
        raise NotImplementedError(f"model {name} not supported")


def write_log(log_path, text):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def plot_curves(epochs_list, train_loss_list, val_loss_list, val_acc_list, lr_list, save_dir):
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    ax1, ax2 = axes

    ax1.plot(epochs_list, train_loss_list, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs_list, val_loss_list, label="Val Loss", marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_list, val_acc_list, label="Val Acc", color="orange", marker="o", markersize=3)
    ax2_twin = ax2.twinx()
    ax2_twin.plot(epochs_list, lr_list, label="LR", color="green", linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2_twin.set_ylabel("Learning Rate")
    ax2.set_title("Val Acc & LR Curve")
    ax2.legend(loc="upper left")
    ax2_twin.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Train")
    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        output = model(imgs, labels)
        if len(output) == 3:
            logits, feat, router_weights = output
        else:
            logits, feat = output

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = torch.argmax(logits, dim=1)
        correct += torch.sum(pred == labels).item()
        total += labels.size(0)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100. * correct / total:.2f}%"
        })

    return total_loss / len(loader)


def val_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="Val")
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)

            output = model(imgs, labels)
            if len(output) == 3:
                logits, feat, router_weights = output
            else:
                logits, feat = output

            loss = criterion(logits, labels)
            total_loss += loss.item()
            pred = torch.argmax(logits, dim=1)
            correct += torch.sum(pred == labels).item()
            total += labels.size(0)

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100. * correct / total:.2f}%"
            })

    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc


# ===================== 训练单个卷积类型 =====================
def train_single_conv(conv_type, args):
    """训练单个卷积类型，返回最佳准确率"""

    print("\n" + "=" * 70)
    print(f"🚀 Training with Convolution: {conv_type}")
    print("=" * 70)

    # 创建实验目录
    exp_root = os.path.join(args.WEIGHT_ROOT, args.DATASET, f"{args.MODEL}_{conv_type}")
    ckpt_dir = os.path.join(exp_root, "ckpts")
    vis_dir = os.path.join(exp_root, "visual")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    log_path = os.path.join(exp_root, "train_log.txt")

    write_log(log_path, f"=" * 60)
    write_log(log_path, f"Experiment: {args.DATASET} | {args.MODEL} | conv={conv_type}")
    write_log(log_path, f"=" * 60)
    write_log(log_path, f"Experiment dir: {exp_root}")
    write_log(log_path, f"Train txt: {args.TRAIN_TXT}")
    write_log(log_path, f"Val txt: {args.VAL_TXT}")
    write_log(log_path, f"Num classes: {args.NUM_CLASSES}")
    write_log(log_path, f"Batch size: {args.BATCH_SIZE}")
    write_log(log_path, f"Epochs: {args.EPOCHS}")
    write_log(log_path, f"Learning rate: {args.LR}")
    write_log(log_path, f"Device: {args.DEVICE}")

    # 数据增强
    train_transform = transforms.Compose([
        transforms.Resize(args.IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(args.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    # 加载数据
    train_dataset = PalmprintDataset(
        txt=args.TRAIN_TXT,
        transform=train_transform,
        target_size=tuple(args.IMG_SIZE)
    )
    val_dataset = PalmprintDataset(
        txt=args.VAL_TXT,
        transform=val_transform,
        target_size=tuple(args.IMG_SIZE)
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

    # 构建模型
    model = build_model(args.MODEL, args.NUM_CLASSES, conv_type).to(args.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.LR, weight_decay=args.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.EPOCHS)

    # 训练记录
    ep_list = []
    tr_loss_list = []
    va_loss_list = []
    va_acc_list = []
    lr_list = []

    best_val_acc = -1.0
    patience_counter = 0
    patience = 3

    write_log(log_path, "\nepoch,train_loss,val_loss,val_acc,lr")

    for epoch in range(1, args.EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, args.DEVICE)
        va_loss, va_acc = val_one_epoch(model, val_loader, criterion, args.DEVICE)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        ep_list.append(epoch)
        tr_loss_list.append(tr_loss)
        va_loss_list.append(va_loss)
        va_acc_list.append(va_acc)
        lr_list.append(current_lr)

        log_str = f"{epoch},{tr_loss:.6f},{va_loss:.6f},{va_acc:.6f},{current_lr:.6f}"
        write_log(log_path, log_str)
        write_log(log_path, f"Epoch {epoch} | TrainLoss:{tr_loss:.4f} | ValLoss:{va_loss:.4f} | ValAcc:{va_acc:.4f}")

        save_dict = {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "conv_type": conv_type
        }

        # 保存最佳模型
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            patience_counter = 0
            best_path = os.path.join(ckpt_dir, "best.pth")
            torch.save(save_dict, best_path)
            write_log(log_path, f"New best val acc {best_val_acc:.4f}, save best.pth")
        else:
            patience_counter += 1
            write_log(log_path, f"No improvement, patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                write_log(log_path, f"Early stop triggered after {patience} epochs.")
                break

    # 保存最后模型
    last_path = os.path.join(ckpt_dir, "last.pth")
    torch.save(save_dict, last_path)
    write_log(log_path, f"Saved last epoch checkpoint to last.pth")

    # 绘图
    plot_curves(ep_list, tr_loss_list, va_loss_list, va_acc_list, lr_list, vis_dir)
    write_log(log_path, f"Training finished. Curves saved to {vis_dir}")

    print(f"\n✅ {conv_type} completed! Best Val Acc: {best_val_acc:.4f}")

    return best_val_acc, conv_type


# ===================== 主函数：循环训练所有卷积类型 =====================
def main():
    args = Config()

    print("=" * 70)
    print("🔬 Convolution Type Search for Palmprint Recognition")
    print("=" * 70)
    print(f"Dataset: {args.DATASET}")
    print(f"Model: {args.MODEL}")
    print(f"Total convolution types to test: {len(args.CONV_TYPES)}")
    print(f"Conv types: {args.CONV_TYPES}")
    print("=" * 70)

    # 存储所有结果
    results = {}

    for idx, conv_type in enumerate(args.CONV_TYPES, 1):
        print(f"\n{'=' * 70}")
        print(f"📌 [{idx}/{len(args.CONV_TYPES)}] Testing convolution: {conv_type}")
        print(f"{'=' * 70}")

        try:
            best_acc, conv = train_single_conv(conv_type, args)
            results[conv] = best_acc

            # 打印当前排名
            print("\n📊 Current Ranking:")
            sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
            for rank, (name, acc) in enumerate(sorted_results, 1):
                print(f"  {rank}. {name}: {acc:.4f}")

        except Exception as e:
            print(f"❌ {conv_type} failed: {str(e)}")
            results[conv_type] = 0.0

    # 最终结果汇总
    print("\n" + "=" * 70)
    print("🏆 FINAL RESULTS - Convolution Type Ranking")
    print("=" * 70)

    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

    print("\nRank | Convolution Type | Best Val Acc")
    print("-" * 50)
    for rank, (name, acc) in enumerate(sorted_results, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f" {rank}."
        print(f"{medal} | {name:<15} | {acc:.4f}")

    # 保存结果到文件
    result_path = os.path.join(args.WEIGHT_ROOT, args.DATASET, "conv_comparison_results.txt")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)

    with open(result_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f"Convolution Type Comparison - {args.DATASET}\n")
        f.write("=" * 70 + "\n\n")
        f.write("Rank | Convolution Type | Best Val Acc\n")
        f.write("-" * 50 + "\n")
        for rank, (name, acc) in enumerate(sorted_results, 1):
            f.write(f"{rank:4d} | {name:<15} | {acc:.4f}\n")
        f.write("\n" + "=" * 70 + "\n")
        f.write(f"Best convolution type: {sorted_results[0][0]} ")
        f.write(f"(Acc: {sorted_results[0][1]:.4f})\n")
        f.write("=" * 70 + "\n")

    print(f"\n📁 Results saved to: {result_path}")
    print("\n" + "=" * 70)
    print("✅ ALL CONVOLUTION TYPES TRAINED COMPLETELY!")
    print("=" * 70)


if __name__ == "__main__":
    main()