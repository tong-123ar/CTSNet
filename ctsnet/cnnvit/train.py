import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
CNNVIT_DIR = BASE_DIR / "cnnvit"
WORK = r"D:\PythonProject3\ctsnet\work"
attention = r"D:\PythonProject3\External-Attention-pytorch"
ctsnet = r"D:\PythonProject3\ctsnet"

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(CNNVIT_DIR))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(attention))
sys.path.insert(0, str(ctsnet))

import os
import argparse
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from MobileNetV3 import mobilenetv3
from convnextv2 import ConvNeXtV2
from inceptionv3 import InceptionV3
from resnet import ResNet18
from ShuffleTransformer import ShuffleTransformer
from swin_transformer_v2 import SwinTransformerV2
from vgg16 import VGG16
from efficientnet import EfficientNet

from PalmprintDataset import PalmprintDataset

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

MODEL_INPUT_CFG = {
    "resnet18": {"in_channels": 3, "img_size": [224, 224]},
    "vgg16": {"in_channels": 3, "img_size": [224, 224]},
    "convnextv2": {"in_channels": 3, "img_size": [224, 224]},
    "inceptionv3": {"in_channels": 3, "img_size": [299, 299]},
    "mobilenetv3": {"in_channels": 3, "img_size": [224, 224]},
    "shuffletransformer": {"in_channels": 3, "img_size": [224, 224]},
    "swinv2": {"in_channels": 1, "img_size": [128, 128]},
    "efficientnet": {"in_channels": 3, "img_size": [224, 224]}
}


def get_args():
    parser = argparse.ArgumentParser("Palmprint Recognition Training Script")
    parser.add_argument("--dataset", type=str, required=True, help="dataset folder name under weights")
    parser.add_argument("--model", type=str, required=True, )
    parser.add_argument("--train-txt", type=str, required=True, help="path to train.txt")
    parser.add_argument("--val-txt", type=str, required=True, help="path to val.txt")
    parser.add_argument("--num-classes", type=int, default=600)
    parser.add_argument("--weight-root", type=str, default="./weights", help="root directory to save weights and logs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--img-size", type=int, nargs=2, default=None, help="None=auto use model config; else override")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path for resume")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--test-run", action="store_true", help="Simulate full training with dummy data, produce same file structure")
    return parser.parse_args()


def build_model(name, num_classes):
    if name == "resnet18":
        return ResNet18(num_classes=num_classes)
    elif name == "vgg16":
        return VGG16(num_classes=num_classes)
    elif name == "convnextv2":
        return ConvNeXtV2(num_classes=num_classes)
    elif name == "inceptionv3":
        return InceptionV3(num_classes=num_classes)
    elif name == "mobilenetv3":
        return mobilenetv3(num_classes=num_classes)
    elif name == "shuffletransformer":
        return ShuffleTransformer(num_classes=num_classes)
    elif name == "swinv2":
        return SwinTransformerV2(num_classes=num_classes)
    elif name == 'efficientnet':
        return EfficientNet(num_classes=num_classes)
    else:
        raise NotImplementedError(
            f"model [{name}] not supported. available: resnet18,vgg16,convnextv2,inceptionv3,mobilenetv3,shuffletransformer,swinv2")


def get_transform(model_name, override_img_size=None):
    cfg = MODEL_INPUT_CFG[model_name]
    target_size = override_img_size if override_img_size is not None else cfg["img_size"]
    in_ch = cfg["in_channels"]

    train_ops = [transforms.Resize(target_size)]
    val_ops = [transforms.Resize(target_size)]

    if in_ch == 3:
        train_ops.append(transforms.Grayscale(num_output_channels=3))
        val_ops.append(transforms.Grayscale(num_output_channels=3))
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = [0.5]
        std = [0.5]

    train_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    val_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    return transforms.Compose(train_ops), transforms.Compose(val_ops), target_size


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
    pbar = tqdm(loader, desc="Train")
    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits, feat = model(imgs, labels)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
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
            logits, feat = model(imgs)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            pred = torch.argmax(logits, dim=1)
            correct += torch.sum(pred == labels).item()
            total += labels.size(0)
    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc


# Dummy内存数据集，不需要磁盘图片
class DummyDataset(Dataset):
    def __init__(self, n_samples, num_classes, in_channels, img_size):
        self.n_samples = n_samples
        self.num_classes = num_classes
        self.c = in_channels
        self.H, self.W = img_size

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        img = torch.randn(self.c, self.H, self.W)
        label = torch.randint(0, self.num_classes, (1,)).item()
        return img, label


def quick_test_run_sim_train(model_name, num_classes, exp_root, batch_size, device, sim_epochs=3):
    """
    --test‑run: 模拟完整训练，执行前向+反向传播，产出和正式训练完全相同目录文件
    exp_root: weights/dataset/model，ckpts、visual、log全部输出到此
    sim_epochs：模拟跑多少个epoch
    """
    print(f"\n==== Quick‑Run Simulate Full Training [{model_name}], sim_epochs={sim_epochs} ====")
    cfg = MODEL_INPUT_CFG[model_name]
    in_c = cfg["in_channels"]
    H, W = cfg["img_size"]

    ckpt_dir = os.path.join(exp_root, "ckpts")
    vis_dir = os.path.join(exp_root, "visual")
    log_path = os.path.join(exp_root, "train_log.txt")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    model = build_model(model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sim_epochs)

    # 内存dummy数据集，不生成磁盘图片
    train_ds = DummyDataset(n_samples=200, num_classes=num_classes, in_channels=in_c, img_size=[H, W])
    val_ds = DummyDataset(n_samples=80, num_classes=num_classes, in_channels=in_c, img_size=[H, W])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    write_log(log_path, f"[SIM‑TRAIN] Experiment dir: {exp_root}")
    write_log(log_path, f"[SIM‑TRAIN] Model: {model_name}, img_size={[H,W]}, in_channels={in_c}")
    write_log(log_path, "epoch,train_loss,val_loss,val_acc,lr")

    ep_list = []
    tr_loss_list = []
    va_loss_list = []
    va_acc_list = []
    lr_list = []
    best_val_acc = -1.0

    for epoch in range(1, sim_epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = val_one_epoch(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        ep_list.append(epoch)
        tr_loss_list.append(tr_loss)
        va_loss_list.append(va_loss)
        va_acc_list.append(va_acc)
        lr_list.append(current_lr)

        log_str = f"{epoch},{tr_loss:.6f},{va_loss:.6f},{va_acc:.6f},{current_lr:.6f}"
        write_log(log_path, log_str)
        write_log(log_path, f"SIM Epoch {epoch} | TrainLoss:{tr_loss:.4f} | ValLoss:{va_loss:.4f} | ValAcc:{va_acc:.4f}")

        save_dict = {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc
        }
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_path = os.path.join(ckpt_dir, "best.pth")
            torch.save(save_dict, best_path)
            write_log(log_path, f"SIM new best acc {best_val_acc:.4f}, saved best.pth")

    last_path = os.path.join(ckpt_dir, "last.pth")
    torch.save(save_dict, last_path)
    write_log(log_path, f"SIM saved last.pth at epoch {epoch}")

    plot_curves(ep_list, tr_loss_list, va_loss_list, va_acc_list, lr_list, vis_dir)
    write_log(log_path, "[SIM‑TRAIN] Finished, curves saved.")
    print("==== Quick‑Run Sim‑Training PASS ====\n")
    return True


if __name__ == "__main__":
    args = get_args()
    DEVICE = args.device if torch.cuda.is_available() else "cpu"

    if args.test_run:
        exp_root = os.path.join(args.weight_root, args.dataset, args.model)
        os.makedirs(exp_root, exist_ok=True)
        ok = quick_test_run_sim_train(
            model_name=args.model,
            num_classes=args.num_classes,
            exp_root=exp_root,
            batch_size=args.batch_size,
            device=DEVICE,
            sim_epochs=1
        )
        sys.exit(0 if ok else 1)

    # ========== 正式训练逻辑完全不动 ==========
    train_transform, val_transform, target_img_size = get_transform(
        args.model,
        override_img_size=tuple(args.img_size) if args.img_size is not None else None
    )

    exp_root = os.path.join(args.weight_root, args.dataset, f"{args.model}")
    ckpt_dir = os.path.join(exp_root, "ckpts")
    vis_dir = os.path.join(exp_root, "visual")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    log_path = os.path.join(exp_root, "train_log.txt")

    write_log(log_path, f"Experiment dir: {exp_root}")
    write_log(log_path, f"Model: {args.model}, auto img_size={target_img_size}")
    write_log(log_path, f"Train txt: {args.train_txt}, Val txt: {args.val_txt}")

    train_dataset = PalmprintDataset(txt=args.train_txt, transform=train_transform, target_size=target_img_size)
    val_dataset = PalmprintDataset(txt=args.val_txt, transform=val_transform, target_size=target_img_size)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(args.model, args.num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_val_acc = -1.0
    patience = 15
    patience_counter = 0

    if args.resume is not None and os.path.exists(args.resume):
        write_log(log_path, f"Resume from {args.resume}")
        ckpt = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
        if "best_val_acc" in ckpt:
            best_val_acc = ckpt["best_val_acc"]
        write_log(log_path, "Checkpoint loaded")

    ep_list = []
    tr_loss_list = []
    va_loss_list = []
    va_acc_list = []
    lr_list = []

    write_log(log_path, "epoch,train_loss,val_loss,val_acc,lr")

    for epoch in range(start_epoch, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        va_loss, va_acc = val_one_epoch(model, val_loader, criterion, DEVICE)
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
            "best_val_acc": best_val_acc
        }

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            patience_counter = 0
            best_path = os.path.join(ckpt_dir, "best.pth")
            tmp_best = best_path + ".tmp"
            try:
                torch.save(save_dict, tmp_best)
                os.replace(tmp_best, best_path)
                write_log(log_path, f"New best val acc {best_val_acc:.4f}, save best.pth")
            except Exception as e:
                write_log(log_path, f"WARNING: failed to save best.pth, error: {str(e)}")
                if os.path.exists(tmp_best):
                    os.remove(tmp_best)
        else:
            patience_counter += 1
            write_log(log_path, f"No improvement, patience counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                write_log(log_path, f"Early stop triggered after {patience} epochs without improvement.")
                break

    last_path = os.path.join(ckpt_dir, "last.pth")
    tmp_last = last_path + ".tmp"
    try:
        torch.save(save_dict, tmp_last)
        os.replace(tmp_last, last_path)
        write_log(log_path, f"Saved last epoch checkpoint to last.pth (epoch {epoch})")
    except Exception as e:
        write_log(log_path, f"WARNING: failed to save last.pth, error: {str(e)}")
        if os.path.exists(tmp_last):
            os.remove(tmp_last)

    plot_curves(ep_list, tr_loss_list, va_loss_list, va_acc_list, lr_list, vis_dir)
    write_log(log_path, f"Training finished. Curves saved to {vis_dir}")