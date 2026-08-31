import sys
from pathlib import Path

# ===================== 路径配置 =====================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = r"D:\PythonProject3\PyTorch-GANs"
WORK = r"D:\PythonProject3\PyTorch-GANs\ConditionalGAN"
attention = r"D:\PythonProject3\gan"
p=r"D:\PythonProject3\ctsnet"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(attention))
sys.path.insert(0, str(p))
import os
import argparse
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# 导入你的cGAN模型
from ConditionalGAN.model import Generator, Discriminator

# 导入你的数据集（假设你已有）
from PalmprintDataset import PalmprintDataset

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def get_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser("cGAN Training for Palmprint Recognition")

    # 数据参数
    parser.add_argument("--dataset", type=str, required=True, help="dataset folder name under weights")
    parser.add_argument("--train-txt", type=str, required=True, help="path to train.txt")
    parser.add_argument("--val-txt", type=str, required=True, help="path to val.txt")
    parser.add_argument("--num-classes", type=int, default=600, help="number of identity classes")

    # 训练参数
    parser.add_argument("--weight-root", type=str, default="./weights", help="root directory to save weights and logs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--betas", type=tuple, default=(0.5, 0.999))
    parser.add_argument("--img-size", type=int, nargs=2, default=[32, 32])
    parser.add_argument("--device", type=str, default="cuda")

    # cGAN特定参数
    parser.add_argument("--z-dim", type=int, default=100, help="dimension of noise vector")
    parser.add_argument("--conv-dim", type=int, default=64, help="base convolution dimension")
    parser.add_argument("--y-embed-dim", type=int, default=5, help="embedding dimension for labels")
    parser.add_argument("--n-channels", type=int, default=1, help="number of image channels")

    # 恢复训练
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path for resume")

    return parser.parse_args()


def build_cgan(args):
    """构建生成器和判别器"""
    generator = Generator(
        z_dim=args.z_dim,
        n_classes=args.num_classes,
        y_embed_dim=args.y_embed_dim,
        n_channels=args.n_channels,
        conv_dim=args.conv_dim
    )

    discriminator = Discriminator(
        n_classes=args.num_classes,
        n_channels=args.n_channels,
        conv_dim=args.conv_dim
    )

    return generator, discriminator


def write_log(log_path, text):
    """写入日志"""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def plot_curves(epochs_list, g_loss_list, d_loss_list, val_acc_list, lr_list, save_dir):
    """绘制训练曲线"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))
    ax1, ax2, ax3 = axes

    # 损失曲线
    ax1.plot(epochs_list, g_loss_list, label="Generator Loss", marker="o", markersize=3)
    ax1.plot(epochs_list, d_loss_list, label="Discriminator Loss", marker="s", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("GAN Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 验证准确率
    ax2.plot(epochs_list, val_acc_list, label="Val Acc", color="orange", marker="o", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 学习率
    ax3.plot(epochs_list, lr_list, label="LR", color="green", linestyle="--", marker="x", markersize=3)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Learning Rate")
    ax3.set_title("Learning Rate Schedule")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def train_one_epoch(generator, discriminator, loader, g_optimizer, d_optimizer,
                    criterion, device, args):
    """训练一个epoch"""
    generator.train()
    discriminator.train()

    total_g_loss = 0.0
    total_d_loss = 0.0

    pbar = tqdm(loader, desc="Train")
    for imgs, labels in pbar:
        batch_size = imgs.size(0)
        imgs = imgs.to(device)
        labels = labels.to(device)

        # 真实和假的标签
        valid = torch.ones(batch_size, device=device)
        fake = torch.zeros(batch_size, device=device)

        # ---------------------
        # 训练判别器
        # ---------------------
        d_optimizer.zero_grad()

        # 真实图像的损失
        real_validity = discriminator(imgs, labels)
        d_real_loss = criterion(real_validity, valid)

        # 生成假图像
        z = torch.randn(batch_size, args.z_dim, device=device)
        gen_imgs = generator(z, labels)

        # 假图像的损失
        fake_validity = discriminator(gen_imgs.detach(), labels)
        d_fake_loss = criterion(fake_validity, fake)

        # 总判别器损失
        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        d_optimizer.step()

        # ---------------------
        # 训练生成器
        # ---------------------
        g_optimizer.zero_grad()

        gen_imgs = generator(z, labels)
        gen_validity = discriminator(gen_imgs, labels)
        g_loss = criterion(gen_validity, valid)

        g_loss.backward()
        g_optimizer.step()

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()

        pbar.set_postfix({
            "G_loss": f"{g_loss.item():.4f}",
            "D_loss": f"{d_loss.item():.4f}"
        })

    return total_g_loss / len(loader), total_d_loss / len(loader)


def val_one_epoch(generator, discriminator, loader, device, args):
    """验证模型（只计算判别器的真假准确率）"""
    generator.eval()
    discriminator.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="Val")
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)

            # 判别器输出是形状 [batch_size] 的真假概率
            validity = discriminator(imgs, labels)

            # 判断真假（阈值0.5）
            pred = (validity > 0).float()  # 输出 > 0 为真，< 0 为假
            correct += torch.sum(pred == torch.ones_like(pred)).item()
            total += labels.size(0)

    acc = correct / total
    return acc

def save_sample_images(generator, device, epoch, save_dir, args):
    """保存生成的样本图像"""
    generator.eval()
    with torch.no_grad():
        # 为每个类别生成一张图像
        n_samples = min(10, args.num_classes)
        z = torch.randn(n_samples, args.z_dim, device=device)
        labels = torch.arange(n_samples, device=device)
        gen_imgs = generator(z, labels)

        # 保存图像
        from torchvision.utils import save_image
        save_path = os.path.join(save_dir, f"generated_epoch_{epoch}.png")
        save_image(gen_imgs, save_path, nrow=5, normalize=True)
    generator.train()


if __name__ == "__main__":
    args = get_args()
    DEVICE = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")
    print(f"Image size: {args.img_size}")

    # 创建实验目录
    exp_root = os.path.join(args.weight_root, args.dataset, "cgan")
    ckpt_dir = os.path.join(exp_root, "ckpts")
    vis_dir = os.path.join(exp_root, "visual")
    gen_dir = os.path.join(exp_root, "generated")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(gen_dir, exist_ok=True)
    log_path = os.path.join(exp_root, "train_log.txt")

    write_log(log_path, f"Experiment dir: {exp_root}")
    write_log(log_path, f"Dataset: {args.dataset}")
    write_log(log_path, f"Classes: {args.num_classes}, Batch size: {args.batch_size}")
    write_log(log_path, f"z_dim: {args.z_dim}, conv_dim: {args.conv_dim}")

    # 数据预处理
    train_transform = transforms.Compose([
        transforms.Resize(tuple(args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(tuple(args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    # 加载数据集
    train_dataset = PalmprintDataset(
        txt=args.train_txt,
        transform=train_transform,
        target_size=tuple(args.img_size)
    )
    val_dataset = PalmprintDataset(
        txt=args.val_txt,
        transform=val_transform,
        target_size=tuple(args.img_size)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # 构建模型
    generator, discriminator = build_cgan(args)
    generator.to(DEVICE)
    discriminator.to(DEVICE)

    # 优化器
    g_optimizer = optim.Adam(generator.parameters(), lr=args.lr, betas=args.betas)
    d_optimizer = optim.Adam(discriminator.parameters(), lr=args.lr, betas=args.betas)

    # 学习率调度器
    g_scheduler = optim.lr_scheduler.CosineAnnealingLR(g_optimizer, T_max=args.epochs)
    d_scheduler = optim.lr_scheduler.CosineAnnealingLR(d_optimizer, T_max=args.epochs)

    # 损失函数
    criterion = nn.BCEWithLogitsLoss()

    start_epoch = 1
    best_val_acc = -1.0
    patience = 10
    patience_counter = 0

    # 恢复训练
    if args.resume is not None and os.path.exists(args.resume):
        write_log(log_path, f"Resume from {args.resume}")
        ckpt = torch.load(args.resume, map_location=DEVICE)
        generator.load_state_dict(ckpt["generator"])
        discriminator.load_state_dict(ckpt["discriminator"])
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
        if "best_val_acc" in ckpt:
            best_val_acc = ckpt["best_val_acc"]
        write_log(log_path, "Checkpoint loaded")

    # 记录曲线数据
    ep_list = []
    g_loss_list = []
    d_loss_list = []
    val_acc_list = []
    lr_list = []

    write_log(log_path, "epoch,g_loss,d_loss,val_acc,lr")

    for epoch in range(start_epoch, args.epochs + 1):
        # 训练一个epoch
        g_loss, d_loss = train_one_epoch(
            generator, discriminator, train_loader,
            g_optimizer, d_optimizer, criterion, DEVICE, args
        )

        # 验证
        val_acc = val_one_epoch(generator, discriminator, val_loader, DEVICE, args)

        # 获取当前学习率
        current_lr = g_optimizer.param_groups[0]["lr"]

        # 更新学习率
        g_scheduler.step()
        d_scheduler.step()

        # 记录数据
        ep_list.append(epoch)
        g_loss_list.append(g_loss)
        d_loss_list.append(d_loss)
        val_acc_list.append(val_acc)
        lr_list.append(current_lr)

        log_str = f"{epoch},{g_loss:.6f},{d_loss:.6f},{val_acc:.6f},{current_lr:.6f}"
        write_log(log_path, log_str)
        write_log(log_path, f"Epoch {epoch} | G_loss:{g_loss:.4f} | D_loss:{d_loss:.4f} | ValAcc:{val_acc:.4f}")

        # 保存生成图像
        if epoch % 10 == 0:
            save_sample_images(generator, DEVICE, epoch, gen_dir, args)

        # 保存模型
        save_dict = {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc
        }

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_path = os.path.join(ckpt_dir, "best.pth")
            torch.save(save_dict, best_path)
            write_log(log_path, f"New best val acc {best_val_acc:.4f}, save best.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                write_log(log_path, f"Early stop triggered after {patience} epochs without improvement.")
                break

    # 保存最终模型
    last_path = os.path.join(ckpt_dir, "last.pth")
    torch.save(save_dict, last_path)
    write_log(log_path, f"Saved last epoch checkpoint to last.pth (epoch {epoch})")

    # 绘制训练曲线
    plot_curves(ep_list, g_loss_list, d_loss_list, val_acc_list, lr_list, vis_dir)
    write_log(log_path, f"Training finished. Curves saved to {vis_dir}")