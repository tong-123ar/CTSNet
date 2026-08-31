# generate_palmprints.py
import torch
import os
from torchvision.utils import save_image
from ConditionalGAN.model import Generator


def generate_palmprints(
        model_path,  # 模型权重路径
        num_samples=100,  # 生成数量
        num_classes=600,  # 类别数
        z_dim=100,  # 噪声维度
        save_dir="./generated"  # 保存目录
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建生成器
    generator = Generator(
        z_dim=z_dim,
        n_classes=num_classes,
        y_embed_dim=5,
        n_channels=1,
        conv_dim=64
    ).to(device)

    # 加载权重 - 关键修改！
    checkpoint = torch.load(model_path, map_location=device)

    # 检查是否包含 'generator' 键
    if 'generator' in checkpoint:
        # 训练保存的格式：{'generator': ..., 'discriminator': ..., 'epoch': ...}
        generator.load_state_dict(checkpoint['generator'])
        print(f"✅ 加载训练checkpoint (epoch: {checkpoint.get('epoch', 'unknown')})")
    else:
        # 如果直接是生成器权重
        generator.load_state_dict(checkpoint)
        print("✅ 加载生成器权重")

    generator.eval()

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        # 生成指定数量的图像
        z = torch.randn(num_samples, z_dim, device=device)

        # 随机分配身份标签（0 到 num_classes-1）
        labels = torch.randint(0, num_classes, (num_samples,), device=device)

        # 生成图像
        gen_imgs = generator(z, labels)

        # 保存为网格图
        save_path = os.path.join(save_dir, f"generated_{num_samples}samples.png")
        save_image(gen_imgs, save_path, nrow=10, normalize=True)
        print(f"✅ 已生成 {num_samples} 张掌纹图像，保存到: {save_path}")

        # 也可以单张保存
        for i in range(min(10, num_samples)):
            single_path = os.path.join(save_dir, f"sample_{i}_class_{labels[i].item()}.png")
            save_image(gen_imgs[i:i + 1], single_path, normalize=True)
        print(f"✅ 已保存 10 张单张图像到 {save_dir}")


if __name__ == "__main__":
    generate_palmprints(
        model_path=r"D:\PythonProject3\gan\weights\Tongji\cgan\ckpts\best.pth",
        num_samples=100,
        num_classes=600,
        save_dir="./generated_palmprints"
    )