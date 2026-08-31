import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MaxViT(nn.Module):
    def __init__(self, num_classes=600, dropout: float = 0.5):
        super().__init__()

        # torchvision 的 MaxViT
        self.backbone = models.maxvit_t(
            weights=None,
            num_classes=num_classes
        )

        # 获取特征维度 - 修正这里
        # maxvit_t 的特征维度是 512
        self.num_features = 512  # maxvit_t 的 block_channels[-1] = 512

        # 保存原始 classifier 中的特征维度
        # classifier 的最后一层是 Linear(in_features=512, out_features=num_classes)
        # 我们需要重新创建 classifier 来适应新的 num_classes
        in_features = 512  # maxvit_t 的特征维度

        # 重新构建 classifier（随机初始化最后一层）
        self.backbone.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(in_features),
            nn.Linear(in_features, in_features),
            nn.Tanh(),
            nn.Linear(in_features, num_classes, bias=False),
        )

        print(f"[MaxViT] Feature dimension: {self.num_features}")
        print(f"[MaxViT] Num classes: {num_classes}")

    def forward(self, x, labels=None):
        """
        x: [B, 3, 224, 224]
        return: logits [B, num_classes], feat [B, num_features]
        """
        # 获取特征（通过 backbone 的 stem 和 blocks）
        x = self.backbone.stem(x)
        for block in self.backbone.blocks:
            x = block(x)

        # 全局池化获取特征
        feat = F.adaptive_avg_pool2d(x, 1)  # [B, 512, 1, 1]
        feat = torch.flatten(feat, 1)  # [B, 512]

        # 分类
        logits = self.backbone.classifier(x)  # 注意：classifier 包含池化，所以传入 x

        return logits, feat

    def get_embedding(self, x):
        """评估接口，返回L2归一化特征"""
        self.eval()
        with torch.no_grad():
            x = self.backbone.stem(x)
            for block in self.backbone.blocks:
                x = block(x)
            feat = F.adaptive_avg_pool2d(x, 1)
            feat = torch.flatten(feat, 1)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # MaxViT输入：3×224×224
    dummy = torch.randn(4, 3, 224, 224).to(DEVICE)

    print("==== Test MaxViT (torchvision) ====")
    model = MaxViT(num_classes=600).to(DEVICE)
    model.eval()

    with torch.no_grad():
        logits, feat = model(dummy)
        emb = model.get_embedding(dummy)

    print(f"logits shape: {logits.shape}")  # [4, 600]
    print(f"feat shape: {feat.shape}")  # [4, 512]
    print(f"embedding shape: {emb.shape}")  # [4, 512]