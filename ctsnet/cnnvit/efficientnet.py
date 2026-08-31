import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class EfficientNet(nn.Module):
    """轻量级EfficientNet，适合小数据集"""

    def __init__(self, num_classes=600, variant='b0', dropout=0.3):
        super().__init__()

        self.backbone = models.efficientnet_b0(
            weights=None,
            num_classes=num_classes,
        )

        # 获取特征维度
        self.num_features = 1280

        # 替换分类器（更简单的结构）
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout, inplace=True),
            nn.Linear(1280, num_classes)
        )


    def forward(self, x, labels=None):
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        feat = torch.flatten(x, 1)
        logits = self.backbone.classifier(feat)
        return logits, feat

    def get_embedding(self, x):
        self.eval()
        with torch.no_grad():
            x = self.backbone.features(x)
            x = self.backbone.avgpool(x)
            feat = torch.flatten(x, 1)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dummy = torch.randn(4, 3, 224, 224).to(DEVICE)

    print("==== Test EfficientNet ====")
    for variant in ['b0', 'b1', 'b2']:
        print(f"\n--- {variant} ---")
        model = EfficientNet(num_classes=600, variant=variant).to(DEVICE)
        model.eval()

        with torch.no_grad():
            logits, feat = model(dummy)
            emb = model.get_embedding(dummy)

        print(f"logits: {logits.shape}")
        print(f"feat: {feat.shape}")
        print(f"embedding: {emb.shape}")