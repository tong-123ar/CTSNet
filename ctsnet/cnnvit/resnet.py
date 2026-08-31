import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNet18(nn.Module):
    def __init__(self, num_classes=600):
        super().__init__()
        # 原版 torchvision resnet18，weights=None随机初始化
        self.backbone = models.resnet18(weights=None)
        # 仅替换最后的全连接层，其余全部原生不变
        self.backbone.fc = nn.Linear(512, num_classes)

    def forward(self, x, labels=None):
        """
        x: [B, 3, 224, 224] 原版标准输入尺寸
        return logits:(B, num_classes), feat:(B, 512)
        feat: avgpool之后、fc之前的特征
        """
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        feat = self.backbone.avgpool(x)
        feat = torch.flatten(feat, 1)
        logits = self.backbone.fc(feat)
        return logits, feat

    def get_embedding(self, x):
        """评估提取L2归一化特征，供getrank1 / geteer调用"""
        self.eval()
        with torch.no_grad():
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)

            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            x = self.backbone.layer4(x)

            feat = self.backbone.avgpool(x)
            feat = torch.flatten(feat, 1)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18(num_classes=600).to(DEVICE)
    model.eval()
    # 原版标准输入 B,3,224,224
    dummy = torch.randn(4, 3, 224, 224).to(DEVICE)
    with torch.no_grad():
        logits, feat = model(dummy)
        emb = model.get_embedding(dummy)
    print(f"logits shape: {logits.shape}")
    print(f"feat shape: {feat.shape}")
    print(f"embedding shape: {emb.shape}")