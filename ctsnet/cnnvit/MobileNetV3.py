import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class mobilenetv3(nn.Module):
    def __init__(self, num_classes=600):
        super().__init__()
        # torchvision 原版 MobileNetV3‑Small，3通道输入，不修改第一层卷积，随机初始化
        self.backbone = models.mobilenet_v3_small(weights=None)
        # 替换原版分类头最后一层，1024‑>num_classes
        self.backbone.classifier[3] = nn.Linear(1024, num_classes)

    def forward(self, x, labels=None):
        """
        x: [B,3,224,224] 原版MobileNetV3‑Small标准输入
        return logits, feat
        feat: classifier倒数第二层输出 (B,1024)
        """
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        # 跑classifier前两层得到1024维特征
        for layer in self.backbone.classifier[:3]:
            x = layer(x)
        feat = x
        logits = self.backbone.classifier[3](feat)
        return logits, feat

    def get_embedding(self, x):
        """评估接口，返回L2归一化1024维特征，兼容getrank1/geteer"""
        self.eval()
        with torch.no_grad():
            x = self.backbone.features(x)
            x = self.backbone.avgpool(x)
            x = torch.flatten(x, 1)
            for layer in self.backbone.classifier[:3]:
                x = layer(x)
            feat = F.normalize(x, p=2, dim=1)
        return feat


# ---------------- 测试代码 ----------------
if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    B = 4
    dummy_x = torch.randn(B, 3, 224, 224).to(DEVICE)
    model = mobilenetv3(num_classes=600).to(DEVICE)
    model.eval()
    with torch.no_grad():
        logits, feat = model(dummy_x)
        emb = model.get_embedding(dummy_x)
    print(f"logits shape: {logits.shape}")
    print(f"feat shape: {feat.shape}")
    print(f"normalized embedding shape: {emb.shape}")