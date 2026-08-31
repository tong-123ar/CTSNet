import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGG16(nn.Module):
    def __init__(self, num_classes=600,dropout: float = 0.5):
        super().__init__()
        # torchvision原版VGG16，3通道输入，不修改第一层卷积，随机初始化
        self.backbone = models.vgg16(num_classes=num_classes,weights=None)

        self.classifier=nn.Linear(512, num_classes)
        self.backbone.avgpool=nn.AvgPool2d((7,7))

    def forward(self, x, labels=None):
        """
        x: [B,3,224,224] 原版VGG16输入
        return logits, feat
        feat: classifier倒数第二层输出 (B,4096)
        """
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)


        feat = torch.flatten(x, 1)
        logits = self.classifier(feat)
        return logits, feat

    def get_embedding(self, x):
        """评估接口，返回L2归一化4096维特征"""
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)

        feat = torch.flatten(x, 1)
        feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # VGG16原版标准输入：3×224×224
    dummy = torch.randn(4, 3, 224, 224).to(DEVICE)
    print("==== Test Original VGG16 (torchvision) ====")
    vgg_model = VGG16(num_classes=600).to(DEVICE)
    vgg_model.eval()
    with torch.no_grad():
        logits, feat = vgg_model(dummy)
        emb = vgg_model.get_embedding(dummy)
    print(f"logits shape: {logits.shape}")
    print(f"fc raw feat shape: {feat.shape}")
    print(f"normalized embedding shape: {emb.shape}")