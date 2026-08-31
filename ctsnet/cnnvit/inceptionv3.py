import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class InceptionV3(nn.Module):
    def __init__(self, num_classes=600):
        super().__init__()
        # 原版 InceptionV3，关闭aux_logits，随机初始化权重
        self.backbone = models.inception_v3(weights=None, aux_logits=False)
        # 原版fc：2048 -> num_classes，不插入feat_dim、不使用ArcMargin
        self.backbone.fc = nn.Linear(2048, num_classes)

    def forward(self, x, labels=None):
        """
        x: [B,3,299,299] 原版InceptionV3标准输入
        return logits:(B,num_classes), feat:(B,2048)
        feat: avgpool之后、fc之前原始特征
        """
        # backbone内部流程，提取avgpool输出
        x = self.backbone.Conv2d_1a_3x3(x)
        x = self.backbone.Conv2d_2a_3x3(x)
        x = self.backbone.Conv2d_2b_3x3(x)
        x = self.backbone.maxpool1(x)

        x = self.backbone.Conv2d_3b_1x1(x)
        x = self.backbone.Conv2d_4a_3x3(x)
        x = self.backbone.maxpool2(x)

        x = self.backbone.Mixed_5b(x)
        x = self.backbone.Mixed_5c(x)
        x = self.backbone.Mixed_5d(x)

        x = self.backbone.Mixed_6a(x)
        x = self.backbone.Mixed_6b(x)
        x = self.backbone.Mixed_6c(x)
        x = self.backbone.Mixed_6d(x)
        x = self.backbone.Mixed_6e(x)

        x = self.backbone.Mixed_7a(x)
        x = self.backbone.Mixed_7b(x)
        x = self.backbone.Mixed_7c(x)

        feat = self.backbone.avgpool(x)
        feat = torch.flatten(feat, 1)
        logits = self.backbone.fc(feat)
        return logits, feat

    def get_embedding(self, x):
        """评估提取L2归一化特征"""
        self.eval()
        with torch.no_grad():
            x = self.backbone.Conv2d_1a_3x3(x)
            x = self.backbone.Conv2d_2a_3x3(x)
            x = self.backbone.Conv2d_2b_3x3(x)
            x = self.backbone.maxpool1(x)

            x = self.backbone.Conv2d_3b_1x1(x)
            x = self.backbone.Conv2d_4a_3x3(x)
            x = self.backbone.maxpool2(x)

            x = self.backbone.Mixed_5b(x)
            x = self.backbone.Mixed_5c(x)
            x = self.backbone.Mixed_5d(x)

            x = self.backbone.Mixed_6a(x)
            x = self.backbone.Mixed_6b(x)
            x = self.backbone.Mixed_6c(x)
            x = self.backbone.Mixed_6d(x)
            x = self.backbone.Mixed_6e(x)

            x = self.backbone.Mixed_7a(x)
            x = self.backbone.Mixed_7b(x)
            x = self.backbone.Mixed_7c(x)

            feat = self.backbone.avgpool(x)
            feat = torch.flatten(feat, 1)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # InceptionV3原版输入：3×299×299
    dummy = torch.randn(4, 3, 299, 299).to(DEVICE)
    print("==== Test InceptionV3 (original torchvision) ====")
    model = InceptionV3(num_classes=600).to(DEVICE)
    model.eval()
    with torch.no_grad():
        logits, feat = model(dummy)
        emb = model.get_embedding(dummy)
    print(f"logits shape: {logits.shape}")
    print(f"fc raw feat shape: {feat.shape}")
    print(f"normalized embedding shape: {emb.shape}")