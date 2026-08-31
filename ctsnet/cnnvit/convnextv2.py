import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvNeXtV2(nn.Module):
    def __init__(self, num_classes=600):
        super().__init__()
        # timm 官方 convnextv2_tiny，随机初始化，去掉分类头
        self.backbone = timm.create_model(
            "convnextv2_tiny",
            pretrained=False,
            num_classes=0   # num_classes=0 → 返回池化后的特征 [B,768]
        )
        feat_dim = 768
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x, labels=None):
        """
        x: [B,3,224,224]
        return logits(B,num_classes), feat(B,768)
        feat: global pool之后、分类头之前原始特征
        """
        feat = self.backbone(x)
        logits = self.head(feat)
        return logits, feat

    def get_embedding(self, x):
        """评估提取归一化特征"""
        self.eval()
        with torch.no_grad():
            feat = self.backbone(x)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvNeXtV2(num_classes=600).to(DEVICE)
    model.eval()
    dummy = torch.randn(2, 3, 224, 224).to(DEVICE)
    with torch.no_grad():
        logits, feat = model(dummy)
        emb = model.get_embedding(dummy)
    print(f"logits: {logits.shape}")
    print(f"feat: {feat.shape}")
    print(f"embedding: {emb.shape}")