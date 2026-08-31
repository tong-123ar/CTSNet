import torch
import torch.nn as nn
import torch.nn.functional as F

# ===================== 导入各种 MLP 模块 =====================
# 注意：根据实际文件路径调整导入
try:
    from model.mlp.g_mlp import gMLP
except:
    print("⚠️  gMLP not found")

try:
    from model.mlp.mlp_mixer import MlpMixer
except:
    print("⚠️  MlpMixer not found")

try:
    from model.mlp.repmlp import RepMLP
except:
    print("⚠️  RepMLP not found")

try:
    from model.mlp.resmlp import ResMLP
except:
    print("⚠️  ResMLP not found")

try:
    from model.mlp.sMLP_block import sMLPBlock
except:
    print("⚠️  sMLPBlock not found")

try:
    from model.mlp.vip_mlp import VisionPermutator, WeightedPermuteMLP
except:
    print("⚠️  VisionPermutator not found")


# ===================== MLP 适配器（将各种 MLP 适配为 Linear 接口） =====================

class MLPAdapter(nn.Module):
    """
    通用的 MLP 适配器，将各种 MLP 模块包装成类似 Linear 的接口
    """

    def __init__(self, in_features, out_features, mlp_type="gmlp", **kwargs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mlp_type = mlp_type
        self.kwargs = kwargs

        # 根据类型构建对应的 MLP
        self.mlp = self._build_mlp(in_features, out_features, mlp_type, kwargs)

    def _build_mlp(self, in_features, out_features, mlp_type, kwargs):
        if mlp_type == "gmlp":
            # gMLP 需要 token 数量，这里假设输入被展平为 1D
            # 实际 gMLP 是为序列设计的，需要特殊处理
            raise NotImplementedError("gMLP needs sequence length, not directly applicable")

        elif mlp_type == "resmlp":
            # ResMLP 需要图像尺寸和 patch 大小
            image_size = kwargs.get('image_size', 128)
            patch_size = kwargs.get('patch_size', 8)
            # 计算 patch 数量
            num_patches = (image_size // patch_size) ** 2
            # 但 ResMLP 的输出是 class_num，不是 out_features
            raise NotImplementedError("ResMLP outputs class_num, not out_features")

        elif mlp_type == "repmlp":
            # RepMLP 需要 H, W, h, w 等参数
            H = kwargs.get('H', 8)
            W = kwargs.get('W', 8)
            h = kwargs.get('h', 4)
            w = kwargs.get('w', 4)
            fc1_fc2_reduction = kwargs.get('fc1_fc2_reduction', 1)
            fc3_groups = kwargs.get('fc3_groups', 8)
            repconv_kernels = kwargs.get('repconv_kernels', [1, 3, 5, 7])
            return RepMLP(
                C=in_features,
                O=out_features,
                H=H, W=W,
                h=h, w=w,
                fc1_fc2_reduction=fc1_fc2_reduction,
                fc3_groups=fc3_groups,
                repconv_kernels=repconv_kernels
            )

        elif mlp_type == "smlp":
            # sMLPBlock 需要 h, w 参数
            h = kwargs.get('h', 224)
            w = kwargs.get('w', 224)
            c = kwargs.get('c', in_features)
            return sMLPBlock(h=h, w=w, c=c)

        elif mlp_type == "vip":
            # VisionPermutator 是完整的网络结构
            raise NotImplementedError("VisionPermutator is a full network, not a layer")

        elif mlp_type == "mixer":
            # MlpMixer 是完整的网络结构
            raise NotImplementedError("MlpMixer is a full network, not a layer")

        else:
            # 默认使用标准 Linear
            return nn.Linear(in_features, out_features)

    def forward(self, x):
        # 处理 2D 输入 (B, features)
        if len(x.shape) == 2:
            # 对于 2D 输入，需要根据 MLP 类型决定是否 reshape
            if self.mlp_type == "repmlp":
                # RepMLP 需要 4D 输入 (B, C, H, W)
                # 假设输入是展平的，需要 reshape
                B, C = x.shape
                # 这里需要知道 H, W，从 kwargs 中获取
                H = self.kwargs.get('H', 8)
                W = self.kwargs.get('W', 8)
                if C == H * W:
                    x = x.view(B, 1, H, W)  # 假设通道为 1
                x = self.mlp(x)
                # RepMLP 输出可能是 4D，需要展平
                return x.view(B, -1)
            else:
                # 其他情况直接输出
                return self.mlp(x)
        else:
            # 4D 输入直接传入
            return self.mlp(x)


# ===================== 简化的 MLP 工厂函数 =====================

def get_mlp_layer(mlp_type: str, in_features: int, out_features: int,
                  **kwargs):
    """
    获取 MLP 层

    支持: 'linear', 'repmlp', 'smlp'

    参数:
        mlp_type: MLP 类型
        in_features: 输入特征数
        out_features: 输出特征数
        **kwargs: 额外参数

    返回:
        nn.Module
    """
    mlp_type = mlp_type.lower()

    if mlp_type == "linear":
        return nn.Linear(in_features, out_features)

    elif mlp_type == "repmlp":
        # RepMLP 需要 H, W, h, w
        H = kwargs.get('H', 8)
        W = kwargs.get('W', 8)
        h = kwargs.get('h', 4)
        w = kwargs.get('w', 4)
        fc1_fc2_reduction = kwargs.get('fc1_fc2_reduction', 1)
        fc3_groups = kwargs.get('fc3_groups', 1)
        repconv_kernels = kwargs.get('repconv_kernels', [1, 3, 5, 7])

        # 注意：RepMLP 的输入是 (B, C, H, W)，输出是 (B, O, H, W)
        # 所以这里的 in_features 应该是 C * H * W
        # 为了适配，我们创建一个简单的封装
        return RepMLP(
            C=in_features,
            O=out_features,
            H=H, W=W,
            h=h, w=w,
            fc1_fc2_reduction=fc1_fc2_reduction,
            fc3_groups=fc3_groups,
            repconv_kernels=repconv_kernels
        )

    elif mlp_type == "smlp":
        # sMLPBlock 需要 h, w, c
        h = kwargs.get('h', 224)
        w = kwargs.get('w', 224)
        c = kwargs.get('c', in_features)
        return sMLPBlock(h=h, w=w, c=c)

    else:
        raise NotImplementedError(
            f"Support: 'linear', 'repmlp', 'smlp', got {mlp_type}"
        )


# ===================== 使用示例 =====================
if __name__ == "__main__":
    # 测试标准 Linear
    linear = get_mlp_layer("linear", 13152, 4096)
    x = torch.randn(2, 13152)
    print(f"Linear output: {linear(x).shape}")

    # 测试 RepMLP (需要 reshape)
    # 注意：RepMLP 的输入输出是 4D
    repmlp = get_mlp_layer("repmlp", in_features=1, out_features=64,
                           H=8, W=8, h=4, w=4)
    x_4d = torch.randn(2, 1, 8, 8)
    print(f"RepMLP output: {repmlp(x_4d).shape}")